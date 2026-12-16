# Vendored from timm 1.0.32 timm/models/eva.py (Eva, EvaBlock, EvaAttention; vit_*_patch16_dinov3), timm/layers/pos_embed_sincos.py (RotaryEmbeddingDinoV3) and transformers 4.57.6 models/dinov3_vit/modeling_dinov3_vit.py; rewritten timm-free, inference only.
"""DINOv3 ViT backbone shared by BEN3 and BiRefNet-V2 (no timm, no transformers).

One module for both weight layouts: timm's ``Eva`` (BiRefNet-V2: ``bb.model.blocks.N.attn.qkv``, ``gamma_1``,
``reg_token``) and transformers' ``DINOv3ViTModel`` (BEN3: ``encoder.layer.N.attention.q_proj``, ``layer_scale1``,
``register_tokens``). ``convert_timm`` / ``convert_hf`` map either to the native layout below (q/k/v fused into one
Linear, the missing key bias filled with zeros, exact).

Numerics follow the originals: pre-norm blocks with LayerScale, RoPE on the patch tokens only (0.5-centred patch
coordinates in [-1, 1] per axis, periods ``theta ** (4 i / head_dim)``, "rotate half" layout, angles and the rotation
in float32), class + register tokens without position embedding, intermediate features without the final norm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ViTConfig:
    dim: int
    depth: int
    heads: int
    mlp_hidden: int
    swiglu: bool = False
    qkv_bias: bool = False
    patch: int = 16
    reg_tokens: int = 4
    rope_theta: float = 100.0
    eps: float = 1e-5


# timm vit_*_patch16_dinov3 (lvd1689m) and the transformers config BEN3 builds (q/v bias, no k bias).
CONFIGS: Dict[str, ViTConfig] = {
    "dinov3_s": ViTConfig(384, 12, 6, 1536),
    "dinov3_s_plus": ViTConfig(384, 12, 6, 1536, swiglu=True),
    "dinov3_b": ViTConfig(768, 12, 12, 3072),
    "dinov3_l": ViTConfig(1024, 24, 16, 4096),
    "dinov3_b_qvbias": ViTConfig(768, 12, 12, 3072, qkv_bias=True),  # BEN3 (transformers layout)
}


# ----------------------------------------------------------------------------- RoPE

_ROPE_CACHE: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def rope_tables(h: int, w: int, head_dim: int, theta: float, prefix: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each (prefix + h*w, head_dim) float32. Prefix rows are cos=1, sin=0, so the rotation leaves the
    class / register tokens unchanged exactly and runs over the whole sequence in one pass."""
    key = (h, w, head_dim, float(theta), prefix, str(device))
    hit = _ROPE_CACHE.get(key)
    if hit is not None:
        return hit
    n4 = head_dim // 4
    periods = theta ** (2.0 * torch.arange(n4, dtype=torch.float32) / (head_dim // 2))
    ch = (torch.arange(h, dtype=torch.float32) + 0.5) / h * 2.0 - 1.0
    cw = (torch.arange(w, dtype=torch.float32) + 0.5) / w * 2.0 - 1.0
    coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).reshape(-1, 2)  # (hw, 2) as (y, x)
    angles = (2 * math.pi * coords[:, :, None] / periods[None, None, :]).flatten(1)  # (hw, head_dim / 2)
    angles = torch.cat([angles, angles], dim=-1)
    cos, sin = angles.cos(), angles.sin()
    if prefix:
        cos = torch.cat([torch.ones(prefix, head_dim), cos], 0)
        sin = torch.cat([torch.zeros(prefix, head_dim), sin], 0)
    out = (cos.to(device), sin.to(device))
    if len(_ROPE_CACHE) > 16:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = out
    return out


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, heads, N, D): rotate-half RoPE computed in float32, returned in x's dtype."""
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    return (xf * cos + torch.cat([-x2, x1], dim=-1) * sin).to(x.dtype)


# ----------------------------------------------------------------------------- blocks

class Attention(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=cfg.qkv_bias)
        self.proj = nn.Linear(cfg.dim, cfg.dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if q.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.swiglu = cfg.swiglu
        # SwiGLU: fc1 holds [gate | value] rows (timm fc1_g, fc1_x concatenated; exact)
        self.fc1 = nn.Linear(cfg.dim, cfg.mlp_hidden * (2 if cfg.swiglu else 1))
        self.fc2 = nn.Linear(cfg.mlp_hidden, cfg.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            fc2 = self.fc2
            if hasattr(fc2, "forward_act") and getattr(fc2, "group", 0) == 256:
                return fc2.forward_act(self.fc1(x), "swiglu")
            g, v = self.fc1(x).chunk(2, dim=-1)
            return fc2(F.silu(g) * v)
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim, eps=cfg.eps)
        self.attn = Attention(cfg)
        self.ls1 = nn.Parameter(torch.ones(cfg.dim))
        self.norm2 = nn.LayerNorm(cfg.dim, eps=cfg.eps)
        self.mlp = Mlp(cfg)
        self.ls2 = nn.Parameter(torch.ones(cfg.dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1 * self.attn(self.norm1(x), cos, sin)
        return x + self.ls2 * self.mlp(self.norm2(x))


class DinoV3ViT(nn.Module):
    """Patch embedding, class + register tokens, RoPE blocks. ``forward(x, take)`` returns the outputs of the blocks
    listed in ``take`` (0-based) as (B, dim, H/16, W/16) maps, without the final norm, and stops after the last one."""

    def __init__(self, cfg: ViTConfig, depth: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(3, cfg.dim, cfg.patch, cfg.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.reg_token = nn.Parameter(torch.zeros(1, cfg.reg_tokens, cfg.dim))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(depth or cfg.depth)])

    @property
    def prefix(self) -> int:
        return 1 + self.cfg.reg_tokens

    def forward(self, x: torch.Tensor, take: Sequence[int]) -> List[torch.Tensor]:
        b, _, hh, ww = x.shape
        h, w = hh // self.cfg.patch, ww // self.cfg.patch
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        # under autocast the patch embedding is half and the tokens float32: cat promotes, so the residual stream
        # stays float32 like timm under the upstream bf16 autocast
        t = torch.cat([self.cls_token.expand(b, -1, -1), self.reg_token.expand(b, -1, -1), t], 1)
        cos, sin = rope_tables(h, w, self.cfg.dim // self.cfg.heads, self.cfg.rope_theta, self.prefix, x.device)
        take = list(take)
        feats = []
        for i, blk in enumerate(self.blocks[: max(take) + 1]):
            t = blk(t, cos, sin)
            if i in take:
                feats.append(t[:, self.prefix:].transpose(1, 2).reshape(b, -1, h, w))
        return feats


# ----------------------------------------------------------------------------- weight layouts

def convert_timm(sd: Dict[str, torch.Tensor], src: str, dst: str) -> Dict[str, torch.Tensor]:
    """timm Eva keys under ``src`` (e.g. "bb.model.") -> native keys under ``dst``; other keys pass through."""
    out: Dict[str, torch.Tensor] = {}
    qb: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not k.startswith(src):
            out[k] = v
            continue
        r = k[len(src):]
        if r in ("norm.weight", "norm.bias", "head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias") \
                or r.endswith(("rope.periods", "attn.k_bias")) or r.startswith("rope."):
            continue
        r = r.replace("patch_embed.proj.", "patch_embed.").replace(".gamma_1", ".ls1").replace(".gamma_2", ".ls2")
        if r.endswith((".attn.q_bias", ".attn.v_bias")):
            qb[r] = v
            continue
        if ".mlp.fc1_g." in r or ".mlp.fc1_x." in r:
            qb[r] = v
            continue
        out[dst + r] = v
    for r in [x for x in qb if x.endswith(".attn.q_bias")]:
        q, v = qb[r], qb[r[: -len("q_bias")] + "v_bias"]
        out[dst + r[: -len("q_bias")] + "qkv.bias"] = torch.cat([q, torch.zeros_like(q), v])
    for r in [x for x in qb if ".mlp.fc1_g." in x]:
        out[dst + r.replace(".fc1_g.", ".fc1.")] = torch.cat([qb[r], qb[r.replace(".fc1_g.", ".fc1_x.")]], 0)
    return out


def convert_hf(sd: Dict[str, torch.Tensor], src: str, dst: str) -> Dict[str, torch.Tensor]:
    """transformers DINOv3ViTModel keys under ``src`` (e.g. "encoder.") -> native keys under ``dst``.
    Handles both ``layer.N`` (transformers 4.x) and ``model.layer.N`` (5.x)."""
    out: Dict[str, torch.Tensor] = {}
    parts: Dict[str, Dict[str, torch.Tensor]] = {}
    ren = {"norm1.": "norm1.", "norm2.": "norm2.", "attention.o_proj.": "attn.proj.", "mlp.up_proj.": "mlp.fc1.",
           "mlp.down_proj.": "mlp.fc2.", "layer_scale1.lambda1": "ls1", "layer_scale2.lambda1": "ls2"}
    for k, v in sd.items():
        if not k.startswith(src):
            out[k] = v
            continue
        r = k[len(src):]
        if r.startswith("model.layer."):
            r = r[len("model."):]
        if r == "embeddings.cls_token":
            out[dst + "cls_token"] = v
        elif r == "embeddings.register_tokens":
            out[dst + "reg_token"] = v
        elif r.startswith("embeddings.patch_embeddings."):
            out[dst + "patch_embed." + r.rsplit(".", 1)[1]] = v
        elif r.startswith("layer."):
            _, n, rest = r.split(".", 2)
            pre = f"{dst}blocks.{n}."
            if rest.startswith("attention.") and rest.split(".")[1] in ("q_proj", "k_proj", "v_proj"):
                parts.setdefault(pre, {})[rest.split(".", 1)[1]] = v
                continue
            if rest.startswith("mlp.gate_proj."):
                parts.setdefault(pre, {})[rest] = v
                continue
            for a, b in ren.items():
                if rest.startswith(a):
                    out[pre + b + rest[len(a):]] = v
                    break
            else:
                raise KeyError(f"unknown DINOv3 key {k}")
        # embeddings.mask_token, norm.*, rope buffers: not used for inference
    for pre, p in parts.items():
        if "q_proj.weight" in p:
            out[pre + "attn.qkv.weight"] = torch.cat([p["q_proj.weight"], p["k_proj.weight"], p["v_proj.weight"]], 0)
            if "q_proj.bias" in p or "v_proj.bias" in p:
                d = p["q_proj.weight"].shape[0]
                z = torch.zeros(d, dtype=p["q_proj.weight"].dtype)
                out[pre + "attn.qkv.bias"] = torch.cat([p.get("q_proj.bias", z), p.get("k_proj.bias", z), p.get("v_proj.bias", z)])
        if "mlp.gate_proj.weight" in p:  # gated MLP: fc1 = [gate | up]
            out[pre + "mlp.fc1.weight"] = torch.cat([p["mlp.gate_proj.weight"], out.pop(pre + "mlp.fc1.weight")], 0)
            if "mlp.gate_proj.bias" in p:
                out[pre + "mlp.fc1.bias"] = torch.cat([p["mlp.gate_proj.bias"], out.pop(pre + "mlp.fc1.bias")], 0)
    return out


def int8_select(prefix: str):
    """Selector for int8_convrot.quantize_model: every Linear of the ViT blocks under ``prefix``."""
    return lambda name, lin: name.startswith(prefix + "blocks.")
