# Vendored from NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/common/backbones/dinov3.py (+ transformers 5.3.0 models/dinov3_vit/modeling_dinov3_vit.py it wraps), rewritten as plain torch on the native DINOv3 key layout.
"""DINOv3 ViT-H/16+ image encoder shared by the GEM-X Native77 detector and the body Pose model.

Keys follow the native DINOv3 checkpoints (``blocks.N.attn.qkv``, ``mlp.w12``/``w3``, ``ls1.gamma`` ...),
so the released weights load after only the key-bias mask is applied and the SwiGLU gate/up matrices are
fused. Two rotary modes reproduce the two upstream contracts:

- ``"hf"`` (Pose features): FP32 patch-centre coordinates times ``1/periods``, rotary on the patch tokens.
- ``"bf16"`` (Native77 detector): BF16 coordinates, division and trig, and a BF16 round trip of Q and K
  (prefix tokens included), as the released detector was run.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

HIDDEN, DEPTH, HEADS, MLP_HIDDEN, REGISTERS, PATCH = 1280, 32, 20, 5120, 4, 16
HEAD_DIM = HIDDEN // HEADS


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, bf16_rope: bool):
        super().__init__()
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN)  # key bias is zero (masked in the release)
        self.proj = nn.Linear(HIDDEN, HIDDEN)
        self.bf16_rope = bf16_rope

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4).unbind(0)
        P = cos.shape[0]
        if self.bf16_rope:
            q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
        qp, kp = q[..., -P:, :], k[..., -P:, :]
        q = torch.cat((q[..., :-P, :], qp * cos + _rotate_half(qp) * sin), dim=-2).to(v.dtype)
        k = torch.cat((k[..., :-P, :], kp * cos + _rotate_half(kp) * sin), dim=-2).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM ** -0.5)
        return self.proj(out.transpose(1, 2).reshape(B, N, HIDDEN))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w12 = nn.Linear(HIDDEN, 2 * MLP_HIDDEN)  # gate rows first, then up rows
        self.w3 = nn.Linear(MLP_HIDDEN, HIDDEN)

    def forward(self, x):
        h = self.w12(x)
        if hasattr(self.w3, "forward_act"):  # INT8 ConvRot: SwiGLU fused into the activation quantizer
            return self.w3.forward_act(h, "swiglu")
        gate, up = h.chunk(2, dim=-1)
        return self.w3(F.silu(gate) * up)


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(HIDDEN))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, eps: float, bf16_rope: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN, eps=eps)
        self.attn = Attention(bf16_rope)
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(HIDDEN, eps=eps)
        self.mlp = SwiGLU()
        self.ls2 = LayerScale()

    def forward(self, x, cos, sin):
        x = x + self.ls1(self.attn(self.norm1(x), cos, sin))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, HIDDEN, PATCH, PATCH)


class RopeEmbed(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.register_buffer("periods", torch.ones(HEAD_DIM // 4, dtype=dtype))


class DinoV3(nn.Module):
    """``forward(images (B,3,H,W) normalised) -> patch features (B,1280,H/16,W/16)``."""

    def __init__(self, rope: str = "hf", eps: float = 1e-5):
        super().__init__()
        if rope not in ("hf", "bf16"):
            raise ValueError("rope must be 'hf' or 'bf16'")
        self.rope = rope
        self.cls_token = nn.Parameter(torch.zeros(1, 1, HIDDEN))
        self.storage_tokens = nn.Parameter(torch.zeros(1, REGISTERS, HIDDEN))
        self.patch_embed = PatchEmbed()
        self.rope_embed = RopeEmbed(torch.bfloat16 if rope == "bf16" else torch.float32)
        self.blocks = nn.ModuleList(Block(eps, rope == "bf16") for _ in range(DEPTH))
        self.norm = nn.LayerNorm(HIDDEN, eps=eps)
        self._rope_cache = {}

    def _rope_tables(self, h: int, w: int, device, dtype):
        key = (h, w, str(device), dtype)
        hit = self._rope_cache.get(key)
        if hit is not None:
            return hit
        if self.rope == "bf16":
            kw = {"device": device, "dtype": torch.bfloat16}
            y = torch.arange(0.5, h, **kw) / h
            x = torch.arange(0.5, w, **kw) / w
            coords = 2.0 * torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).flatten(0, 1) - 1.0
            angles = 2 * math.pi * coords[:, :, None] / self.rope_embed.periods.to(device, torch.bfloat16)[None, None]
            angles = angles.flatten(1, 2).tile(2)
            tables = (angles.cos(), angles.sin())
        else:
            kw = {"device": device, "dtype": torch.float32}
            y = torch.arange(0.5, h, **kw) / h
            x = torch.arange(0.5, w, **kw) / w
            coords = 2.0 * torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).flatten(0, 1) - 1.0
            inv_freq = self.rope_embed.periods.to(device, torch.float32).reciprocal()
            angles = (2 * math.pi * coords[:, :, None] * inv_freq[None, None]).flatten(1, 2).tile(2)
            tables = (angles.cos().to(dtype), angles.sin().to(dtype))
        self._rope_cache = {key: tables}
        return tables

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, _, H, W = images.shape
        h, w = H // PATCH, W // PATCH
        dtype = self.patch_embed.proj.weight.dtype
        patches = self.patch_embed.proj(images.to(dtype)).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(B, -1, -1).to(dtype), self.storage_tokens.expand(B, -1, -1).to(dtype),
                       patches), dim=1)
        cos, sin = self._rope_tables(h, w, x.device, x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)[:, 1 + REGISTERS:]
        return x.transpose(1, 2).reshape(B, HIDDEN, h, w).contiguous()


def convert_native(state: dict, prefix: str) -> dict:
    """Native DINOv3 checkpoint keys under ``prefix`` -> this module's keys (mask applied, w1/w2 fused)."""
    src = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not src:
        raise ValueError(f"no DINOv3 tensors under {prefix!r}")
    out = {}
    for k, v in src.items():
        if k.endswith(".attn.qkv.bias_mask") or k == "mask_token" or k.endswith(".mlp.w2.weight") \
                or k.endswith(".mlp.w2.bias"):
            continue
        if k.endswith(".attn.qkv.bias"):
            mask = src.get(k + "_mask")
            if mask is not None:
                v = v * mask.to(v.dtype)
            if torch.count_nonzero(v[HIDDEN:2 * HIDDEN]).item():
                raise ValueError(f"{k}: unmasked key bias")
            out[k] = v
        elif ".mlp.w1." in k:
            out[k.replace(".mlp.w1.", ".mlp.w12.")] = torch.cat((v, src[k.replace(".mlp.w1.", ".mlp.w2.")]), 0)
        elif k in ("cls_token", "storage_tokens", "rope_embed.periods", "norm.weight", "norm.bias") \
                or k.startswith(("patch_embed.", "blocks.")):
            out[k] = v
        else:
            raise ValueError(f"unsupported DINOv3 tensor {prefix}{k}")
    return out
