# Vendored from facebookresearch/sam3 sam3/model/{model_misc.py,position_encoding.py,vitdet.py,sam3_tracker_utils.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""Shared building blocks for the vendored SAM 3.1 inference path."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ----------------------------------------------------------------------------- attention backend (speed, not upstream)
# mode "sdpa": torch SDPA (on Windows wheels without flash attention this picks the mem-efficient kernel);
# "cudnn": cuDNN fused attention for unmasked fp16/bf16 calls (about 2x the mem-efficient kernel at SAM's sizes on
# the RTX 5090); "int8": comfy_kitchen INT8 attention (Hadamard-rotated INT8 Q/K, INT8 P.V) for the large unmasked
# calls (both sequences >= int8_min tokens) at the call sites in int8_sites, cuDNN for the rest. While "precise" is
# set (detection frames: the detector's small-object masks are the most sensitive output) INT8 attention is off and
# torch SDPA runs as before. Call sites: vit_g / vit_w (ViT global / windowed blocks), det (detector and text
# encoder), twoway (SAM mask decoders), mem (tracker memory attention). Measured in dev_work/speed/REPORT.md.
ATTN = {"mode": "sdpa", "int8_min": 512, "cudnn_ok": None, "precise": False,
        "int8_sites": {"vit_g", "vit_w", "mem"}}
_CK_ATTN = {"fn": None, "checked": False}


def _ck_int8_attention():
    if not _CK_ATTN["checked"]:
        _CK_ATTN["checked"] = True
        try:
            import comfy_kitchen.sage_attention as sa

            if sa.is_available():
                _CK_ATTN["fn"] = sa.int8_attention
        except Exception:  # pragma: no cover - environment specific
            _CK_ATTN["fn"] = None
    return _CK_ATTN["fn"]


def set_attention_mode(mode: str, device=None) -> str:
    """Select the attention backend; returns the mode actually used (falls back to "sdpa" when unavailable)."""
    mode = (mode or "sdpa").lower()
    if mode not in ("sdpa", "cudnn", "int8"):
        raise ValueError(f"unknown attention mode {mode}")
    if mode in ("cudnn", "int8"):
        if ATTN["cudnn_ok"] is None:
            ATTN["cudnn_ok"] = _probe_cudnn(device)
        if mode == "int8" and _ck_int8_attention() is None:
            mode = "cudnn"
        if mode == "cudnn" and not ATTN["cudnn_ok"]:
            mode = "sdpa"
    ATTN["mode"] = mode
    return mode


def _probe_cudnn(device) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        q = torch.randn(1, 2, 64, 32, device=device or "cuda", dtype=torch.float16)
        o = torch.ops.aten._scaled_dot_product_cudnn_attention(q, q, q, None, False)[0]
        ref = F.scaled_dot_product_attention(q, q, q)
        return bool((o.float() - ref.float()).abs().max() < 1e-2)
    except Exception:
        return False


def sdpa(q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None, site: str = "") -> Tensor:
    """F.scaled_dot_product_attention through the selected backend ([B, H, L, D] tensors)."""
    mode = ATTN["mode"]
    if mode == "int8":
        if ATTN["precise"]:
            mode = "sdpa"
        elif site not in ATTN["int8_sites"]:
            mode = "cudnn"
    if mode != "sdpa" and attn_mask is None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) \
            and k.shape[0] == q.shape[0] and v.shape[0] == q.shape[0]:
        d = q.shape[-1]
        if mode == "int8" and q.shape[-2] >= ATTN["int8_min"] and k.shape[-2] >= ATTN["int8_min"] and d >= 32:
            return _CK_ATTN["fn"](q, k, v)
        if d % 8 == 0 and d <= 128 and q.shape[-2] * k.shape[-2] >= 65536:
            return torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, False)[0]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


def inverse_sigmoid(x: Tensor, eps: float = 1e-3) -> Tensor:
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class MLP(nn.Module):
    """Simple multi-layer perceptron (ReLU between layers), optional residual + out norm."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, residual=False,
                 out_norm: Optional[nn.Module] = None, sigmoid_output=False):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.residual = residual
        self.out_norm = out_norm or nn.Identity()
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        orig_x = x
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.residual:
            x = x + orig_x
        x = self.out_norm(x)
        if self.sigmoid_output:
            x = torch.sigmoid(x)
        return x


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MultiheadAttention(nn.Module):
    """Packed in-projection attention (parameter names follow torch / upstream), SDPA backend.

    Supports bool or float masks, key padding masks (True = ignore) and an additive attention bias.
    """

    def __init__(self, embed_dim, num_heads, batch_first=False, bias=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim)) if bias else None
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None, attn_bias=None, need_weights=False):
        if self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        tgt_len, bsz, e = query.shape
        src_len = key.shape[0]
        w_q, w_k, w_v = self.in_proj_weight.chunk(3)
        if self.in_proj_bias is not None:
            b_q, b_k, b_v = self.in_proj_bias.chunk(3)
        else:
            b_q = b_k = b_v = None
        q = F.linear(query, w_q, b_q)
        k = F.linear(key, w_k, b_k)
        v = F.linear(value, w_v, b_v)
        nh, hd = self.num_heads, self.head_dim
        q = q.reshape(tgt_len, bsz, nh, hd).permute(1, 2, 0, 3)
        k = k.reshape(src_len, bsz, nh, hd).permute(1, 2, 0, 3)
        v = v.reshape(src_len, bsz, nh, hd).permute(1, 2, 0, 3)
        mask = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                mask = torch.zeros(attn_mask.shape, dtype=q.dtype, device=q.device).masked_fill_(attn_mask, float("-inf"))
            else:
                mask = attn_mask.to(q.dtype)
            if mask.dim() == 2:
                mask = mask[None, None]
            elif mask.dim() == 3:
                mask = mask.view(bsz, nh, tgt_len, src_len)
        if key_padding_mask is not None:
            kpm = key_padding_mask
            if kpm.dtype == torch.bool:
                kpm = torch.zeros(kpm.shape, dtype=q.dtype, device=q.device).masked_fill_(kpm, float("-inf"))
            kpm = kpm.view(bsz, 1, 1, src_len).to(q.dtype)
            mask = kpm if mask is None else mask + kpm
        if attn_bias is not None:
            mask = attn_bias.to(q.dtype) if mask is None else mask + attn_bias.to(q.dtype)
        out = sdpa(q, k, v, attn_mask=mask, site="det")
        out = out.permute(2, 0, 1, 3).reshape(tgt_len, bsz, e)
        out = self.out_proj(out)
        if self.batch_first:
            out = out.transpose(0, 1)
        return out, None


class PositionEmbeddingSine(nn.Module):
    """2D sine position encoding (normalized, scale 2*pi), cached per spatial size and device."""

    def __init__(self, num_pos_feats=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats // 2
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale
        self.cache = {}

    def _encode_xy(self, x, y):
        x_embed = x * self.scale
        y_embed = y * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, None] / dim_t
        pos_y = y_embed[:, None] / dim_t
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
        return pos_x, pos_y

    @torch.no_grad()
    def encode_boxes(self, x, y, w, h):
        pos_x, pos_y = self._encode_xy(x, y)
        return torch.cat((pos_y, pos_x, h[:, None], w[:, None]), dim=1)

    @torch.no_grad()
    def encode_points(self, x, y, labels):
        bx, nx = x.shape
        pos_x, pos_y = self._encode_xy(x.flatten(), y.flatten())
        pos_x, pos_y = pos_x.reshape(bx, nx, -1), pos_y.reshape(bx, nx, -1)
        return torch.cat((pos_y, pos_x, labels[:, :, None]), dim=2)

    @torch.no_grad()
    def forward(self, x):
        key = (x.shape[-2], x.shape[-1], str(x.device))
        if key in self.cache:
            return self.cache[key][None].repeat(x.shape[0], 1, 1, 1)
        H, W = x.shape[-2], x.shape[-1]
        y_embed = torch.arange(1, H + 1, dtype=torch.float32, device=x.device).view(1, -1, 1).repeat(1, 1, W)
        x_embed = torch.arange(1, W + 1, dtype=torch.float32, device=x.device).view(1, 1, -1).repeat(1, H, 1)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        self.cache[key] = pos[0]
        return pos.repeat(x.shape[0], 1, 1, 1)


def gen_sineembed_for_position(pos_tensor: Tensor, num_feats: int = 256) -> Tensor:
    num_feats = num_feats // 2
    scale = 2 * math.pi
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (torch.div(dim_t, 2, rounding_mode="floor")) / num_feats)

    def enc(v):
        p = v[:, :, None] * scale / dim_t
        return torch.stack((p[:, :, 0::2].sin(), p[:, :, 1::2].cos()), dim=3).flatten(2)

    pos_x, pos_y = enc(pos_tensor[:, :, 0]), enc(pos_tensor[:, :, 1])
    if pos_tensor.size(-1) == 2:
        return torch.cat((pos_y, pos_x), dim=2)
    pos_w, pos_h = enc(pos_tensor[:, :, 2]), enc(pos_tensor[:, :, 3])
    return torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)


def get_1d_sine_pe(pos_inds: Tensor, dim: int, temperature: float = 10000) -> Tensor:
    pe_dim = dim // 2
    dim_t = torch.arange(pe_dim, dtype=torch.float32, device=pos_inds.device)
    dim_t = temperature ** (2 * (dim_t // 2) / pe_dim)
    pos_embed = pos_inds.unsqueeze(-1) / dim_t
    return torch.cat([pos_embed.sin(), pos_embed.cos()], dim=-1)


# ----------------------------------------------------------------------------- 2D axial RoPE

def compute_axial_cis(dim: int, end_x: int, end_y: int, theta: float = 10000.0, scale_pos: float = 1.0, device="cpu") -> Tensor:
    freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4, device=device)[: (dim // 4)].float() / dim))
    freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4, device=device)[: (dim // 4)].float() / dim))
    t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    t_x = (t % end_x).float() * scale_pos
    t_y = torch.div(t, end_x, rounding_mode="floor").float() * scale_pos
    freqs_x = torch.outer(t_x, freqs_x)
    freqs_y = torch.outer(t_y, freqs_y)
    cis_x = torch.polar(torch.ones_like(freqs_x), freqs_x)
    cis_y = torch.polar(torch.ones_like(freqs_y), freqs_y)
    return torch.cat([cis_x, cis_y], dim=-1)


def apply_rotary_enc(xq: Tensor, xk: Tensor, freqs_cis: Tensor, repeat_freqs_k: bool = False):
    """Rotary encoding on (..., L, D) tensors, computed in fp32 and cast back (as upstream)."""
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2)) if xk.shape[-2] != 0 else None
    shape = [d if i >= xq_.ndim - 2 else 1 for i, d in enumerate(xq_.shape)]
    fc = freqs_cis.view(*shape)
    xq_out = torch.view_as_real(xq_ * fc).flatten(3)
    if xk_ is None:
        return xq_out.type_as(xq), xk
    if repeat_freqs_k:
        r = xk_.shape[-2] // xq_.shape[-2]
        fc = fc.repeat(*([1] * (fc.ndim - 2)), r, 1)
    xk_out = torch.view_as_real(xk_ * fc).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
