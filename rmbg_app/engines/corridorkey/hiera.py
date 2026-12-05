# Vendored from timm 1.0.26 (github.com/huggingface/pytorch-image-models) timm/models/hiera.py (Hiera, Meta), inference only.
"""Hiera-B+ image encoder as used by CorridorKey (features_only, 4-channel patch embed).

Only the parts CorridorKey runs are kept: patch embed, absolute position embedding, unroll/reroll,
mask-unit / global attention blocks, and ``forward_intermediates`` returning the four stage outputs
(NCHW). State-dict keys match timm's FeatureGetterNet wrapper (``model.blocks.0.attn.qkv.weight`` ...),
so the module is wrapped as ``HieraFeatures.model``.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Attention hook: fn(q, k, v) -> out for the global-attention blocks (stage 3/4). None = SDPA.
GLOBAL_ATTN: dict = {"fn": None, "cudnn": True}

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _PRIORITY = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                 SDPBackend.MATH]
except Exception:  # pragma: no cover - old torch
    sdpa_kernel = None


def _sdpa_global(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Our change (speed): prefer cuDNN attention for the long global sequences (16384 tokens at 2048, d=56):
    6.4 ms vs 11.4 ms for PyTorch's memory-efficient kernel per call on an RTX 5090 (Windows wheels have no flash)."""
    if sdpa_kernel is not None and GLOBAL_ATTN["cudnn"] and q.is_cuda:
        with sdpa_kernel(_PRIORITY, set_priority=True):
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


def _undo_windowing(x: torch.Tensor, shape: List[int], mu_shape: List[int]) -> torch.Tensor:
    D = len(shape)
    B, C = x.shape[0], x.shape[-1]
    num_mus = [s // mu for s, mu in zip(shape, mu_shape)]
    x = x.view(B, *num_mus, *mu_shape, C)
    permute = [0] + sum([list(p) for p in zip(range(1, 1 + D), range(1 + D, 1 + 2 * D))], []) + [len(x.shape) - 1]
    return x.permute(permute).reshape(B, *shape, C)


class Unroll(nn.Module):
    def __init__(self, input_size, patch_stride, unroll_schedule):
        super().__init__()
        self.size = [i // s for i, s in zip(input_size, patch_stride)]
        self.schedule = unroll_schedule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, C = x.shape
        cur_size = self.size
        x = x.view(*([B] + cur_size + [C]))
        for strides in self.schedule:
            cur_size = [i // s for i, s in zip(cur_size, strides)]
            new_shape = [B] + sum([[i, s] for i, s in zip(cur_size, strides)], []) + [C]
            x = x.view(new_shape)
            L = len(new_shape)
            permute = [0] + list(range(2, L - 1, 2)) + list(range(1, L - 1, 2)) + [L - 1]
            x = x.permute(permute)
            x = x.flatten(0, len(strides))
            B *= math.prod(strides)
        return x.reshape(-1, math.prod(self.size), C)


class Reroll(nn.Module):
    def __init__(self, input_size, patch_stride, unroll_schedule, stage_ends, q_pool):
        super().__init__()
        self.size = [i // s for i, s in zip(input_size, patch_stride)]
        self.schedule = {}
        size = self.size
        for i in range(stage_ends[-1] + 1):
            self.schedule[i] = unroll_schedule, size
            if i in stage_ends[:q_pool]:
                if len(unroll_schedule) > 0:
                    size = [n // s for n, s in zip(size, unroll_schedule[0])]
                unroll_schedule = unroll_schedule[1:]

    def forward(self, x: torch.Tensor, block_idx: int) -> torch.Tensor:
        schedule, size = self.schedule[block_idx]
        B, N, C = x.shape
        D = len(size)
        cur_mu_shape = [1] * D
        for strides in schedule:
            x = x.view(B, *strides, N // math.prod(strides), *cur_mu_shape, C)
            L = len(x.shape)
            permute = [0, 1 + D] + sum([list(p) for p in zip(range(1, 1 + D), range(1 + D + 1, L - 1))], []) + [L - 1]
            x = x.permute(permute)
            for i in range(D):
                cur_mu_shape[i] *= strides[i]
            x = x.reshape(B, -1, *cur_mu_shape, C)
            N = x.shape[1]
        x = x.view(B, N, *cur_mu_shape, C)
        return _undo_windowing(x, size, cur_mu_shape)


class MaskUnitAttention(nn.Module):
    def __init__(self, dim: int, dim_out: int, heads: int, q_stride: int = 1, window_size: int = 0,
                 use_mask_unit_attn: bool = False):
        super().__init__()
        self.dim, self.dim_out, self.heads, self.q_stride = dim, dim_out, heads, q_stride
        self.head_dim = dim_out // heads
        self.qkv = nn.Linear(dim, 3 * dim_out)
        self.proj = nn.Linear(dim_out, dim_out)
        self.window_size = window_size
        self.use_mask_unit_attn = use_mask_unit_attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        if self.use_mask_unit_attn:
            num_windows = N // (self.q_stride * self.window_size)
            qkv = self.qkv(x).reshape(B, -1, num_windows, 3, self.heads, self.head_dim).permute(3, 0, 4, 2, 1, 5)
            q, k, v = qkv.unbind(0)
            if self.q_stride > 1:
                q = q.view(B, self.heads, num_windows, self.q_stride, -1, self.head_dim).amax(dim=3)
            # our change (speed, same math): SDPA on 4D [B, heads*windows, tokens, d]; the 5D call ran ~14x slower
            tq, tk = q.shape[3], k.shape[3]
            x = F.scaled_dot_product_attention(q.reshape(B, -1, tq, self.head_dim), k.reshape(B, -1, tk, self.head_dim),
                                               v.reshape(B, -1, tk, self.head_dim))
            x = x.view(B, self.heads, num_windows, tq, self.head_dim)
            x = x.transpose(1, 3).reshape(B, -1, self.dim_out)
        else:
            qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            if self.q_stride > 1:
                q = q.view(B, self.heads, self.q_stride, -1, self.head_dim).amax(dim=2)
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            fn = GLOBAL_ATTN["fn"]
            x = _sdpa_global(q, k, v) if fn is None else fn(q, k, v)
            x = x.transpose(1, 2).reshape(B, -1, self.dim_out)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class HieraBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, heads: int, mlp_ratio: float = 4.0, q_stride: int = 1,
                 window_size: int = 0, use_mask_unit_attn: bool = False):
        super().__init__()
        self.dim, self.dim_out = dim, dim_out
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.do_expand = dim != dim_out
        self.proj = nn.Linear(dim, dim_out) if self.do_expand else None
        self.attn = MaskUnitAttention(dim, dim_out, heads, q_stride, window_size, use_mask_unit_attn)
        self.norm2 = nn.LayerNorm(dim_out, eps=1e-6)
        self.mlp = Mlp(dim_out, int(dim_out * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        if self.do_expand:
            x = self.proj(x_norm)
            x = x.view(x.shape[0], self.attn.q_stride, -1, x.shape[-1]).amax(dim=1)
        x = x + self.attn(x_norm)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, kernel, stride, padding):
        super().__init__()
        self.proj = nn.Conv2d(dim_in, dim_out, kernel_size=kernel, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.reshape(x.shape[0], x.shape[1], -1).transpose(2, 1)


class Hiera(nn.Module):
    """Hiera (timm defaults) without the classifier head; ``forward_intermediates`` gives the stage outputs."""

    def __init__(self, img_size: Tuple[int, int] = (2048, 2048), in_chans: int = 4, embed_dim: int = 112,
                 num_heads: int = 2, stages: Sequence[int] = (2, 3, 16, 3), q_pool: int = 3,
                 q_stride: Tuple[int, int] = (2, 2), mask_unit_size: Tuple[int, int] = (8, 8),
                 mask_unit_attn: Sequence[bool] = (True, True, False, False), dim_mul: float = 2.0,
                 head_mul: float = 2.0, patch_kernel=(7, 7), patch_stride=(4, 4), patch_padding=(3, 3),
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.img_size = tuple(img_size)
        self.patch_stride = patch_stride
        self.tokens_spatial_shape = [i // s for i, s in zip(img_size, patch_stride)]
        num_tokens = math.prod(self.tokens_spatial_shape)
        flat_mu_size = math.prod(mask_unit_size)
        flat_q_stride = math.prod(q_stride)
        self.q_pool, self.q_stride = q_pool, q_stride
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        self.patch_embed = PatchEmbed(in_chans, embed_dim, patch_kernel, patch_stride, patch_padding)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        sched = [q_stride] * len(self.stage_ends[:-1])
        self.unroll = Unroll(img_size, patch_stride, sched)
        self.reroll = Reroll(img_size, patch_stride, sched, self.stage_ends, q_pool)
        q_pool_blocks = [x + 1 for x in self.stage_ends[:q_pool]]
        cur_stage = 0
        self.blocks = nn.ModuleList()
        self.feature_channels: List[int] = []
        for i in range(sum(stages)):
            dim_out = embed_dim
            use_mask_unit_attn = mask_unit_attn[cur_stage]
            if i - 1 in self.stage_ends:
                dim_out = int(embed_dim * dim_mul)
                num_heads = int(num_heads * head_mul)
                cur_stage += 1
                if i in q_pool_blocks:
                    flat_mu_size //= flat_q_stride
            self.blocks.append(HieraBlock(embed_dim, dim_out, num_heads, mlp_ratio,
                                          flat_q_stride if i in q_pool_blocks else 1, flat_mu_size,
                                          use_mask_unit_attn))
            embed_dim = dim_out
            if i in self.stage_ends:
                self.feature_channels.append(dim_out)

    def forward_intermediates(self, x: torch.Tensor, nhwc: bool = False) -> List[torch.Tensor]:
        """Stage outputs, NCHW (timm features_only layout) or NHWC [B, h, w, C] when ``nhwc`` (our fast path)."""
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.unroll(x)
        out = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.stage_ends:
                r = self.reroll(x, i)
                out.append(r if nhwc else r.permute(0, 3, 1, 2))
        return out


class HieraFeatures(nn.Module):
    """timm ``features_only`` wrapper equivalent (keeps the ``model.`` key prefix)."""

    def __init__(self, img_size: Tuple[int, int] = (2048, 2048), in_chans: int = 4):
        super().__init__()
        self.model = Hiera(img_size=img_size, in_chans=in_chans)

    def channels(self) -> List[int]:
        return list(self.model.feature_channels)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.model.forward_intermediates(x)


def resize_pos_embed(pos: torch.Tensor, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> torch.Tensor:
    """Bicubic resize of a [1, N, C] absolute position table between token grids (upstream's loader rule)."""
    if tuple(src_hw) == tuple(dst_hw):
        return pos
    C = pos.shape[2]
    v = pos.permute(0, 2, 1).reshape(1, C, src_hw[0], src_hw[1]).float()
    v = F.interpolate(v, size=tuple(dst_hw), mode="bicubic", align_corners=False)
    return v.flatten(2).transpose(1, 2).to(pos.dtype)


def sdpa_or(fn: Optional[Callable]) -> None:
    GLOBAL_ATTN["fn"] = fn
