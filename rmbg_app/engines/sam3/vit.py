# Vendored from facebookresearch/sam3 sam3/model/{vitdet.py,necks.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""SAM 3.1 vision trunk (ViTDet-style ViT-L+, 1008 px, patch 14) and the three-head simple-FPN neck."""
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common import PositionEmbeddingSine, apply_rotary_enc, compute_axial_cis, sdpa


def window_partition(x: Tensor, ws: int):
    B, H, W, C = x.shape
    pad_h = (ws - H % ws) % ws
    pad_w = (ws - W % ws) % ws
    if pad_h or pad_w:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // ws, ws, Wp // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, C), (Hp, Wp)


def window_unpartition(windows: Tensor, ws: int, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // ws // ws)
    x = windows.reshape(B, Hp // ws, Wp // ws, ws, ws, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, -1)
    return x[:, :H, :W, :] if (Hp > H or Wp > W) else x


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, input_size, rope_scale):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.site = "vit_w" if input_size[0] <= 32 else "vit_g"
        # complex RoPE table; kept out of the state dict and moved lazily to the input device
        self._freqs_cpu = compute_axial_cis(self.head_dim, input_size[0], input_size[1], scale_pos=rope_scale)
        self._freqs = {}

    def _freqs_on(self, device):
        key = str(device)
        f = self._freqs.get(key)
        if f is None:
            f = self._freqs_cpu.to(device)
            self._freqs[key] = f
        return f

    def forward(self, x: Tensor) -> Tensor:
        B, H, W, _ = x.shape
        L = H * W
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = apply_rotary_enc(q, k, self._freqs_on(x.device))
        x = sdpa(q, k, v, site=self.site)
        x = x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, window_size, input_size, rope_scale, mlp_hidden=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        attn_size = input_size if window_size == 0 else (window_size, window_size)
        self.attn = Attention(dim, num_heads, attn_size, rope_scale if window_size == 0 else 1.0)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = Mlp(dim, mlp_hidden or int(dim * mlp_ratio))
        self.window_size = window_size

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, patch, in_chans, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch, stride=patch, bias=False)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class ViT(nn.Module):
    """SAM 3 / 3.1 trunk: img 1008, patch 14, dim 1024, depth 32, 16 heads, window 24, global (7, 15, 23, 31)."""

    def __init__(self, img_size=1008, pretrain_img_size=336, patch_size=14, embed_dim=1024, depth=32, num_heads=16,
                 mlp_ratio=4.625, window_size=24, global_att_blocks=(7, 15, 23, 31), mlp_hidden=None):
        # mlp_hidden: the INT8 file zero-pads the MLP width 4736 -> 4864 (exact) so fc2 uses 256-wide ConvRot groups
        super().__init__()
        self.patch_embed = PatchEmbed(patch_size, 3, embed_dim)
        n = (pretrain_img_size // patch_size) ** 2 + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, n, embed_dim))
        grid = img_size // patch_size
        self.blocks = nn.ModuleList()
        for i in range(depth):
            ws = 0 if i in global_att_blocks else window_size
            # global blocks interpolate RoPE from the window size to the full grid
            self.blocks.append(Block(embed_dim, num_heads, mlp_ratio, ws, (grid, grid), window_size / grid, mlp_hidden))
        self.ln_pre = nn.LayerNorm(embed_dim, eps=1e-5)
        self.last_global = max(global_att_blocks)
        self.channel_list = [embed_dim]

    def _abs_pos(self, h, w):
        p = self.pos_embed[:, 1:]
        size = int(p.shape[1] ** 0.5)
        p = p.reshape(1, size, size, -1).permute(0, 3, 1, 2)
        if size != h or size != w:
            p = p.tile([1, 1, h // size + 1, w // size + 1])[:, :, :h, :w]
        return p.permute(0, 2, 3, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x)
        x = x + self._abs_pos(x.shape[1], x.shape[2])
        x = self.ln_pre(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == self.last_global:
                break
        return x.permute(0, 3, 1, 2)


def _fpn_head(dim, d_model, scale):
    cur = nn.Sequential()
    if scale == 4.0:
        cur.add_module("dconv_2x2_0", nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2))
        cur.add_module("gelu", nn.GELU())
        cur.add_module("dconv_2x2_1", nn.ConvTranspose2d(dim // 2, dim // 4, kernel_size=2, stride=2))
        out_dim = dim // 4
    elif scale == 2.0:
        cur.add_module("dconv_2x2", nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2))
        out_dim = dim // 2
    else:
        out_dim = dim
    cur.add_module("conv_1x1", nn.Conv2d(out_dim, d_model, kernel_size=1))
    cur.add_module("conv_3x3", nn.Conv2d(d_model, d_model, kernel_size=3, padding=1))
    return cur


class TriNeck(nn.Module):
    """Simple FPN with three heads: detector (`convs`), interactive SAM (`interactive_convs`), propagation."""

    def __init__(self, trunk: ViT, d_model=256, scale_factors=(4.0, 2.0, 1.0)):
        super().__init__()
        self.trunk = trunk
        self.position_encoding = PositionEmbeddingSine(d_model)
        dim = trunk.channel_list[-1]
        self.convs = nn.ModuleList([_fpn_head(dim, d_model, s) for s in scale_factors])
        self.interactive_convs = deepcopy(self.convs)
        self.propagation_convs = deepcopy(self.convs)

    def run_heads(self, x: Tensor, heads=("sam3", "interactive", "propagation")):
        """Returns {head: (features list [288, 144, 72], pos list)} for the requested heads."""
        table = {"sam3": self.convs, "interactive": self.interactive_convs, "propagation": self.propagation_convs}
        out = {}
        for name in heads:
            feats, pos = [], []
            for conv in table[name]:
                f = conv(x)
                feats.append(f)
                pos.append(self.position_encoding(f).to(f.dtype))
            out[name] = (feats, pos)
        return out
