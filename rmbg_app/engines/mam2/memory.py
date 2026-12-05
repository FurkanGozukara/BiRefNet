# Vendored from github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (sam2/modeling/memory_attention.py,
# sam2/modeling/memory_encoder.py); dropout removed (inference), trimap branch omitted (insert_trimap=False).
"""Memory attention (RoPE transformer over past-frame memories) and the mask memory encoder."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .common import LayerNorm2d, PositionEmbeddingSine, get_clones
from .decoder import RoPEAttention


class MemoryAttentionLayer(nn.Module):
    def __init__(self, d_model: int = 256, dim_feedforward: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.self_attn = RoPEAttention(embedding_dim=256, num_heads=1, downsample_rate=1, rope_theta=10000.0,
                                       feat_sizes=(64, 64))
        self.cross_attn_image = RoPEAttention(embedding_dim=256, num_heads=1, downsample_rate=1, rope_theta=10000.0,
                                              feat_sizes=(64, 64), rope_k_repeat=True, kv_in_dim=64)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, memory, pos: Optional[Tensor] = None, query_pos: Optional[Tensor] = None,
                num_k_exclude_rope: int = 0) -> torch.Tensor:
        # self-attention (pos_enc_at_attn=False)
        tgt2 = self.norm1(tgt)
        tgt = tgt + self.self_attn(tgt2, tgt2, v=tgt2)
        # cross-attention (pos enc at keys only)
        tgt2 = self.norm2(tgt)
        kw = {"num_k_exclude_rope": num_k_exclude_rope} if num_k_exclude_rope > 0 else {}
        tgt = tgt + self.cross_attn_image(q=tgt2, k=memory + pos, v=memory, **kw)
        tgt2 = self.norm3(tgt)
        return tgt + self.linear2(F.relu(self.linear1(tgt2)))


class MemoryAttention(nn.Module):
    def __init__(self, d_model: int = 256, num_layers: int = 4):
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(MemoryAttentionLayer(d_model), num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)

    def forward(self, curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens: int = 0):
        if isinstance(curr, list):
            curr, curr_pos = curr[0], curr_pos[0]
        output = curr
        if curr_pos is not None:  # pos_enc_at_input
            output = output + 0.1 * curr_pos
        # batch first
        output = output.transpose(0, 1)
        curr_pos = curr_pos.transpose(0, 1)
        memory = memory.transpose(0, 1)
        memory_pos = memory_pos.transpose(0, 1)
        for layer in self.layers:
            output = layer(tgt=output, memory=memory, pos=memory_pos, query_pos=curr_pos,
                           num_k_exclude_rope=num_obj_ptr_tokens)
        return self.norm(output).transpose(0, 1)


class MaskDownSampler(nn.Module):
    """Downsample a mask by 16 in four stride-2 conv + LayerNorm2d + GELU steps, then project to 256 channels."""

    def __init__(self, embed_dim=256, kernel_size=3, stride=2, padding=1, total_stride=16, activation=nn.GELU):
        super().__init__()
        num_layers = int(math.log2(total_stride) // math.log2(stride))
        self.encoder = nn.Sequential()
        mask_in_chans, mask_out_chans = 1, 1
        for _ in range(num_layers):
            mask_out_chans = mask_in_chans * (stride ** 2)
            self.encoder.append(nn.Conv2d(mask_in_chans, mask_out_chans, kernel_size=kernel_size, stride=stride,
                                          padding=padding))
            self.encoder.append(LayerNorm2d(mask_out_chans))
            self.encoder.append(activation())
            mask_in_chans = mask_out_chans
        self.encoder.append(nn.Conv2d(mask_out_chans, embed_dim, kernel_size=1))

    def forward(self, x):
        return self.encoder(x)


class CXBlock(nn.Module):
    """ConvNeXt block: DwConv -> LayerNorm2d -> Linear -> GELU -> Linear (layer scale)."""

    def __init__(self, dim=256, kernel_size=7, padding=3, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x):
        inp = x
        x = self.norm(self.dwconv(x)).permute(0, 2, 3, 1)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = (self.gamma * x).permute(0, 3, 1, 2)
        return inp + x


class Fuser(nn.Module):
    def __init__(self, num_layers=2, dim=256):
        super().__init__()
        self.proj = nn.Identity()
        self.layers = get_clones(CXBlock(dim), num_layers)

    def forward(self, x):
        x = self.proj(x)
        for layer in self.layers:
            x = layer(x)
        return x


class MemoryEncoder(nn.Module):
    def __init__(self, out_dim=64, in_dim=256):
        super().__init__()
        self.mask_downsampler = MaskDownSampler(kernel_size=3, stride=2, padding=1)
        self.pix_feat_proj = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.fuser = Fuser(num_layers=2, dim=in_dim)
        self.position_encoding = PositionEmbeddingSine(64, normalize=True, scale=None, temperature=10000)
        self.out_proj = nn.Conv2d(in_dim, out_dim, kernel_size=1) if out_dim != in_dim else nn.Identity()

    def forward(self, pix_feat: torch.Tensor, masks: torch.Tensor, skip_mask_sigmoid: bool = True):
        if not skip_mask_sigmoid:
            masks = F.sigmoid(masks)
        masks = self.mask_downsampler(masks)
        pix_feat = pix_feat.to(masks.device)
        x = self.pix_feat_proj(pix_feat)
        x = self.fuser(x + masks)
        x = self.out_proj(x)
        pos = self.position_encoding(x).to(x.dtype)
        return {"vision_features": x, "vision_pos_enc": [pos]}
