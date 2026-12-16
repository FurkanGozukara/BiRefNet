# Vendored from huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K @ 4ffda5eefd6caae72f08f66f6867de6cc6a4aab2 blocks_birefnet_v2.py + modeling_birefnet_v2.py + configuration_birefnet_v2.py (port of github.com/ZhengPeng7/BiRefNet-V2 @ 88b1eaa models/birefnet_v2, models/modules, models/outward_ref/gradient.py); inference only, timm DINOv3 replaced by rmbg_app.engines.dinov3_vit.
"""BiRefNet-V2: DINOv3 encoder + pyramid necks + five-stage decoder with gated inward reference (image patches) and
the "gradient" outward reference. Module names follow the released state dicts (``bb.*`` converted to the shared
DINOv3 layout on load). Removed for inference: training-only heads (``conv_ms_spvns``, ``gdt_convs_pred``), the
unused BoundaryAware / two-branch variants, and the internal resize (the engine feeds the working size directly).
Runs in float32 or under bfloat16 autocast (the precision it was trained and evaluated in); float16 overflows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from . import dinov3_vit as vit

# backbone key -> (shared ViT config, indices of the blocks whose outputs feed the decoder)
BACKBONES = {
    "dino_v3_s": ("dinov3_s", (3, 5, 7, 11)),
    "dino_v3_s_plus": ("dinov3_s_plus", (3, 5, 7, 11)),
    "dino_v3_b": ("dinov3_b", (3, 5, 7, 11)),
    "dino_v3_l": ("dinov3_l", (5, 11, 17, 23)),
}


@dataclass
class V2Config:
    bb: str = "dino_v3_l"
    out_ref: str = "gradient"
    or_gradient: dict = field(default_factory=lambda: {"feature_block": "sepconv", "inject": True, "hidden_channels": 16})
    dec_ipt: bool = True
    dec_ipt_split: bool = True
    dec_ipt_overlap: float = 0.2
    ir_patch_layout: str = "s2d"
    dec_ipt_compress: int = 64
    inward_ref_channels: tuple = (96, 96, 96, 96, 96)
    use_SGG: bool = True
    sgg_window_size: int = 16
    squeeze_block: str = "BasicDecBlk_x1"
    dual_branch_use_boundary: bool = True
    dual_branch_use_context: bool = True
    norm: str = "LN"
    act: str = "GELU"
    dec_channels_inter: int = 64

    @property
    def lateral_channels_in_collection(self):
        return [vit.CONFIGS[BACKBONES[self.bb][0]].dim] * 4


# ---------- models/modules/utils.py ----------

def parse_overlap(overlap, ks_h, ks_w):
    def parse_single(val, ks):
        return int(val * ks) if val < 1 else int(val)

    if isinstance(overlap, (list, tuple)):
        return parse_single(overlap[0], ks_h), parse_single(overlap[1], ks_w)
    return parse_single(overlap, ks_h), parse_single(overlap, ks_w)


def image2patches(image, ks_h=2, ks_w=2, patch_ref=None, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=0):
    """Split image into patches and merge into channel dimension."""
    if patch_ref is not None:
        ks_h, ks_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)
    if overlap_h == 0 and overlap_w == 0:
        return rearrange(image, transformation, hg=ks_h, wg=ks_w)
    B, C, H, W = image.shape
    patch_h = ks_h + 2 * overlap_h
    patch_w = ks_w + 2 * overlap_w
    padded = F.pad(image, (overlap_w, overlap_w, overlap_h, overlap_h), mode='reflect')
    patches = padded.unfold(2, patch_h, ks_h).unfold(3, patch_w, ks_w)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
    out_h, out_w = H // ks_h, W // ks_w
    return patches.view(B, C * patch_h * patch_w, out_h, out_w)


def get_patch_channels(in_channels, ks_h, ks_w, overlap=0):
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)
    return in_channels * (ks_h + 2 * overlap_h) * (ks_w + 2 * overlap_w)


def build_act_layer(act_layer):
    return {'GELU': nn.GELU, 'ReLU': nn.ReLU}[act_layer]()


def build_norm_layer(dim, norm_layer, in_format='channels_first', out_format='channels_first', eps=1e-6):
    layers = []
    if norm_layer == 'LN':
        if in_format == 'channels_first':
            layers.append(to_channels_last())
        layers.append(nn.LayerNorm(dim, eps=eps))
        if out_format == 'channels_first':
            layers.append(to_channels_first())
    elif norm_layer == 'BN':
        layers.append(nn.BatchNorm2d(dim, eps=eps))
    else:
        raise NotImplementedError(f'build_norm_layer does not support {norm_layer}')
    return nn.Sequential(*layers)


class to_channels_first(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class to_channels_last(nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 3, 1)


# ---------- models/modules/aspp.py ----------

class _ASPPModule(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, padding, dilation, *, config):
        super().__init__()
        self.atrous_conv = nn.Conv2d(in_channels, planes, kernel_size=kernel_size, stride=1, padding=padding,
                                     dilation=dilation, bias=False)
        self.norm = build_norm_layer(planes, config.norm)
        self.act = build_act_layer(config.act)

    def forward(self, x):
        return self.act(self.norm(self.atrous_conv(x)))


class ASPP(nn.Module):
    def __init__(self, in_channels=64, out_channels=None, output_stride=16, *, config):
        super().__init__()
        out_channels = out_channels or in_channels
        mid_channels = 256
        dilations = [1, 6, 12, 18] if output_stride == 16 else [1, 12, 24, 36]
        self.aspp1 = _ASPPModule(in_channels, mid_channels, 1, padding=0, dilation=dilations[0], config=config)
        self.aspp2 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[1], dilation=dilations[1], config=config)
        self.aspp3 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[2], dilation=dilations[2], config=config)
        self.aspp4 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[3], dilation=dilations[3], config=config)
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                             nn.Conv2d(in_channels, mid_channels, 1, stride=1, bias=False),
                                             build_norm_layer(mid_channels, config.norm),
                                             build_act_layer(config.act))
        self.conv1 = nn.Conv2d(mid_channels * 5, out_channels, 1, bias=False)
        self.norm1 = build_norm_layer(out_channels, config.norm)
        self.act = build_act_layer(config.act)

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x1.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)
        return self.act(self.norm1(self.conv1(x)))


# ---------- models/modules/attention.py ----------

class FFN(nn.Module):
    """Token-input FFN: expects and returns (B, N, C)."""
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x_token):
        return self.fc2(self.act(self.fc1(x_token)))


class LargeKernelAttention(nn.Module):
    """VAN-style LKA: DW 5x5 + DW 7x7 (dilation 3) + PW 1x1 -> multiplicative attention."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.dw_dilated = nn.Conv2d(dim, dim, 7, 1, 9, groups=dim, dilation=3)
        self.pw = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x):
        return x * self.pw(self.dw_dilated(self.dw(x)))


class LKABlock(nn.Module):
    """Context branch via large-kernel depthwise attention."""
    def __init__(self, dim, num_heads=8, mlp_ratio=2., *, config, **kwargs):
        super().__init__()
        self.norm1 = build_norm_layer(dim, config.norm)
        self.proj_in = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act = build_act_layer(config.act)
        self.lka = LargeKernelAttention(dim)
        self.proj_out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim=dim, hidden_dim=int(dim * mlp_ratio))

    def forward(self, x):
        B, C, H, W = x.shape
        x = x + self.proj_out(self.lka(self.act(self.proj_in(self.norm1(x)))))
        x_token = x.flatten(2).transpose(1, 2)
        ffn_out = self.ffn(self.norm2(x_token))
        return x + ffn_out.transpose(1, 2).reshape(B, C, H, W)


class DualBranchDISBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=2., *, config):
        super().__init__()
        self.use_boundary = config.dual_branch_use_boundary
        self.use_context = config.dual_branch_use_context
        if self.use_boundary:
            self.boundary_branch = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
                build_act_layer(config.act),
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
            )
        if self.use_context:
            self.context_branch = LKABlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, config=config)
        if self.use_boundary and self.use_context:
            self.fusion_gate = nn.Sequential(nn.Conv2d(dim * 2, dim, 1, 1, 0), nn.Sigmoid())
            self.fusion_proj = nn.Conv2d(dim * 2, dim, 1, 1, 0)

    def forward(self, x):
        if self.use_boundary and self.use_context:
            boundary_feat = self.boundary_branch(x)
            context_feat = self.context_branch(x)
            concat = torch.cat([boundary_feat, context_feat], dim=1)
            gate = self.fusion_gate(concat)
            fused = self.fusion_proj(concat)
            return gate * boundary_feat + (1 - gate) * context_feat + fused * 0.1
        if self.use_boundary:
            return self.boundary_branch(x)
        return self.context_branch(x)


# ---------- models/modules/decoder_blocks.py ----------

class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, aspp=False, *, config):
        super().__init__()
        inter_channels = config.dec_channels_inter
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        self.aspp = ASPP(in_channels=inter_channels, config=config) if aspp else None
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.norm_out = build_norm_layer(out_channels, config.norm)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                                          build_norm_layer(out_channels, config.norm))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act_in(self.norm_in(self.conv_in(x)))
        if self.aspp is not None:
            out = self.aspp(out)
        out = self.norm_out(self.conv_out(out))
        return out + identity


class BasicDecBlkDualBranch(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, *, config):
        super().__init__()
        inter_channels = config.dec_channels_inter
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)
        self.dual_branch = DualBranchDISBlock(dim=inter_channels, num_heads=max(1, inter_channels // 16), mlp_ratio=2.,
                                              config=config)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                                          build_norm_layer(out_channels, config.norm))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act_in(self.norm_in(self.conv_in(x)))
        out = self.dual_branch(out)
        out = self.norm_out(self.conv_out(out))
        return out + identity


# ---------- models/modules/layers.py ----------

class SemanticallyGuidedGateConv(nn.Module):
    """Convolutional SGG: fuses semantic + detail via 1x1 + 3x3 depthwise-separable convs into a sigmoid gate."""
    def __init__(self, semantic_channels, high_freq_channels, *, config):
        super().__init__()
        mid_channels = max(16, high_freq_channels // 4)
        self.conv_sem_align = nn.Conv2d(semantic_channels, mid_channels, 1, bias=False)
        self.conv_det_align = nn.Conv2d(high_freq_channels, mid_channels, 1, bias=False)
        self.branch_1x1 = nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels * 2, 3, padding=1, groups=mid_channels * 2, bias=False),
            nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False))
        self.norm = build_norm_layer(mid_channels, config.norm)
        self.act = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(mid_channels, high_freq_channels, kernel_size=1, bias=True)

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)
        x_fused = torch.cat([self.conv_sem_align(x_semantic), self.conv_det_align(x_high_freq)], dim=1)
        g = self.act(self.norm(self.branch_1x1(x_fused) + self.branch_3x3(x_fused)))
        return x_high_freq * torch.sigmoid(self.conv_out(g))


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, use_norm=True, use_act=True, *, config):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=not use_norm)
        self.norm = build_norm_layer(embed_dim, config.norm) if use_norm else nn.Identity()
        self.act = build_act_layer(config.act) if use_act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class SimpleConvs(nn.Module):
    def __init__(self, in_channels, out_channels, inter_channels=64, compress_dim=None, use_norm=True, use_act=True, *,
                 config):
        super().__init__()
        if inter_channels is None:
            inter_channels = min(in_channels, 64)
        if compress_dim and in_channels > compress_dim:
            self.compress = PatchEmbedding(in_channels, compress_dim, use_norm, use_act, config=config)
            in_channels = compress_dim
        else:
            self.compress = None
        layers = [nn.Conv2d(in_channels, inter_channels, 3, 1, 1, bias=not use_norm)]
        if use_norm:
            layers.append(build_norm_layer(inter_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))
        layers.append(nn.Conv2d(inter_channels, out_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(out_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        if self.compress is not None:
            x = self.compress(x)
        return self.blocks(x)


class SemanticallyGuidedGateWindowAttn(nn.Module):
    """Window cross-attention SGG: detail queries semantic (key/value) per window."""
    def __init__(self, semantic_channels, high_freq_channels, *, config):
        super().__init__()
        self.window_size = config.sgg_window_size
        attn_dim = max(32, high_freq_channels)
        num_heads = max(1, attn_dim // 16)
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.attn_dim = attn_dim
        self.q_proj = nn.Sequential(nn.Conv2d(high_freq_channels, attn_dim, 1, bias=False),
                                    build_norm_layer(attn_dim, config.norm))
        self.kv_proj = nn.Sequential(nn.Conv2d(semantic_channels, attn_dim * 2, 1, bias=False),
                                     build_norm_layer(attn_dim * 2, config.norm))
        self.out_proj = nn.Conv2d(attn_dim, high_freq_channels, 1, bias=False)
        self.gate_proj = nn.Conv2d(high_freq_channels, high_freq_channels, 1, bias=True)

    def _sdpa(self, q, k, v):
        # q/k/v arrive fp32 under autocast (LayerNorm is promoted); cast them so flash / mem-efficient SDPA can run.
        if torch.is_autocast_enabled('cuda'):
            dt = torch.get_autocast_dtype('cuda')
            q, k, v = q.to(dt), k.to(dt), v.to(dt)
        q = q.contiguous() if q.stride(-1) != 1 else q
        k = k.contiguous() if k.stride(-1) != 1 else k
        v = v.contiguous() if v.stride(-1) != 1 else v
        return F.scaled_dot_product_attention(q, k, v)

    def _attention(self, q, kv, B, H, W):
        N = H * W
        q = q.flatten(2).reshape(B, self.num_heads, self.head_dim, N).transpose(2, 3)
        kv = kv.flatten(2).reshape(B, 2, self.num_heads, self.head_dim, N).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        return self._sdpa(q, k, v).transpose(2, 3).reshape(B, self.attn_dim, H, W)

    def _window_attention(self, q, kv, B, H, W):
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            kv = F.pad(kv, (0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws
        Bw = B * nH * nW
        N_win = ws * ws
        q = q.reshape(B, self.attn_dim, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim, N_win)
        kv = kv.reshape(B, self.attn_dim * 2, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim * 2, N_win)
        q = q.reshape(Bw, self.num_heads, self.head_dim, N_win).transpose(2, 3)
        kv = kv.reshape(Bw, 2, self.num_heads, self.head_dim, N_win).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        attn_out = self._sdpa(q, k, v)
        attn_out = attn_out.transpose(2, 3).reshape(Bw, self.attn_dim, ws, ws)
        attn_out = attn_out.view(B, nH, nW, self.attn_dim, ws, ws).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, self.attn_dim, Hp, Wp)
        if pad_h > 0 or pad_w > 0:
            attn_out = attn_out[:, :, :H, :W]
        return attn_out

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)
        B, _, H, W = x_high_freq.shape
        q = self.q_proj(x_high_freq)
        kv = self.kv_proj(x_semantic)
        ws = self.window_size
        if H <= ws and W <= ws:
            attn_out = self._attention(q, kv, B, H, W)
        else:
            attn_out = self._window_attention(q, kv, B, H, W)
        gate = torch.sigmoid(self.gate_proj(self.out_proj(attn_out)))
        return x_high_freq * gate


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, ks=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ks, s, p)

    def forward(self, x):
        return self.conv(x)


# ---------- models/outward_ref/gradient.py (inference part) ----------

class _GradientStage(nn.Module):
    """Per-stage OR submodule: depthwise-separable feature extractor -> multiplicative (SE) feature injection."""
    def __init__(self, in_channels, hidden_channels, norm, act, inject):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False), build_norm_layer(in_channels, norm),
            build_act_layer(act),
            nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False), build_norm_layer(hidden_channels, norm),
            build_act_layer(act))
        self.inject = inject
        if inject:
            self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def forward(self, features):
        if self.inject:
            return features * (1 + self.gdt_convs_attn(self.feat(features)).sigmoid())
        return features


class GradientOR(nn.Module):
    """Outward reference 'gradient': per decoder stage, gates the features with an edge-aware signal."""
    def __init__(self, stage_channels, *, config):
        super().__init__()
        cfg = config.or_gradient
        if cfg.get('feature_block', 'sepconv') != 'sepconv':
            raise ValueError(f"unsupported OR feature_block {cfg.get('feature_block')!r}")
        self.stages = nn.ModuleList([
            _GradientStage(c, cfg['hidden_channels'], config.norm, config.act, cfg['inject']) for c in stage_channels])

    def forward_stage(self, stage_idx, feat):
        return self.stages[stage_idx](feat)


# ---------- modeling_birefnet_v2.py ----------

class InwardReferenceModule(nn.Module):
    def __init__(self, ipt_blk, gate=None, use_gate=False):
        super().__init__()
        self.ipt_blk = ipt_blk
        self.gate = gate
        self.use_gate = use_gate

    def forward(self, patches_or_features, target_size, semantic_features=None):
        if patches_or_features.shape[-2:] != tuple(target_size):
            patches_or_features = F.interpolate(patches_or_features, size=target_size, mode='bilinear', align_corners=True)
        inward_ref = self.ipt_blk(patches_or_features)
        if self.use_gate and self.gate is not None:
            inward_ref = self.gate(semantic_features, inward_ref)
        return inward_ref


class Decoder(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.config = config
        # DINOv3 features are single-scale: the pyramid necks map them to these decoder input channels.
        self.manually_controlled_decoder_in_channels = [1536, 768, 384, 192]
        self.pyramid_necks = nn.ModuleList([BasicLatBlk(channels[i], self.manually_controlled_decoder_in_channels[i])
                                            for i in range(4)])
        self.split = config.dec_ipt_split
        self.overlap = config.dec_ipt_overlap
        self.ipt_transformation = {
            's2d': 'b c (h hg) (w wg) -> b (c hg wg) h w',
            'grid_split': 'b c (hg h) (wg w) -> b (c hg wg) h w',
        }[config.ir_patch_layout]
        ic = 64
        ks_values = [32, 16, 8, 4, 1]  # patch sizes for each stage
        ipt_blk_in_channels = [get_patch_channels(3, ks, ks, self.overlap) for ks in ks_values] if self.split else [3] * 5
        _ipt_ref = self.manually_controlled_decoder_in_channels
        ipt_blk_out_channels = [(round(_ipt_ref[min(i, 3)] * v) if isinstance(v, float) else v)
                                for i, v in enumerate(config.inward_ref_channels)]
        bb_neck_out_channels = list(self.manually_controlled_decoder_in_channels)
        dec_blk_out_channels = bb_neck_out_channels[1:] + [bb_neck_out_channels[-1] // 2]
        dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[i] for i in range(len(bb_neck_out_channels))]
        ipt_blks = [SimpleConvs(ipt_blk_in_channels[i], ipt_blk_out_channels[i], inter_channels=ic,
                                compress_dim=config.dec_ipt_compress, config=config) if ipt_blk_out_channels[i] > 0 else None
                    for i in range(5)]
        gates_semantic_channels = bb_neck_out_channels + [dec_blk_out_channels[3]]
        gates = [(SemanticallyGuidedGateWindowAttn if i < 4 else SemanticallyGuidedGateConv)(
            semantic_channels=gates_semantic_channels[i], high_freq_channels=ipt_blk_out_channels[i], config=config)
            if ipt_blk_out_channels[i] > 0 else None for i in range(5)]
        self.inward_refs = nn.ModuleDict({str(i): InwardReferenceModule(ipt_blks[i], gates[i], config.use_SGG)
                                          for i in range(5) if ipt_blk_out_channels[i] > 0})
        self.decoder_blocks = nn.ModuleList([BasicDecBlkDualBranch(dec_blk_in_channels[i], dec_blk_out_channels[i],
                                                                   config=config) for i in range(4)])
        in_ch_out = dec_blk_out_channels[3] + ipt_blk_out_channels[4]
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))
        self.or_module = GradientOR(dec_blk_out_channels[:3], config=config)

    def _inward(self, idx, x, ref):
        patches = image2patches(x, patch_ref=ref, transformation=self.ipt_transformation, overlap=self.overlap) \
            if self.split else x
        return self.inward_refs[idx](patches, ref.shape[2:], ref)

    def forward(self, features):
        x, x1, x2, x3, x4 = features
        feature_list = [x4, x3, x2, x1]
        size_templates = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (5, 4, 3, 2)]
        for i in range(4):
            feature_list[i] = F.interpolate(feature_list[i], size=size_templates[i], mode='bilinear', align_corners=True)
            feature_list[i] = self.pyramid_necks[i](feature_list[i])
        prev_output = None
        for stage_idx in range(3):
            curr_feat = feature_list[stage_idx]
            if prev_output is not None:
                curr_feat = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True) + curr_feat
            if str(stage_idx) in self.inward_refs:
                curr_feat = torch.cat((curr_feat, self._inward(str(stage_idx), x, curr_feat)), 1)
            prev_output = self.or_module.forward_stage(stage_idx, self.decoder_blocks[stage_idx](curr_feat))
        curr_feat = feature_list[3]
        curr_feat = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True) + curr_feat
        if '3' in self.inward_refs:
            curr_feat = torch.cat((curr_feat, self._inward('3', x, curr_feat)), 1)
        curr_output = self.decoder_blocks[3](curr_feat)
        curr_output = F.interpolate(curr_output, size=x.shape[2:], mode='bilinear', align_corners=True)
        if '4' in self.inward_refs:
            curr_output = torch.cat((curr_output, self._inward('4', x, curr_output)), 1)
        return self.conv_out1(curr_output)


class BiRefNetV2(nn.Module):
    def __init__(self, config: V2Config):
        super().__init__()
        self.config = config
        vit_key, self.take = BACKBONES[config.bb]
        self.bb = vit.DinoV3ViT(vit.CONFIGS[vit_key])
        channels = config.lateral_channels_in_collection
        squeeze_num = int(config.squeeze_block.split('_x')[1])
        self.squeeze_module = nn.Sequential(*[BasicDecBlk(channels[0], channels[0], config=config, aspp=True)
                                              for _ in range(squeeze_num)])
        self.decoder = Decoder(channels, config)

    def forward(self, x):
        """x: (B, 3, H, W) ImageNet-normalised at the working size (multiples of 32). Returns logits (B, 1, H, W)."""
        x1, x2, x3, x4 = self.bb(x, self.take)
        x4 = self.squeeze_module(x4)
        return self.decoder([x, x1, x2, x3, x4])


# ----------------------------------------------------------------------------- checkpoint conversion

TRAINING_ONLY = ("decoder.conv_ms_spvns.", ".gdt_convs_pred.")


def detect_backbone(sd: Dict[str, torch.Tensor]) -> str:
    w = sd.get("bb.patch_embed.weight", sd.get("bb.model.patch_embed.proj.weight"))
    if w is None:
        raise ValueError("not a BiRefNet-V2 checkpoint (no backbone patch embedding)")
    dim = int(w.shape[0])
    if dim == 1024:
        return "dino_v3_l"
    if dim == 768:
        return "dino_v3_b"
    swiglu = any(k.endswith("mlp.fc1_g.weight") for k in sd) or \
        int(sd.get("bb.blocks.0.mlp.fc1.weight", torch.empty(0, 0)).shape[0]) == 2 * 1536
    return "dino_v3_s_plus" if swiglu else "dino_v3_s"


def convert_upstream(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Released state dict (timm backbone under bb.model.*, training-only heads) -> this module's keys."""
    sd = {k: v for k, v in sd.items() if not any(t in k for t in TRAINING_ONLY)}
    return vit.convert_timm(sd, "bb.model.", "bb.")


def is_upstream(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("bb.model.") for k in sd)
