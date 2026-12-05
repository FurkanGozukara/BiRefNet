# Vendored from github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (mam2/models/matting.py,
# mam2/models/mematte/{vit,utils,layers,detail_capture}.py); timm/fairscale removed, training paths removed.
"""MEMatte ViT-S lightweight matter: RGB + trimap -> alpha (token routing keeps <= 12000 tokens in global attention)."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import LayerNorm2d

ATTN = {"impl": "sdpa"}  # "sdpa" (memory-efficient kernels) or "manual" (upstream q@k^T + softmax, for parity checks)


def window_partition(x, window_size):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows, window_size, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


_REL_IDX = {}


def get_rel_pos(q_size, k_size, rel_pos):
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = F.interpolate(rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
                                        size=max_rel_dist, mode="linear")
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos
    key = (q_size, k_size, str(rel_pos.device))
    idx = _REL_IDX.get(key)
    if idx is None:
        q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
        k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
        rel = q_coords - k_coords + (k_size - 1) * max(q_size / k_size, 1.0)
        idx = rel.long().to(rel_pos.device)
        _REL_IDX[key] = idx
    return rel_pos_resized[idx]


def decomposed_rel_pos(q, rel_pos_h, rel_pos_w, q_size, k_size):
    """(rel_h [B, qh, qw, kh], rel_w [B, qh, qw, kw]) terms of the decomposed relative position bias."""
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)
    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    return rel_h, rel_w


_ABS_POS = {}


def get_abs_pos(abs_pos, has_cls_token, hw):
    h, w = hw
    key = (h, w, abs_pos.data_ptr(), abs_pos.dtype, str(abs_pos.device))
    hit = _ABS_POS.get(key)
    if hit is not None:
        return hit
    if has_cls_token:
        abs_pos = abs_pos[:, 1:]
    xy_num = abs_pos.shape[1]
    size = int(math.sqrt(xy_num))
    if size != h or size != w:
        out = F.interpolate(abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2), size=(h, w),
                            mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    else:
        out = abs_pos.reshape(1, h, w, -1)
    if len(_ABS_POS) > 8:
        _ABS_POS.clear()
    _ABS_POS[key] = out
    return out


class Mlp(nn.Module):  # timm.layers.Mlp (fc1 -> GELU -> fc2), dropout-free
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, use_rel_pos=False, input_size=None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x, H, W):
        """x: [B, H, W, C] (windows) or [B, N, C] (routed tokens, no relative position bias)."""
        if x.ndim == 4:
            B, H, W, _ = x.shape
            N = H * W
        else:
            B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, N, -1).unbind(0)
        if ATTN["impl"] == "manual":
            attn = q * self.scale @ k.transpose(-2, -1)
            if self.use_rel_pos:
                rel_h, rel_w = decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
                attn = (attn.view(-1, H, W, H, W) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).view(-1, N, N)
            out = attn.softmax(dim=-1) @ v
        else:
            mask = None
            if self.use_rel_pos:
                rel_h, rel_w = decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
                mask = (rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).reshape(B, self.num_heads, N, N)
                mask = mask.to(q.dtype)
            # 4-D (B, heads, N, d): the fused flash / memory-efficient kernels reject 3-D inputs and fall back to the
            # O(N^2)-memory math kernel (up to 12000 routed tokens in the global blocks)
            shape = (B, self.num_heads, N, -1)
            out = F.scaled_dot_product_attention(q.view(shape), k.view(shape), v.view(shape), attn_mask=mask,
                                                 scale=self.scale)
            out = out.reshape(B * self.num_heads, N, -1)
        if x.ndim == 4:
            x = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        else:
            x = out.view(B, self.num_heads, N, -1).permute(0, 2, 1, 3).reshape(B, N, -1)
        return self.proj(x)


class ECA(nn.Module):
    def __init__(self, channels, b=1, gamma=2):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        k = int(abs(math.log2(channels) / gamma + b / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y).expand_as(x)


class EfficientBlock(nn.Module):
    """Cheap token mixer for tokens the router does not send through global attention."""

    def __init__(self, dim, expand_ratio=2, kernel_size=5):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * expand_ratio)
        self.act1 = nn.GELU()
        self.dwconv = nn.Conv2d(dim * expand_ratio, dim * expand_ratio, kernel_size=(kernel_size, kernel_size),
                                groups=dim * expand_ratio, padding=(kernel_size // 2, kernel_size // 2))
        self.act2 = nn.GELU()
        self.fc2 = nn.Linear(dim * expand_ratio, dim)
        self.eca = ECA(dim)

    def forward(self, x):
        x = self.act1(self.fc1(x))
        x = self.act2(self.dwconv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
        x = self.fc2(x)
        return x + self.eca(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class ResBottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_channels, act_layer=nn.GELU):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, 1, bias=False)
        self.norm1 = LayerNorm2d(bottleneck_channels)
        self.act1 = act_layer()
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, 3, padding=1, bias=False)
        self.norm2 = LayerNorm2d(bottleneck_channels)
        self.act2 = act_layer()
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, 1, bias=False)
        self.norm3 = LayerNorm2d(out_channels)

    def forward(self, x):
        residual = x
        for layer in self.children():
            x = layer(x)
        return residual + x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, use_rel_pos=False, window_size=0,
                 use_residual_block=False, input_size=None, use_efficient_block=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, use_rel_pos=use_rel_pos,
                              input_size=input_size if window_size == 0 else (window_size, window_size))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.window_size = window_size
        self.use_efficient_block = use_efficient_block
        if use_efficient_block:
            self.efficient_block = EfficientBlock(dim=dim)
        self.use_residual_block = use_residual_block
        if use_residual_block:
            self.residual = ResBottleneckBlock(dim, dim, dim // 2)

    def msa_forward(self, x, H, W):
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
            x = self.attn(x, H=H, W=W)
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        else:
            x = self.attn(x, H=H, W=W)
        return x

    def forward(self, x, policy=None):
        B, H, W, C = x.shape
        shortcut = x
        if self.use_efficient_block:
            msa = self.efficient_block(x)
            selected = policy.squeeze(-1).bool()
            if torch.any(selected):
                selected_x = x.reshape(B, -1, C)[selected].unsqueeze(0)
                slow_msa = self.msa_forward(selected_x, H=H, W=W)
                msa.masked_scatter_(selected.reshape(B, H, W, 1), slow_msa)
        else:
            msa = self.msa_forward(x, H, W).reshape(B, H, W, C)
        x = shortcut + msa
        x = x + self.mlp(self.norm2(x))
        if self.use_residual_block:
            x = self.residual(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x


class DynamicRouter(nn.Module):
    def __init__(self, embed_dim=384):
        super().__init__()
        self.in_conv = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.out_conv = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2), nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim // 4), nn.GELU(),
            nn.Linear(embed_dim // 4, 2), nn.LogSoftmax(dim=-1))

    def forward(self, x):
        x = self.in_conv(x)
        B, N, C = x.size()
        local_x = x[:, :, : C // 2]
        global_x = x[:, :, C // 2:].sum(dim=1, keepdim=True) / N
        return self.out_conv(torch.cat([local_x, global_x.expand(B, N, C // 2)], dim=-1))


class ViT(nn.Module):
    """MEMatte ViT-S/16 with 4-channel input, windowed blocks and routed global blocks (eval mode only)."""

    def __init__(self, in_chans=4, img_size=1024, patch_size=16, embed_dim=384, depth=12, num_heads=6,
                 mlp_ratio=4, qkv_bias=True, window_size=14, window_block_indexes=(0, 1, 3, 4, 6, 7, 9, 10),
                 residual_block_indexes=(2, 5, 8, 11), use_rel_pos=True, pretrain_img_size=224,
                 max_number_token=12000):
        super().__init__()
        self.pretrain_use_cls_token = True
        self.window_block_indexes = tuple(window_block_indexes)
        self.max_number_token = max_number_token
        self.embed_dim = embed_dim
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (pretrain_img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                use_rel_pos=(i in window_block_indexes and use_rel_pos),
                window_size=window_size if i in window_block_indexes else 0,
                use_residual_block=i in residual_block_indexes,
                input_size=(img_size // patch_size, img_size // patch_size),
                use_efficient_block=not (i == 0 or i in window_block_indexes)))
        self.routers = nn.ModuleList([DynamicRouter(embed_dim) for _ in range(depth - len(window_block_indexes))])

    def forward(self, x):
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        x = x + get_abs_pos(self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2]))
        B, H, W, C = x.shape
        count = 0
        for i, blk in enumerate(self.blocks):
            if i in self.window_block_indexes or i == 0:
                x = blk(x, policy=None)
                continue
            pred_score = self.routers[count](x.reshape(B, -1, C)).reshape(B, -1, 2)
            count += 1
            keep = torch.zeros_like(pred_score[..., :1])
            keep[pred_score[..., 0] > pred_score[..., 1]] = 1.0
            if keep.sum().item() > self.max_number_token:
                _, sort_index = torch.sort(pred_score[..., 0] - pred_score[..., 1], descending=True)
                sort_index = sort_index[:, : self.max_number_token]
                keep = torch.zeros_like(pred_score[..., :1])
                keep[:, sort_index.squeeze(0), :] = 1.0
            x = blk(x, policy=keep)
        return x.permute(0, 3, 1, 2)


class BasicConv3x3(nn.Module):
    def __init__(self, in_chans, out_chans, stride=2, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, out_chans, 3, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chans)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ConvStream(nn.Module):
    def __init__(self, in_chans=4, out_chans=(48, 96, 192)):
        super().__init__()
        chans = [in_chans, *out_chans]
        self.conv_chans = chans
        self.convs = nn.ModuleList([BasicConv3x3(chans[i], chans[i + 1]) for i in range(len(chans) - 1)])

    def forward(self, x):
        out = {"D0": x}
        for i, conv in enumerate(self.convs):
            x = conv(x)
            out[f"D{i + 1}"] = x
        return out


class FusionBlock(nn.Module):
    def __init__(self, in_chans, out_chans):
        super().__init__()
        self.conv = BasicConv3x3(in_chans, out_chans, stride=1, padding=1)

    def forward(self, x, D):
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(torch.cat([D, up], dim=1))


class MattingHead(nn.Module):
    def __init__(self, in_chans=32, mid_chans=16):
        super().__init__()
        self.matting_convs = nn.Sequential(nn.Conv2d(in_chans, mid_chans, 3, 1, 1), nn.BatchNorm2d(mid_chans),
                                           nn.ReLU(True), nn.Conv2d(mid_chans, 1, 1, 1, 0))

    def forward(self, x):
        return self.matting_convs(x)


class DetailCapture(nn.Module):
    def __init__(self, in_chans=384, img_chans=4, convstream_out=(48, 96, 192), fusion_out=(256, 128, 64, 32)):
        super().__init__()
        self.convstream = ConvStream(in_chans=img_chans, out_chans=convstream_out)
        conv_chans = self.convstream.conv_chans
        fus = [in_chans, *fusion_out]
        self.fusion_blks = nn.ModuleList([FusionBlock(fus[i] + conv_chans[-(i + 1)], fus[i + 1])
                                          for i in range(len(fus) - 1)])
        self.matting_head = MattingHead(in_chans=fusion_out[-1])

    def forward(self, features, images):
        detail = self.convstream(images)
        n = len(self.fusion_blks)
        for i, blk in enumerate(self.fusion_blks):
            features = blk(features, detail[f"D{n - i - 1}"])
        return torch.sigmoid(self.matting_head(features))


class LightweightMatter(nn.Module):
    """Normalize RGB, concatenate the trimap, pad to /32 and decode an alpha matte at the input size."""

    def __init__(self):
        super().__init__()
        self.backbone = ViT()
        self.decoder = DetailCapture()
        self.size_divisibility = 32
        self.channels_last = False  # NHWC decoder convs (set with decoder.to(memory_format=torch.channels_last))
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor, trimap: torch.Tensor, normalized: Optional[torch.Tensor] = None):
        """image, trimap in [0, 1], [B, 3|1, H, W]; ``normalized`` may pass (image - mean) / std precomputed."""
        height, width = image.shape[-2:]
        norm = (image - self.pixel_mean) / self.pixel_std if normalized is None else normalized
        inputs = torch.cat((norm, trimap), dim=1)
        m = self.size_divisibility
        inputs = F.pad(inputs, (0, (-width) % m, 0, (-height) % m))
        if self.channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        features = self.backbone(inputs)
        return self.decoder(features, inputs)[..., :height, :width]


def build_matter() -> LightweightMatter:
    return LightweightMatter()


def fold_batchnorm(model: nn.Module) -> int:
    """Fold eval-mode BatchNorm2d into the preceding Conv2d (ConvStream / fusion convs and the matting head).

    W' = W * g / sqrt(v + eps), b' = (b - m) * g / sqrt(v + eps) + beta, computed in float32; the BN becomes Identity.
    Removes the full-resolution BN passes. Returns the number of folded pairs."""
    n = 0

    def fold(conv: nn.Conv2d, bn: nn.BatchNorm2d):
        scale = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
        w = conv.weight.float() * scale.view(-1, 1, 1, 1)
        b = conv.bias.float() if conv.bias is not None else torch.zeros_like(scale)
        b = (b - bn.running_mean.float()) * scale + bn.bias.float()
        conv.weight = nn.Parameter(w.to(conv.weight.dtype), requires_grad=False)
        conv.bias = nn.Parameter(b, requires_grad=False)

    for m in list(model.modules()):
        if isinstance(m, BasicConv3x3) and isinstance(m.bn, nn.BatchNorm2d):
            fold(m.conv, m.bn)
            m.bn = nn.Identity()
            n += 1
        elif isinstance(m, nn.Sequential):
            mods = list(m)
            for i in range(len(mods) - 1):
                if isinstance(mods[i], nn.Conv2d) and isinstance(mods[i + 1], nn.BatchNorm2d):
                    fold(mods[i], mods[i + 1])
                    m[i + 1] = nn.Identity()
                    n += 1
    return n
