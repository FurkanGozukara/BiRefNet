# Vendored from github.com/nikopueringer/CorridorKey CorridorKeyModule/core/model_transformer.py @ 97e55a4 (inference only).
"""GreenFormer: Hiera-B+ encoder (4-channel input: ImageNet-normalised sRGB + alpha hint), two SegFormer-style
decoder heads (alpha logits, foreground logits at 1/4 scale) and a dilated CNN refiner that adds delta logits at
full resolution. Output: sigmoid alpha [B,1,H,W] and sigmoid straight sRGB foreground [B,3,H,W]."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fast_ops import group_norm as fast_group_norm
from .hiera import HieraFeatures


class MLP(nn.Module):
    def __init__(self, input_dim: int = 2048, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DecoderHead(nn.Module):
    def __init__(self, feature_channels: List[int], embedding_dim: int = 256, output_dim: int = 1) -> None:
        super().__init__()
        self.linear_c4 = MLP(feature_channels[3], embedding_dim)
        self.linear_c3 = MLP(feature_channels[2], embedding_dim)
        self.linear_c2 = MLP(feature_channels[1], embedding_dim)
        self.linear_c1 = MLP(feature_channels[0], embedding_dim)
        self.linear_fuse = nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embedding_dim)
        self.relu = nn.ReLU(inplace=True)
        self.classifier = nn.Conv2d(embedding_dim, output_dim, kernel_size=1)

    @staticmethod
    def _embed(lin: MLP, c: torch.Tensor) -> torch.Tensor:
        n, _, h, w = c.shape
        return lin(c.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(n, -1, h, w)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        c1, c2, c3, c4 = features
        size = c1.shape[2:]
        _c4 = F.interpolate(self._embed(self.linear_c4, c4), size=size, mode="bilinear", align_corners=False)
        _c3 = F.interpolate(self._embed(self.linear_c3, c3), size=size, mode="bilinear", align_corners=False)
        _c2 = F.interpolate(self._embed(self.linear_c2, c2), size=size, mode="bilinear", align_corners=False)
        _c1 = self._embed(self.linear_c1, c1)
        x = self.relu(self.bn(self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))))
        return self.classifier(x)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Linear:
    """1x1 conv (no bias) + eval BatchNorm -> one Linear with bias (exact algebra, folded in fp32)."""
    w = conv.weight.detach().float().flatten(1)
    s = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=True, device=w.device)
    lin.weight.data = (w * s[:, None]).to(conv.weight.dtype)
    lin.bias.data = (bn.bias.detach().float() - bn.running_mean.detach().float() * s).to(conv.weight.dtype)
    return lin


def _conv1x1_to_linear(conv: nn.Conv2d) -> nn.Linear:
    lin = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None, device=conv.weight.device)
    lin.weight.data = conv.weight.detach().flatten(1).clone()
    if conv.bias is not None:
        lin.bias.data = conv.bias.detach().clone()
    return lin.to(conv.weight.dtype)


class FastDecoders(nn.Module):
    """Our change (speed, same math): both SegFormer heads in channels-last. The alpha and fg token MLPs of each
    scale run as one Linear (256 + 256 outputs), interpolation runs on NHWC memory, linear_fuse + BatchNorm fold
    into one Linear with bias, the 1x1 classifiers become Linears. Every Linear here is INT8-eligible. Output:
    [B, 4, h/4, w/4] logits (alpha, fg RGB)."""

    def __init__(self, a: DecoderHead, f: DecoderHead):
        super().__init__()
        self.emb = a.linear_fuse.out_channels
        lins = []
        for i in (1, 2, 3, 4):
            la, lf = getattr(a, f"linear_c{i}").proj, getattr(f, f"linear_c{i}").proj
            m = nn.Linear(la.in_features, la.out_features + lf.out_features, device=la.weight.device)
            m.weight.data = torch.cat([la.weight.detach(), lf.weight.detach()])
            m.bias.data = torch.cat([la.bias.detach(), lf.bias.detach()])
            lins.append(m.to(la.weight.dtype))
        self.lin_c1, self.lin_c2, self.lin_c3, self.lin_c4 = lins
        self.fuse_a, self.fuse_f = _fold_conv_bn(a.linear_fuse, a.bn), _fold_conv_bn(f.linear_fuse, f.bn)
        self.cls_a, self.cls_f = _conv1x1_to_linear(a.classifier), _conv1x1_to_linear(f.classifier)

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:  # NHWC features [B, h, w, C]
        c1, c2, c3, c4 = feats
        size = c1.shape[1:3]
        es = []
        for lin, c in ((self.lin_c4, c4), (self.lin_c3, c3), (self.lin_c2, c2)):
            e = lin(c).permute(0, 3, 1, 2)  # channels-last NCHW view
            es.append(F.interpolate(e, size=size, mode="bilinear", align_corners=False).permute(0, 2, 3, 1))
        es.append(self.lin_c1(c1))
        d = self.emb
        xa = torch.cat([e[..., :d] for e in es], dim=-1)
        xf = torch.cat([e[..., d:] for e in es], dim=-1)
        ya = self.cls_a(F.relu(self.fuse_a(xa)))
        yf = self.cls_f(F.relu(self.fuse_f(xf)))
        return torch.cat([ya, yf], dim=-1).permute(0, 3, 1, 2)


class GroupNormAct(nn.GroupNorm):
    """nn.GroupNorm (same parameters) with the fast Triton path and an optional fused ReLU (our change: speed)."""

    def __init__(self, num_groups: int, num_channels: int, relu: bool = False) -> None:
        super().__init__(num_groups, num_channels)
        self.relu = relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fast_group_norm(x, self.num_groups, self.weight, self.bias, self.eps, self.relu)


class RefinerBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn1 = GroupNormAct(8, channels, relu=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn2 = GroupNormAct(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.gn1(self.conv1(x))
        # relu(gn2(conv2(out)) + x), with the residual add + ReLU fused into the GroupNorm kernel (our change: speed)
        return fast_group_norm(self.conv2(out), self.gn2.num_groups, self.gn2.weight, self.gn2.bias, self.gn2.eps,
                               relu=True, residual=x)


class CNNRefinerModule(nn.Module):
    def __init__(self, in_channels: int = 7, hidden_channels: int = 64, out_channels: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
                                  GroupNormAct(8, hidden_channels, relu=True), nn.Identity())
        self.res1 = RefinerBlock(hidden_channels, 1)
        self.res2 = RefinerBlock(hidden_channels, 2)
        self.res3 = RefinerBlock(hidden_channels, 4)
        self.res4 = RefinerBlock(hidden_channels, 8)
        self.final = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    channels_last = False  # our change (speed): NHWC convs + NHWC GroupNorm, no cuDNN layout transposes

    def forward(self, img: torch.Tensor, coarse_pred: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img, coarse_pred], dim=1)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        x = self.stem(x)
        x = self.res4(self.res3(self.res2(self.res1(x))))
        return (self.final(x) * 10.0).contiguous()


class GreenFormer(nn.Module):
    def __init__(self, img_size: Tuple[int, int] = (2048, 2048), in_channels: int = 4, use_refiner: bool = True):
        super().__init__()
        self.encoder = HieraFeatures(img_size=img_size, in_chans=in_channels)
        ch = self.encoder.channels()  # [112, 224, 448, 896]
        self.alpha_decoder = DecoderHead(ch, 256, output_dim=1)
        self.fg_decoder = DecoderHead(ch, 256, output_dim=3)
        self.use_refiner = use_refiner
        self.refiner = CNNRefinerModule(7, 64, 4) if use_refiner else None
        self.refiner_scale = 1.0
        self.fast = None  # FastDecoders after enable_fast()

    def enable_fast(self) -> None:
        """Our change (speed): channels-last decoders (FastDecoders) and a channels-last refiner (cuDNN NHWC convs +
        NHWC GroupNorm). Same weights and math; the original decoder modules are dropped."""
        if self.fast is None:
            self.fast = FastDecoders(self.alpha_decoder, self.fg_decoder)
            del self.alpha_decoder, self.fg_decoder
            self.alpha_decoder = self.fg_decoder = None
        if self.refiner is not None:
            self.refiner.to(memory_format=torch.channels_last)
            self.refiner.channels_last = True

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[2:]
        if self.fast is not None:
            return self._forward_fast(x)
        features = self.encoder(x)
        alpha_logits = F.interpolate(self.alpha_decoder(features), size=input_size, mode="bilinear",
                                     align_corners=False)
        fg_logits = F.interpolate(self.fg_decoder(features), size=input_size, mode="bilinear", align_corners=False)
        if self.refiner is not None and self.refiner_scale != 0.0:
            coarse = torch.cat([torch.sigmoid(alpha_logits), torch.sigmoid(fg_logits)], dim=1)
            delta = self.refiner(x[:, :3], coarse)
            if self.refiner_scale != 1.0:
                delta = delta * self.refiner_scale
            alpha_logits = alpha_logits + delta[:, 0:1]
            fg_logits = fg_logits + delta[:, 1:4]
        return {"alpha": torch.sigmoid(alpha_logits), "fg": torch.sigmoid(fg_logits)}

    def _forward_fast(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder.model.forward_intermediates(x, nhwc=True)
        logits = F.interpolate(self.fast(feats), size=x.shape[2:], mode="bilinear", align_corners=False)
        if self.refiner is not None and self.refiner_scale != 0.0:
            delta = self.refiner(x[:, :3], torch.sigmoid(logits))
            logits = logits + (delta if self.refiner_scale == 1.0 else delta * self.refiner_scale)
        out = torch.sigmoid(logits).contiguous()
        return {"alpha": out[:, 0:1], "fg": out[:, 1:4]}
