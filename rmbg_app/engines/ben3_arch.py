# Vendored from huggingface.co/PramaLLC/BEN3 ben3.py @ 65375e59851e9ce58ca5033bfa44f4ff75aa00d5 (2026-12-10): DPTSegmentation / DPTSegmentationHead / MultiMaskHead, inference only; DINOv3 encoder from rmbg_app.engines.dinov3_vit instead of transformers.
"""BEN3: DINOv3 ViT-B/16 encoder + DPT multi-scale head with three candidate masks and a score head that picks one.

Module names follow the upstream ``seg_head.*`` keys. Differences, all exact for inference:
  - the encoder is the shared timm-free DINOv3 (``dinov3_vit``), so ``encoder.*`` keys are converted on load;
  - BatchNorm of the residual conv units is folded into the convolutions (``fold_batchnorm``), the model is then
    built with ``use_bn=False``;
  - the readout (class-token) branch, unused by the released checkpoint, is not built.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import dinov3_vit as vit

# transformers hidden_states[2, 5, 8, 11] (hidden_states[0] = embeddings) = outputs of blocks 1, 4, 7, 10 (0-based)
TAKE = (1, 4, 7, 10)


class BEN3(nn.Module):
    def __init__(self, num_outputs: int = 3, features: int = 256, out_channels=(256, 512, 1024, 1024),
                 use_bn: bool = False):
        super().__init__()
        self.patch_size = 16
        cfg = vit.CONFIGS["dinov3_b_qvbias"]
        # block 11 output is never read: build the first 11 blocks only
        self.encoder = vit.DinoV3ViT(cfg, depth=max(TAKE) + 1)
        self.seg_head = DPTSegmentationHead(num_outputs, cfg.dim, features, use_bn, list(out_channels), self.patch_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 3, H, W) ImageNet-normalised, H and W multiples of 16. Returns (mask logits (B, 3, H, W), scores (B, 3))."""
        h, w = x.shape[-2:]
        feats = self.encoder(x, TAKE)
        return self.seg_head(feats, h // self.patch_size, w // self.patch_size)

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of the mask the score head picks, (B, 1, H, W) (upstream select_hypothesis with hypothesis=None)."""
        masks, scores = self(x)
        idx = scores.argmax(dim=1).view(-1, 1, 1, 1).expand(-1, 1, *masks.shape[-2:])
        return masks.gather(1, idx)


class DPTSegmentationHead(nn.Module):
    def __init__(self, num_outputs, in_channels, features=256, use_bn=False, out_channels=(256, 512, 1024, 1024),
                 patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.projects = nn.ModuleList([nn.Conv2d(in_channels, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1)])
        self.scratch = _make_scratch(out_channels, features)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(features, 64), nn.ReLU(True),
                                             nn.Linear(64, num_outputs))

    def forward(self, feats: List[torch.Tensor], patch_h: int, patch_w: int):
        p = [self.resize_layers[i](self.projects[i](f)) for i, f in enumerate(feats)]
        layer_1_rn = self.scratch.layer1_rn(p[0])
        layer_2_rn = self.scratch.layer2_rn(p[1])
        layer_3_rn = self.scratch.layer3_rn(p[2])
        layer_4_rn = self.scratch.layer4_rn(p[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return pred_masks, aux_out


def _make_scratch(in_shape, out_shape):
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features, bn):
        super().__init__()
        self.bn = bn
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        if bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)

    def forward(self, x):
        out = self.conv1(F.relu(x))
        if self.bn:
            out = self.bn1(out)
        out = self.conv2(F.relu(out))
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features, bn=False):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.resConfUnit1 = ResidualConvUnit(features, bn)
        self.resConfUnit2 = ResidualConvUnit(features, bn)

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        modifier = {"size": size} if size is not None else {"scale_factor": 2}
        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=False)
        return self.out_conv(output)


def _make_fusion_block(features, use_bn):
    return FeatureFusionBlock(features, bn=use_bn)


class MultiMaskHead(nn.Module):
    def __init__(self, in_features: int, n_masks: int, inter_features: int = 32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(
            nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.mask_heads = nn.ModuleList([
            nn.Sequential(nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
                          nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0))
            for _ in range(n_masks)])

    def forward(self, x, target_size):
        feat = self.upsample_2x(self.output_conv1(x))
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=False)
        return torch.cat([head(feat) for head in self.mask_heads], dim=1)


# ----------------------------------------------------------------------------- checkpoint conversion

def fold_batchnorm(sd: Dict[str, torch.Tensor], eps: float = 1e-5) -> Dict[str, torch.Tensor]:
    """conv -> BatchNorm (eval) pairs of the residual conv units folded into the conv weight and bias (exact)."""
    out = dict(sd)
    for k in [k for k in sd if k.endswith(".bn1.running_mean") or k.endswith(".bn2.running_mean")]:
        pre, bn = k[: -len(".bn1.running_mean")], k.split(".")[-2]
        conv = f"{pre}.conv{bn[-1]}"
        mean, var = out.pop(f"{pre}.{bn}.running_mean").double(), out.pop(f"{pre}.{bn}.running_var").double()
        g, b = out.pop(f"{pre}.{bn}.weight").double(), out.pop(f"{pre}.{bn}.bias").double()
        out.pop(f"{pre}.{bn}.num_batches_tracked", None)
        s = g / torch.sqrt(var + eps)
        w, cb = out[f"{conv}.weight"].double(), out[f"{conv}.bias"].double()
        out[f"{conv}.weight"] = (w * s.view(-1, 1, 1, 1)).float()
        out[f"{conv}.bias"] = ((cb - mean) * s + b).float()
    return out


def convert_upstream(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """PramaLLC ben3.safetensors / ben3.pth (transformers encoder keys, BatchNorm) -> this module's keys."""
    sd = vit.convert_hf(sd, "encoder.", "encoder.")
    depth = max(TAKE) + 1
    sd = {k: v for k, v in sd.items() if not (k.startswith("encoder.blocks.") and int(k.split(".")[2]) >= depth)}
    return fold_batchnorm(sd)


def is_upstream(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("encoder.embeddings.") or ".layer." in k for k in sd)
