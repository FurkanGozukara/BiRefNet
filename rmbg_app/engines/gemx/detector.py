# Vendored from NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/common/pose2d/native77.py (crop, flip test, UDP decode, heatmap head).
"""Native SOMA77 2D keypoints: DINOv3 ViT-H/16+ (BF16 rotary) + two deconvolutions, flip test.

The model reads the central 192 columns of an affine 256-square crop; the confidence is the raw heatmap
maximum. The heatmap head's BatchNorms are folded into the transposed convolutions in the hosted file.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

from .vit import DinoV3

SOMA77_FLIP = list(range(77))
for _left, _right in [(9, 10), *[(i, i + 28) for i in range(11, 39)], *[(i, i + 5) for i in range(67, 72)]]:
    SOMA77_FLIP[_left], SOMA77_FLIP[_right] = _right, _left
SOMA77_FLIP = tuple(SOMA77_FLIP)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MEAN_STD = {}


def _mean_std(device):
    """Cached device copies (no host copy inside a CUDA graph capture)."""
    hit = _MEAN_STD.get(device)
    if hit is None:
        hit = _MEAN_STD[device] = (torch.as_tensor(MEAN, device=device), torch.as_tensor(STD, device=device))
    return hit


def crop_native77(frame: np.ndarray, box, normalize: bool = True) -> np.ndarray:
    """uint8 RGB frame + (cx, cy, size) -> normalised float32 (3, 256, 192) crop
    (normalize=False: the uint8 (256, 256, 3) warp, finished on the GPU by normalize_native77)."""
    cx, cy, size = (float(v) for v in box)
    half = size / 2
    src = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx, cy]], dtype=np.float32)
    dst = np.array([[0, 0], [255, 0], [127.5, 127.5]], dtype=np.float32)
    crop = cv2.warpAffine(frame, cv2.getAffineTransform(src, dst), (256, 256), flags=cv2.INTER_LINEAR)
    if not normalize:
        return crop
    return ((crop.astype(np.float32) / 255.0 - MEAN) / STD)[:, 32:224].transpose(2, 0, 1)


def normalize_native77(crops: torch.Tensor) -> torch.Tensor:
    """(B, 256, 256, 3) uint8 warps -> (B, 3, 256, 192) float32, the same float32 ops as crop_native77."""
    mean, std = _mean_std(crops.device)
    return ((crops.float() / 255.0 - mean) / std)[:, :, 32:224].permute(0, 3, 1, 2)


def decode_heatmaps(maps: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(B,77,64,48) float heatmaps + (B,3) boxes -> (B,77,3) full-image x, y, raw confidence."""
    B, J, H, W = maps.shape
    flat = maps.reshape(B, J, -1)
    idx = flat.argmax(-1)
    x, y = (idx % W).astype(np.float32), (idx // W).astype(np.float32)
    ix, iy = idx % W, idx // W
    b, j = np.meshgrid(np.arange(B), np.arange(J), indexing="ij")
    okx = (ix > 1) & (ix < W - 1)
    oky = (iy > 1) & (iy < H - 1)
    dx = maps[b, j, iy, np.clip(ix + 1, 0, W - 1)] - maps[b, j, iy, np.clip(ix - 1, 0, W - 1)]
    dy = maps[b, j, np.clip(iy + 1, 0, H - 1), ix] - maps[b, j, np.clip(iy - 1, 0, H - 1), ix]
    x = x + np.where(okx, np.sign(dx) * 0.25, 0).astype(np.float32)
    y = y + np.where(oky, np.sign(dy) * 0.25, 0).astype(np.float32)
    boxes = np.asarray(boxes, np.float32)
    center = boxes[:, :2]
    sx = boxes[:, 2:3] * np.float32(24) / np.float32(32) / np.float32(200)
    sy = boxes[:, 2:3] / np.float32(200)
    px = x / np.float32(W - 1) * (sx * np.float32(200)) + center[:, [0]] - sx * np.float32(100)
    py = y / np.float32(H - 1) * (sy * np.float32(200)) + center[:, [1]] - sy * np.float32(100)
    return np.concatenate((np.stack((px, py), -1), flat.max(-1, keepdims=True)), -1).astype(np.float32)


class HeatmapHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(1280, 256, 4, stride=2, padding=1, bias=True)
        self.deconv2 = nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=True)
        self.final_layer = nn.Conv2d(256, 77, 1)

    def forward(self, f):
        return self.final_layer(torch.relu(self.deconv2(torch.relu(self.deconv1(f)))))


class Native77(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DinoV3(rope="bf16", eps=1e-6)
        self.keypoint_head = HeatmapHead()
        self._flip_idx = {}

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops (B,3,256,192) -> flip-averaged heatmaps (B,77,64,48) float32."""
        both = torch.cat((crops, crops.flip(-1)))
        maps = self.keypoint_head(self.backbone(both)).float()
        orig, flipped = maps.chunk(2)
        idx = self._flip_idx.get(maps.device)
        if idx is None:  # device index tensor (no host copy inside a CUDA graph capture)
            idx = self._flip_idx[maps.device] = torch.tensor(SOMA77_FLIP, device=maps.device)
        return (orig + flipped.index_select(1, idx).flip(-1)) * 0.5


def convert_checkpoint(state: dict) -> dict:
    """vitpose.pth state_dict -> hosted keys (BatchNorm folded into the transposed convolutions)."""
    from .vit import convert_native

    out = {"backbone." + k: v for k, v in convert_native(state, "backbone.").items()}
    for conv, bn, name in ((0, 1, "deconv1"), (3, 4, "deconv2")):
        w = state[f"keypoint_head.deconv_layers.{conv}.weight"].float()
        g = state[f"keypoint_head.deconv_layers.{bn}.weight"].float()
        b = state[f"keypoint_head.deconv_layers.{bn}.bias"].float()
        m = state[f"keypoint_head.deconv_layers.{bn}.running_mean"].float()
        v = state[f"keypoint_head.deconv_layers.{bn}.running_var"].float()
        s = g / torch.sqrt(v + 1e-5)
        out[f"keypoint_head.{name}.weight"] = w * s[None, :, None, None]
        out[f"keypoint_head.{name}.bias"] = b - m * s
    out["keypoint_head.final_layer.weight"] = state["keypoint_head.final_layer.weight"]
    out["keypoint_head.final_layer.bias"] = state["keypoint_head.final_layer.bias"]
    known = {k for k in state if k.startswith(("backbone.", "keypoint_head."))}
    if known != set(state):
        raise ValueError(f"unknown detector tensors {sorted(set(state) - known)[:5]}")
    return out
