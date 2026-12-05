# Despill and matte clean-up adapted from github.com/nikopueringer/CorridorKey CorridorKeyModule/core/color_utils.py @ 97e55a4.
"""Colour helpers for CorridorKey (torch, BCHW float tensors in [0, 1])."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SCREEN_CHANNEL = {"green": 1, "blue": 2}


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(min=0.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(min=0.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1.0 / 2.4) - 0.055)


def despill(fg: torch.Tensor, strength: float = 1.0, screen_channel: int = 1) -> torch.Tensor:
    """Upstream 'average' despill on [B,3,H,W] sRGB: the screen channel is limited to the mean of the other two and
    the removed energy is split between them (luminance-preserving)."""
    if strength <= 0.0:
        return fg
    a_i, b_i = (i for i in (0, 1, 2) if i != screen_channel)
    screen, a, b = fg[:, screen_channel], fg[:, a_i], fg[:, b_i]
    spill = (screen - (a + b) * 0.5).clamp(min=0.0)
    out = [None, None, None]
    out[screen_channel] = screen - spill
    out[a_i] = a + spill * 0.5
    out[b_i] = b + spill * 0.5
    d = torch.stack(out, dim=1)
    return d if strength >= 1.0 else fg * (1.0 - strength) + d * strength


def _gaussian_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable gaussian with kernel 2r+1 and OpenCV's default sigma for that size."""
    if radius <= 0:
        return x
    k = 2 * radius + 1
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    t = torch.arange(k, device=x.device, dtype=torch.float32) - radius
    g = torch.exp(-(t * t) / (2 * sigma * sigma))
    g = (g / g.sum()).to(x.dtype)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), g.view(1, 1, k, 1))


def _dilate(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Approximately circular dilation: square max-pool steps of radius <= 2 (like upstream's repeated 5x5)."""
    r = int(radius)
    while r > 0:
        s = min(2, r)
        x = F.max_pool2d(x, 2 * s + 1, stride=1, padding=s)
        r -= s
    return x


def despeckle_mask(alpha: torch.Tensor, area_px: float, dilation_px: float, blur_px: float) -> torch.Tensor:
    """Safe-zone mask [B,1,h,w] (float, 0..1) that removes islands smaller than ``area_px`` (in this tensor's pixels).

    Upstream rule (clean_matte_*): threshold 0.5, connected components (8-connected), keep components >= area,
    dilate, blur, multiply. Components are found exactly with OpenCV on the CPU at this tensor's resolution."""
    import cv2

    bins = (alpha > 0.5).to(torch.uint8).cpu().numpy()
    return despeckle_from_bins(bins, area_px, dilation_px, blur_px, alpha.device)


def despeckle_from_bins(bins: np.ndarray, area_px: float, dilation_px: float, blur_px: float,
                        device) -> torch.Tensor:
    """despeckle_mask() from an already thresholded uint8 [B,1,h,w] host array (lets video overlap the CPU part)."""
    import cv2

    keep = np.empty(bins.shape, dtype=np.float32)
    for i in range(bins.shape[0]):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(bins[i, 0]), connectivity=8)
        good = np.zeros(n, dtype=np.float32)
        good[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(1.0, area_px)
        keep[i, 0] = good[labels]
    keep = _dilate(torch.from_numpy(keep).to(device), int(round(dilation_px)))
    return _gaussian_blur(keep, int(round(blur_px))).clamp_(0, 1)


def checkerboard(h: int, w: int, size: int = 32, c1: float = 0.15, c2: float = 0.55) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    cb = np.where(((yy // size) + (xx // size)) % 2 == 0, c1, c2).astype(np.float32)
    return np.repeat(cb[..., None], 3, axis=2)


def composite(fg_u8: np.ndarray, alpha: np.ndarray, bg: np.ndarray, linear: bool = True) -> np.ndarray:
    """Straight sRGB foreground over a float sRGB background, blended in linear light (upstream's preview rule)."""
    fg = fg_u8.astype(np.float32) / 255.0
    a = alpha[..., None].astype(np.float32)
    if linear:
        lf = np.where(fg <= 0.04045, fg / 12.92, ((fg + 0.055) / 1.055) ** 2.4)
        lb = np.where(bg <= 0.04045, bg / 12.92, ((bg + 0.055) / 1.055) ** 2.4)
        out = lf * a + lb * (1 - a)
        out = np.where(out <= 0.0031308, out * 12.92, 1.055 * np.power(np.clip(out, 0, None), 1 / 2.4) - 0.055)
    else:
        out = fg * a + bg * (1 - a)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
