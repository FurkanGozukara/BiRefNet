"""Alpha-hint preparation and screen detection for CorridorKey (our code, not upstream).

Upstream: "The model was trained on coarse, blurry, eroded masks, and is exceptional at filling in details from
the hint. However, it is generally less effective at subtracting unwanted mask details if your Alpha Hint is
expanded too far." (CorridorKey README). Hints are float32 [0, 1], white = subject.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]


# ----------------------------------------------------------------------------- screen detection

def _small(rgb: np.ndarray, side: int = 256) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return rgb


def screen_scores(rgb: np.ndarray, hint: Optional[np.ndarray] = None) -> dict:
    """Fractions of (background) pixels that look like a green or a blue screen.

    A pixel counts as screen-coloured when its screen channel exceeds both other channels by a margin, it is not
    too dark, and its saturation is meaningful. Without a hint the frame border (outer 15 %) is weighted 3x,
    because a backdrop surrounds the subject."""
    im = _small(np.asarray(rgb)[..., :3]).astype(np.float32) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1)
    mn = im.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    lit = mx > 0.12
    green = (g - np.maximum(r, b) > 0.04) & (sat > 0.25) & lit
    blue = (b - np.maximum(r, g) > 0.04) & (sat > 0.25) & lit
    h, w = g.shape
    if hint is not None:
        m = _small((np.asarray(hint, dtype=np.float32) * 255).astype(np.uint8)).astype(np.float32) / 255.0
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) if m.shape != (h, w) else m
        wt = (m < 0.3).astype(np.float32)
    else:
        wt = np.ones((h, w), np.float32)
        by, bx = max(1, int(h * 0.15)), max(1, int(w * 0.15))
        wt[:by] = wt[-by:] = 3.0
        wt[:, :bx] = wt[:, -bx:] = 3.0
    tot = float(wt.sum()) or 1.0
    return {"green": float((green * wt).sum() / tot), "blue": float((blue * wt).sum() / tot)}


def auto_screen(rgb: np.ndarray, hint: Optional[np.ndarray] = None, min_fraction: float = 0.35) -> Optional[str]:
    """'green' / 'blue' when a chroma backdrop dominates the frame (or the hint's background), else None."""
    s = screen_scores(rgb, hint)
    best = max(s, key=s.get)
    other = "blue" if best == "green" else "green"
    if s[best] >= min_fraction and s[best] > 2.0 * s[other]:
        return best
    return _uniform_backdrop(rgb, hint)


def _uniform_backdrop(rgb: np.ndarray, hint: Optional[np.ndarray] = None, margin: float = 0.025,
                      tol: float = 0.08, min_uniform: float = 0.5) -> Optional[str]:
    """Fallback for flat / log-graded or pale screens (e.g. backdrop RGB 102,112,67): the background (hint < 0.05, or
    the frame border without a hint) is one uniform colour whose green or blue channel leads by ``margin``."""
    im = _small(np.asarray(rgb)[..., :3]).astype(np.float32) / 255.0
    h, w = im.shape[:2]
    if hint is not None:
        m = cv2.resize(np.asarray(hint, dtype=np.float32), (w, h), interpolation=cv2.INTER_AREA)
        sel = m < 0.05
    else:
        sel = np.zeros((h, w), bool)
        by, bx = max(1, int(h * 0.1)), max(1, int(w * 0.1))
        sel[:by] = sel[-by:] = True
        sel[:, :bx] = sel[:, -bx:] = True
    px = im[sel]
    if len(px) < 50:
        return None
    med = np.median(px, axis=0)
    if float(np.mean(np.abs(px - med).max(-1) < tol)) < min_uniform or med.max() < 0.12:
        return None
    r, g, b = med
    if g - max(r, b) >= margin:
        return "green"
    if b - max(r, g) >= margin:
        return "blue"
    return None


# ----------------------------------------------------------------------------- hint shaping

def _to_t(x: ArrayLike, device) -> torch.Tensor:
    t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))
    t = t.to(device=device)
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return t.float()


def _disk_morph(t: torch.Tensor, radius: int, dilate: bool) -> torch.Tensor:
    """Dilate/erode [1,1,H,W] by ~a disk: alternating square and cross max-pool steps of radius 1."""
    x = t if dilate else 1.0 - t
    for i in range(int(radius)):
        if i % 2 == 0:
            x = F.max_pool2d(x, 3, stride=1, padding=1)
        else:  # cross: max of horizontal and vertical 3-tap
            x = torch.maximum(F.max_pool2d(x, (1, 3), stride=1, padding=(0, 1)),
                              F.max_pool2d(x, (3, 1), stride=1, padding=(1, 0)))
    return x if dilate else 1.0 - x


def shape_hint(hint: ArrayLike, erode_px: int = 0, dilate_px: int = 0, blur_px: float = 0.0,
               threshold: Optional[float] = None, device: Union[str, torch.device] = "cpu",
               as_numpy: bool = True) -> ArrayLike:
    """threshold (optional binarise) -> erode / dilate (disk, px at the hint's size) -> gaussian blur (sigma px)."""
    t = _to_t(hint, device)
    if t.ndim == 3:
        t = t[..., 0] if t.shape[-1] in (1, 3, 4) else t[0]
    t = t[None, None]
    if threshold is not None:
        t = (t > threshold).float()
    if erode_px > 0:
        t = _disk_morph(t, erode_px, dilate=False)
    if dilate_px > 0:
        t = _disk_morph(t, dilate_px, dilate=True)
    if blur_px > 0:
        r = max(1, int(round(blur_px * 3)))
        k = torch.arange(-r, r + 1, device=t.device, dtype=torch.float32)
        g = torch.exp(-(k * k) / (2 * blur_px * blur_px))
        g = g / g.sum()
        t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    t = t[0, 0].clamp_(0, 1)
    return t.cpu().numpy() if as_numpy else t


HINT_PRESETS = ("soft", "coarse", "binary")


def default_hint_params(h: int, w: int, preset: str = "soft") -> dict:
    """Preprocessing of an AI matte (BiRefNet / RMBG / VRMBG / SAM) for CorridorKey, scaled with the frame.

    soft   (default): the soft matte as is (best alpha MAE on the synthetic set, lowest screen leak on real frames).
    coarse : binarise at 0.5, erode ~0.4 % of the short side, blur sigma ~0.4 % (closest to the upstream training
             hints; fewer holes behind glass / semi-transparent layers, slightly higher MAE elsewhere).
    binary : binarise at 0.5 only (for hard SAM masks use coarse instead)."""
    if preset not in HINT_PRESETS:
        raise ValueError(f"hint preset must be one of {HINT_PRESETS}, got {preset!r}")
    if preset == "soft":
        return {"threshold": None, "erode_px": 0, "dilate_px": 0, "blur_px": 0.0}
    if preset == "binary":
        return {"threshold": 0.5, "erode_px": 0, "dilate_px": 0, "blur_px": 0.0}
    s = min(h, w)
    return {"threshold": 0.5, "erode_px": max(1, round(s * 0.004)), "dilate_px": 0,
            "blur_px": max(1.0, s * 0.004)}


def prepare_hint(matte: ArrayLike, device: Union[str, torch.device] = "cpu", preset: str = "soft",
                 **override) -> ArrayLike:
    """AI matte -> CorridorKey hint (preset, then any override of default_hint_params keys)."""
    h, w = matte.shape[:2]
    p = default_hint_params(h, w, preset)
    p.update(override)
    return shape_hint(matte, device=device, **p)


# ----------------------------------------------------------------------------- classic chroma-key hint

def screen_color(rgb: np.ndarray, screen: str) -> np.ndarray:
    """Median colour (float RGB 0..1) of the pixels that look like the screen."""
    im = _small(np.asarray(rgb)[..., :3], 512).astype(np.float32) / 255.0
    c = 1 if screen == "green" else 2
    o = [i for i in (0, 1, 2) if i != c]
    m = (im[..., c] - np.maximum(im[..., o[0]], im[..., o[1]])) > 0.04
    if m.sum() < 16:
        m = np.ones(im.shape[:2], bool)
    return np.median(im[m], axis=0)


def chroma_hint(rgb: np.ndarray, screen: str = "green", tol: Tuple[float, float] = (0.10, 0.22),
                clean_px: int = 0, max_side: int = 1024) -> np.ndarray:
    """Classic chroma-distance key as a coarse hint (float32 HxW, 1 = subject).

    Distance from the median screen colour in the CbCr plane (plus a small luma term), smoothstep between
    ``tol``; morphological open/close (``clean_px``) and hole filling, computed at <= ``max_side`` px."""
    src = np.asarray(rgb)[..., :3]
    H, W = src.shape[:2]
    im = _small(src, max_side).astype(np.float32) / 255.0
    key = screen_color(src, screen)

    def ycc(x):
        y = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        return y, (x[..., 2] - y) / 1.8556, (x[..., 0] - y) / 1.5748

    y, cb, cr = ycc(im)
    ky, kcb, kcr = ycc(key[None, None, :])
    d = np.sqrt((cb - kcb) ** 2 + (cr - kcr) ** 2 + 0.1 * (y - ky) ** 2)
    lo, hi = tol
    a = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    a = a * a * (3 - 2 * a)
    # neutral (grey, black, white) pixels clearly darker or brighter than the screen are subject: on a dark,
    # weakly saturated screen (teal, log-graded) a black T-shirt sat inside the tolerance band and came out half
    # transparent. Screen shadows keep the screen's hue, so they are not neutral and stay screen.
    kc = float(np.hypot(kcb, kcr).max())
    if kc > 1e-3:
        neutral = np.clip(1.0 - np.hypot(cb, cr) / (0.45 * kc), 0, 1)
        apart = np.clip((np.abs(y - ky) - 0.10) / 0.10, 0, 1)
        a = np.maximum(a, neutral * apart)
    if clean_px is None or clean_px <= 0:
        clean_px = max(1, round(min(im.shape[:2]) * 0.004))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * clean_px + 1, 2 * clean_px + 1))
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, k)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, k)
    # fill holes enclosed by the subject (screen-coloured clothing details)
    bg = (a <= 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < 0.002 * bg.size  # only small enclosed holes, not arm-torso gaps
    small[border] = False
    a[small[labels]] = 1.0
    if a.shape != (H, W):
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(a, 0, 1).astype(np.float32)
