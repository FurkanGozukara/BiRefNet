"""Video tab helpers: frame picker, click prompts and subject previews (no GPU work in the UI process)."""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import TEMP_DIR

PICK_DIR = Path(TEMP_DIR) / "subject"
PICK_DIR.mkdir(parents=True, exist_ok=True)
DISPLAY_SIDE = 1280
# distinct, readable on photos (Tableau-like)
COLORS = [(46, 204, 113), (52, 152, 219), (231, 76, 60), (241, 196, 15), (155, 89, 182), (26, 188, 156),
          (230, 126, 34), (236, 64, 122)]


@lru_cache(maxsize=16)
def video_info(path: str, mtime: float) -> dict:
    from ..processing.video import probe

    return probe(path)


def frame_index(info: dict, seconds: float) -> int:
    fps = float(info.get("fps") or 25.0)
    n = int(info.get("frames") or 0)
    i = int(round(max(0.0, float(seconds or 0.0)) * fps))
    return max(0, min(i, n - 1)) if n else i


@lru_cache(maxsize=24)
def _frame(path: str, mtime: float, index: int) -> np.ndarray:
    from ..processing.video import iter_frames

    for f in iter_frames(path, start=index, end=index + 1):
        return f
    raise ValueError(f"frame {index} could not be read from {Path(path).name}")


def read_frame(path: str, index: int) -> np.ndarray:
    import os

    return _frame(path, os.path.getmtime(path), int(index))


def display_frame(path: str, index: int) -> Tuple[np.ndarray, float]:
    """The frame scaled for the picker and the factor from display to source pixels."""
    f = read_frame(path, index)
    h, w = f.shape[:2]
    s = min(1.0, DISPLAY_SIDE / max(h, w))
    if s < 1.0:
        f = np.asarray(Image.fromarray(f).resize((round(w * s), round(h * s)), Image.BILINEAR))
    return f, 1.0 / s


def _font(size: int):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_points(frame: np.ndarray, points: Sequence[Sequence[float]], labels: Sequence[int],
                to_display: float = 1.0) -> Image.Image:
    """Positive clicks as green dots, negative as red crosses; points are in source pixels."""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img)
    r = max(6, round(max(img.size) / 110))
    for (x, y), lab in zip(points, labels):
        x, y = x * to_display, y * to_display
        if int(lab) == 1:
            d.ellipse([x - r, y - r, x + r, y + r], fill=(46, 204, 113), outline=(255, 255, 255), width=max(2, r // 3))
        else:
            d.ellipse([x - r, y - r, x + r, y + r], fill=(231, 76, 60), outline=(255, 255, 255), width=max(2, r // 3))
            k = r * 0.55
            d.line([x - k, y - k, x + k, y + k], fill=(255, 255, 255), width=max(2, r // 3))
            d.line([x - k, y + k, x + k, y - k], fill=(255, 255, 255), width=max(2, r // 3))
    return img


def overlay_masks(frame: np.ndarray, masks: List[np.ndarray], ids: Optional[List[int]] = None,
                  keep: Optional[Sequence[int]] = None) -> Image.Image:
    """Tint each mask in its own colour with its number at the top of the mask; dimmed when not kept."""
    base = frame.astype(np.float32)
    h, w = base.shape[:2]
    ids = ids or list(range(1, len(masks) + 1))
    out = base * 0.55
    sized = []
    for i, (m, oid) in enumerate(zip(masks, ids)):
        m = np.asarray(m, np.float32)
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                           np.float32) / 255.0
        sized.append(m)
        col = np.asarray(COLORS[i % len(COLORS)], np.float32)
        on = keep is None or oid in keep
        a = (m * (0.55 if on else 0.2))[..., None]
        out = out * (1 - m[..., None]) + (base * (1 - a) + col * a) * m[..., None]
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    f = _font(max(18, round(max(w, h) / 40)))
    for i, (m, oid) in enumerate(zip(sized, ids)):
        ys, xs = np.nonzero(m > 0.5)
        if xs.size == 0:
            continue
        x, y = int(np.median(xs)), int(ys.min())
        label = str(oid)
        bb = d.textbbox((x, y), label, font=f)
        pad = 6
        d.rounded_rectangle([bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad], radius=8,
                            fill=COLORS[i % len(COLORS)])
        d.text((x, y), label, fill=(255, 255, 255), font=f)
    return img


def save_pick(img: Image.Image, tag: str) -> str:
    p = PICK_DIR / f"{tag}_{int(time.time() * 1000)}.webp"
    img.save(p, "WEBP", quality=88, method=0)
    return str(p)
