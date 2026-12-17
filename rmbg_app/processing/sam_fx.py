"""SAM 3.1 Studio: effects drawn from per-object masks, and the export formats.

Effects run in torch (GPU when available) on one frame: ``render(rgb, masks, ids, labels, opts)``.
Exports collect per-frame object data: ``Exporter.add(...)`` then ``close() -> {kind: path}``:
JSON (boxes, scores, areas, centroids per frame), COCO instance annotations (polygons), YOLO segmentation labels,
a CSV of object counts per frame, 16-bit object-ID maps and (images) per-object masks and cut-outs.
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None

EFFECTS = {
    "highlight": "Highlight (colours, numbers, labels)",
    "cutout": "Cut out the objects (transparent)",
    "remove": "Cut the objects away (transparent holes)",
    "mask": "Black & white mask",
    "blur": "Blur the objects (privacy)",
    "pixelate": "Pixelate the objects (privacy)",
    "blur_bg": "Blur the background (portrait look)",
    "splash": "Colour splash (objects in colour, the rest grey)",
    "spotlight": "Spotlight (dim everything else)",
    "fill": "Solid colour silhouettes",
    "replace_bg": "New background (colour or picture)",
}
ALPHA_EFFECTS = {"cutout", "remove"}
STRENGTH_EFFECTS = {"blur": "Blur radius (px)", "pixelate": "Pixel block size (px)", "blur_bg": "Blur radius (px)",
                    "spotlight": "Dimming (%)"}
COLOR_EFFECTS = {"fill", "replace_bg"}
EXPORTS = {
    "effect": "Effect picture / video",
    "object_masks": "Mask of each object (PNG; video: MP4 per object)",
    "cutouts": "Cut-out of each object (PNG, pictures only)",
    "id_map": "Object ID map (16-bit PNG, value = object number)",
    "json": "Boxes, scores, areas (JSON)",
    "coco": "COCO annotations (JSON, polygons)",
    "yolo": "YOLO segmentation labels (TXT)",
    "csv": "Object count per frame (CSV)",
}
HL_ITEMS = {"numbers": "Numbers", "labels": "Concept names", "scores": "Scores", "boxes": "Boxes",
            "outline": "Outlines"}
PALETTE = [(46, 204, 113), (52, 152, 219), (231, 76, 60), (241, 196, 15), (155, 89, 182), (26, 188, 156),
           (230, 126, 34), (236, 64, 122), (0, 188, 212), (139, 195, 74), (255, 87, 34), (121, 85, 72),
           (63, 81, 181), (205, 220, 57), (96, 125, 139), (255, 152, 0)]
MAX_OBJECT_VIDEOS = 16  # per-object mask MP4s (one encoder each)


def color_of(oid: int) -> Tuple[int, int, int]:
    return PALETTE[(int(oid) - 1) % len(PALETTE)]


def parse_concepts(text: str) -> List[str]:
    """'person, dog; red car' -> ['person', 'dog', 'red car'] (order kept, duplicates dropped)."""
    out = []
    for part in re.split(r"[,;\n]+", text or ""):
        p = " ".join(part.split())
        if p and p.lower() not in [o.lower() for o in out]:
            out.append(p)
    return out


def safe_name(text: str, fallback: str = "object") -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text or "").strip("_")[:40]
    return s or fallback


@dataclass
class FxOptions:
    effect: str = "highlight"
    strength: int = 30
    color: Tuple[int, int, int] = (0, 255, 0)
    bg_image: Optional[np.ndarray] = None  # uint8 HxWx3 at frame size (cover-resized by the caller)
    grow_px: int = 0
    feather_px: int = 0
    hl_opacity: float = 0.45
    hl_items: Sequence[str] = field(default_factory=lambda: ("numbers", "labels", "outline"))


def _font(size: int):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ------------------------------------------------------------------------------------------------ torch helpers
def _dev(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _gauss_kernel(sigma: float, dev) -> torch.Tensor:
    r = max(1, int(math.ceil(sigma * 3)))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """x: [C, H, W] float. Separable blur; large radii run on a downscaled copy (same look, bounded cost)."""
    if sigma <= 0.3:
        return x
    c, h, w = x.shape
    f = max(1, int(sigma // 6))
    y = x[None]
    if f > 1:
        y = F.interpolate(y, size=(max(1, h // f), max(1, w // f)), mode="area")
        sigma = sigma / f
    k = _gauss_kernel(sigma, x.device)
    r = (k.numel() - 1) // 2
    y = F.pad(y, (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    if f > 1:
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
    return y[0]


def background_blur(x: torch.Tensor, u: torch.Tensor, sigma: float) -> torch.Tensor:
    """The background blurred without the objects: a normalised blur of x * (1 - u). Blurring the whole frame
    spread the subject's colour into the background around it (a beige halo round a speaker's shoulders)."""
    w = (1.0 - u).clamp(0, 1)[None]
    num = gaussian_blur(x * w, sigma)
    den = gaussian_blur(w, sigma)
    full = gaussian_blur(x, sigma)
    # where (almost) no background is near, e.g. deep inside a big subject, keep the plain blur (hidden by u anyway)
    return torch.where(den > 0.02, num / den.clamp_min(0.02), full)


def morph(m: torch.Tensor, px: int) -> torch.Tensor:
    """m: [H, W] float in [0, 1]. px > 0 grows, px < 0 shrinks (square structuring element)."""
    if not px:
        return m
    r = abs(int(px))
    k = 2 * r + 1
    y = m[None, None]
    if px > 0:
        y = F.max_pool2d(y, k, stride=1, padding=r)
    else:
        y = -F.max_pool2d(-y, k, stride=1, padding=r)
    return y[0, 0]


def shape_mask(m: torch.Tensor, grow_px: int = 0, feather_px: int = 0) -> torch.Tensor:
    m = morph(m.clamp(0, 1), grow_px)
    if feather_px > 0:
        m = gaussian_blur(m[None], feather_px / 2.0)[0]
    return m.clamp(0, 1)


def _to_t(x, dev) -> torch.Tensor:
    if not torch.is_tensor(x):
        a = np.ascontiguousarray(x)
        x = torch.from_numpy(a if a.flags.writeable else a.copy())
    return x.to(dev, non_blocking=True)


def mask_stack(masks: Sequence, size: Tuple[int, int], dev) -> torch.Tensor:
    """List of HxW masks (numpy / torch, float [0, 1] or bool / uint8) -> [N, H, W] float on dev."""
    h, w = size
    out = []
    for m in masks:
        t = _to_t(m, dev)
        if t.dtype == torch.bool:
            t = t.float()
        elif t.dtype == torch.uint8:
            t = t.float() / 255.0
        else:
            t = t.float()
        if tuple(t.shape[-2:]) != (h, w):
            t = F.interpolate(t.view(1, 1, *t.shape[-2:]), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        out.append(t.clamp(0, 1))
    if not out:
        return torch.zeros((0, h, w), device=dev)
    return torch.stack(out, 0)


# ------------------------------------------------------------------------------------------------ effects
def render(rgb, masks: Sequence, ids: Sequence[int], labels: Optional[Dict[int, str]] = None,
           opts: Optional[FxOptions] = None, scores: Optional[Dict[int, float]] = None, device=None):
    """One frame. rgb: uint8 HxWx3 (numpy or torch). masks: per-object HxW. Returns
    (frame uint8 numpy: HxWx3, or HxW for 'mask'; alpha float32 HxW or None for the transparent effects)."""
    opts = opts or FxOptions()
    labels = labels or {}
    dev = _dev(device)
    img = _to_t(rgb, dev)
    h, w = img.shape[:2]
    x = img.float().permute(2, 0, 1) / 255.0  # [3, H, W]
    ms = mask_stack(masks, (h, w), dev)
    union = ms.max(0).values if ms.shape[0] else torch.zeros((h, w), device=dev)
    u = shape_mask(union, opts.grow_px, opts.feather_px)
    e = opts.effect
    alpha = None
    if e == "mask":
        return (u * 255.0 + 0.5).to(torch.uint8).cpu().numpy(), None
    if e in ("cutout", "remove"):
        src = rgb.cpu().numpy() if torch.is_tensor(rgb) else np.asarray(rgb)
        return src, (u if e == "cutout" else 1.0 - u).cpu().numpy()
    if e == "blur":
        b = gaussian_blur(x, max(1.0, float(opts.strength)) / 2.0)
        out = b * u + x * (1 - u)
    elif e == "blur_bg":
        out = x * u + background_blur(x, u, max(1.0, float(opts.strength)) / 2.0) * (1 - u)
    elif e == "pixelate":
        bs = max(2, int(opts.strength))
        small = F.interpolate(x[None], size=(max(1, h // bs), max(1, w // bs)), mode="area")
        p = F.interpolate(small, size=(h, w), mode="nearest")[0]
        out = p * u + x * (1 - u)
    elif e == "splash":
        g = (0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2])[None].expand(3, -1, -1)
        out = x * u + g * (1 - u)
    elif e == "spotlight":
        dim = min(1.0, max(0.0, float(opts.strength) / 100.0))
        out = x * u + x * (1.0 - dim) * (1 - u)
    elif e == "fill":
        c = torch.tensor(opts.color, device=dev, dtype=torch.float32).view(3, 1, 1) / 255.0
        out = c * u + x * (1 - u)
    elif e == "replace_bg":
        if opts.bg_image is not None:
            bg = _to_t(opts.bg_image, dev).float().permute(2, 0, 1) / 255.0
            if tuple(bg.shape[-2:]) != (h, w):
                bg = F.interpolate(bg[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        else:
            bg = torch.tensor(opts.color, device=dev, dtype=torch.float32).view(3, 1, 1) / 255.0
        out = x * u + bg * (1 - u)
    else:  # highlight
        out = x.clone()
        a = float(min(1.0, max(0.0, opts.hl_opacity)))
        items = set(opts.hl_items or ())
        th = max(2, round(max(h, w) / 500))
        for i, oid in enumerate(ids):
            m = shape_mask(ms[i], opts.grow_px, opts.feather_px)
            c = torch.tensor(color_of(oid), device=dev, dtype=torch.float32).view(3, 1, 1) / 255.0
            if a > 0:
                out = out * (1 - a * m) + c * (a * m)
            if "outline" in items:
                hard = (m > 0.5).float()
                edge = (morph(hard, th) - morph(hard, -th)).clamp(0, 1)
                out = out * (1 - edge) + c * edge
    frame = (out.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    if e == "highlight":
        frame = draw_labels(frame, ms, ids, labels, scores, opts.hl_items)
    return frame, alpha


def boxes_of(ms: "torch.Tensor") -> List[Optional[List[int]]]:
    """[N, H, W] -> [x0, y0, x1, y1] (exclusive end) of each mask > 0.5, or None when empty."""
    out = []
    if ms.shape[0] == 0:
        return out
    hard = ms > 0.5
    rows = hard.any(2)  # [N, H]
    cols = hard.any(1)  # [N, W]
    for i in range(ms.shape[0]):
        r = torch.nonzero(rows[i]).flatten()
        c = torch.nonzero(cols[i]).flatten()
        if r.numel() == 0 or c.numel() == 0:
            out.append(None)
        else:
            out.append([int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1])
    return out


def centroids(ms: "torch.Tensor") -> List[Optional[Tuple[float, float]]]:
    """[N, H, W] -> (x, y) centre of mass of each mask > 0.5, or None when empty."""
    out = []
    if ms.shape[0] == 0:
        return out
    hard = (ms > 0.5).float()
    tot = hard.sum((1, 2))
    xs = torch.arange(ms.shape[2], device=ms.device, dtype=torch.float32)
    ys = torch.arange(ms.shape[1], device=ms.device, dtype=torch.float32)
    cx = (hard.sum(1) * xs).sum(1) / tot.clamp(min=1)
    cy = (hard.sum(2) * ys).sum(1) / tot.clamp(min=1)
    for i in range(ms.shape[0]):
        out.append(None if float(tot[i]) == 0 else (float(cx[i]), float(cy[i])))
    return out


def draw_labels(frame: np.ndarray, ms, ids, labels, scores, items) -> np.ndarray:
    """Boxes and a label per object (number · concept · score), centred on the object's centre of mass so a
    person's label sits on the body and a face's on the face; labels that would overlap move down."""
    items = set(items or ())
    if not items & {"numbers", "labels", "scores", "boxes"} or not len(ids):
        return frame
    h, w = frame.shape[:2]
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    f = _font(max(14, round(max(w, h) / 60)))
    th = max(2, round(max(h, w) / 500))
    placed: List[Tuple[float, float, float, float]] = []
    for oid, box, cen in zip(ids, boxes_of(ms), centroids(ms)):
        if box is None or cen is None:
            continue
        col = color_of(oid)
        if "boxes" in items:
            d.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=col, width=th)
        parts = []
        if "numbers" in items:
            parts.append(str(oid))
        if "labels" in items and labels.get(oid):
            parts.append(str(labels[oid]))
        if "scores" in items and scores and scores.get(oid) is not None:
            parts.append(f"{100 * float(scores[oid]):.0f}%")
        if not parts:
            continue
        text = " · ".join(parts)
        tb = d.textbbox((0, 0), text, font=f)
        tw, tht = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(3, tht // 4)
        bw, bh = tw + 2 * pad, tht + 2 * pad
        x0 = min(max(0.0, cen[0] - bw / 2), max(0.0, w - bw))
        y0 = min(max(0.0, cen[1] - bh / 2), max(0.0, h - bh))
        for _ in range(12):  # move down (then up) past labels already drawn
            hit = next((r for r in placed if x0 < r[2] and x0 + bw > r[0] and y0 < r[3] and y0 + bh > r[1]), None)
            if hit is None:
                break
            y0 = hit[3] + 2 if hit[3] + 2 + bh <= h else max(0.0, hit[1] - bh - 2)
        placed.append((x0, y0, x0 + bw, y0 + bh))
        d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=pad, fill=col, outline=(255, 255, 255), width=1)
        d.text((x0 + pad - tb[0], y0 + pad - tb[1]), text, fill=(255, 255, 255), font=f)
    return np.asarray(img)


# ------------------------------------------------------------------------------------------------ exports
def polygons(mask: np.ndarray, min_points: int = 3, eps: float = 1.0) -> List[List[float]]:
    """Outer contours of mask > 0.5 as flat [x0, y0, x1, y1, ...] lists (pixel coordinates)."""
    import cv2

    m = (np.asarray(mask) > 0.5).astype(np.uint8)
    if not m.any():
        return []
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, eps, True) if eps > 0 else c
        if len(c) < min_points:
            continue
        out.append([float(v) for v in c.reshape(-1, 2).flatten()])
    return out


def id_map(masks: Sequence[np.ndarray], ids: Sequence[int], size: Tuple[int, int]) -> np.ndarray:
    """uint16 HxW: the object number per pixel (0 = none). Where objects overlap the smaller one wins, so a
    helmet stays visible on the person wearing it."""
    h, w = size
    out = np.zeros((h, w), np.uint16)
    hard = [(np.asarray(m) > 0.5, int(i)) for m, i in zip(masks, ids)]
    for m, i in sorted(hard, key=lambda t: -int(t[0].sum())):
        out[m] = i
    return out


def cv2_resize_bool(m: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(m.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST) > 0


def _save_png16(arr: np.ndarray, path: Path):
    """16-bit ID map PNG; fast compression (these maps are mostly flat areas and compress well anyway)."""
    import cv2

    ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        Path(path).write_bytes(buf.tobytes())  # imencode + write: also for non-ASCII folder names on Windows
    else:
        Image.fromarray(arr).save(path, compress_level=1)


class Exporter:
    """Collects objects per frame (or per picture) and writes the chosen export kinds into out_dir.

    is_video: frames of one clip (JSON / CSV over time, COCO with one image entry per frame, YOLO and ID maps
    one file per frame). Pictures: each add() is one picture (file_name = its name); a folder run shares one
    COCO file, one JSON and one classes.txt."""

    def __init__(self, out_dir: Path, stem: str, kinds: Sequence[str], is_video: bool = False,
                 fps: float = 0.0, size: Optional[Tuple[int, int]] = None, source: str = ""):
        self.out_dir = Path(out_dir)
        self.stem = stem
        self.kinds = set(kinds)
        self.is_video = is_video
        self.fps = float(fps or 0.0)
        self.size = size
        self.source = source
        self.frames: List[dict] = []
        self.objects: Dict[int, dict] = {}
        self.categories: List[str] = []
        self.coco_images: List[dict] = []
        self.coco_anns: List[dict] = []
        self.counts: List[Tuple[int, float, Dict[str, int]]] = []
        self.paths: Dict[str, str] = {}
        self._pool = None
        self._futures: list = []
        self._coco_pending: List[int] = []
        self._coco_done: Dict[int, List[dict]] = {}
        if self.kinds & {"yolo", "id_map"}:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def _cat(self, label: str) -> int:
        label = label or "object"
        if label not in self.categories:
            self.categories.append(label)
        return self.categories.index(label)

    def _dir(self, kind: str) -> Path:
        d = self.out_dir / f"{self.stem}_{kind}"
        d.mkdir(parents=True, exist_ok=True)
        self.paths.setdefault(kind, str(d))
        return d

    def _stats(self, masks: Sequence, size: Tuple[int, int], need_hard: bool, need_map: bool):
        """Areas, boxes and centroids of every mask > 0.5 in one pass on the masks' own device (the GPU in
        video runs), one small copy back; the hard uint8 masks (polygons) and the ID map only when asked."""
        h, w = size
        dev = next((m.device for m in masks if torch is not None and torch.is_tensor(m)), None)
        if torch is None or dev is None:  # numpy masks: the same numbers on the CPU
            hard = [np.asarray(m) > 0.5 for m in masks]
            hard = [x if x.shape == (h, w) else cv2_resize_bool(x, (h, w)) for x in hard]
            st = np.stack(hard, 0) if hard else np.zeros((0, h, w), bool)
            areas = st.sum((1, 2)).astype(np.int64)
            rows, cols = st.any(2), st.any(1)
            cx = (st.sum(1) * np.arange(w)).sum(1) / np.maximum(areas, 1)
            cy = (st.sum(2) * np.arange(h)).sum(1) / np.maximum(areas, 1)
            hard_np = st.astype(np.uint8) if need_hard else None
            mp = None
            if need_map:
                mp = np.zeros((h, w), np.uint16)
                for k in np.argsort(-areas, kind="stable"):
                    mp[st[k]] = k + 1  # index + 1; mapped to object ids by the caller
        else:
            st = mask_stack(masks, (h, w), dev) > 0.5
            areas_t = st.sum((1, 2))
            rows, cols = st.any(2), st.any(1)
            xs = torch.arange(w, device=dev, dtype=torch.float32)
            ys = torch.arange(h, device=dev, dtype=torch.float32)
            cx_t = st.sum(1).float() @ xs / areas_t.clamp(min=1)
            cy_t = st.sum(2).float() @ ys / areas_t.clamp(min=1)
            mp_t = None
            if need_map and st.shape[0]:
                order = torch.argsort(areas_t, descending=True, stable=True)
                mp_t = torch.zeros((h, w), device=dev, dtype=torch.int32)
                for k in order.tolist():  # largest first: a smaller object on top of a larger one wins
                    mp_t = torch.where(st[k], k + 1, mp_t)
            hard_t = st.to(torch.uint8) if need_hard else None
            areas = areas_t.cpu().numpy().astype(np.int64)
            rows, cols = rows.cpu().numpy(), cols.cpu().numpy()
            cx, cy = cx_t.cpu().numpy(), cy_t.cpu().numpy()
            hard_np = hard_t.cpu().numpy() if hard_t is not None else None
            mp = mp_t.to(torch.int32).cpu().numpy().astype(np.uint16) if mp_t is not None else (
                np.zeros((h, w), np.uint16) if need_map else None)
        boxes = []
        for i in range(len(masks)):
            r, c = np.flatnonzero(rows[i]), np.flatnonzero(cols[i])
            boxes.append(None if (areas[i] == 0 or not len(r) or not len(c))
                         else [int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1])
        return areas, boxes, cx, cy, hard_np, mp

    def _submit(self, fn, *args):
        """File writes (ID-map PNGs, YOLO text, polygons) run on a small thread pool so the GPU loop goes on;
        close() waits for them and raises the first error."""
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sam_export")
        self._futures.append(self._pool.submit(fn, *args))
        if len(self._futures) > 16:  # bound the backlog (memory) and surface errors early
            for f in [f for f in self._futures if f.done()]:
                f.result()
            self._futures = [f for f in self._futures if not f.done()]
            while len(self._futures) > 16:
                self._futures.pop(0).result()

    def add(self, index: int, masks: Dict[int, object], labels: Dict[int, str],
            scores: Optional[Dict[int, float]] = None, file_name: Optional[str] = None,
            size: Optional[Tuple[int, int]] = None):
        """masks: {obj_id: float HxW numpy or torch tensor}; size (h, w) of the picture / frame."""
        scores = dict(scores or {})
        labels = dict(labels)
        if size is None:
            m0 = next(iter(masks.values()), None)
            size = tuple(m0.shape[-2:]) if m0 is not None else (self.size[1], self.size[0]) if self.size else (0, 0)
        h, w = int(size[0]), int(size[1])
        t = round(index / self.fps, 4) if (self.is_video and self.fps) else None
        tag = file_name or f"{self.stem}_{index:06d}"
        need_poly = bool(self.kinds & {"coco", "yolo"})
        oids = sorted(masks)
        areas, boxes, cx, cy, hard, mp = self._stats([masks[o] for o in oids], (h, w), need_poly,
                                                     "id_map" in self.kinds)
        objs, count, keep = [], {}, []
        for k, oid in enumerate(oids):
            area, box = int(areas[k]), boxes[k]
            if area == 0 or box is None:
                continue
            keep.append(k)
            label = labels.get(oid) or "object"
            self._cat(label)
            count[label] = count.get(label, 0) + 1
            o = {"id": int(oid), "label": label, "box": box, "area": area,
                 "centroid": [round(float(cx[k]), 1), round(float(cy[k]), 1)]}
            if scores.get(oid) is not None:
                o["score"] = round(float(scores[oid]), 4)
            objs.append(o)
            info = self.objects.setdefault(int(oid), {"label": label, "first": index, "last": index, "frames": 0})
            info["last"] = index
            info["frames"] += 1
        img_id = len(self.coco_images) + 1
        if "coco" in self.kinds:
            im = {"id": img_id, "file_name": tag if not self.is_video else f"{tag}.png", "width": w, "height": h}
            if self.is_video:
                im["frame_index"] = int(index)
            self.coco_images.append(im)
            self._coco_pending.append(img_id)
        if need_poly:
            items = [(int(oids[k]), self._cat(labels.get(oids[k]) or "object"), int(areas[k]), boxes[k],
                      scores.get(oids[k]), hard[k]) for k in keep]
            yolo_path = (self._dir("yolo") / f"{Path(tag).stem}.txt") if "yolo" in self.kinds else None
            self._submit(self._write_polys, img_id, items, (h, w), yolo_path)
        if "id_map" in self.kinds:
            lut = np.zeros(len(oids) + 1, np.uint16)
            lut[1:] = np.asarray(oids, np.uint16)
            self._submit(_save_png16, lut[mp], self._dir("id_map") / f"{Path(tag).stem}.png")
        rec = {"frame" if self.is_video else "image": index if self.is_video else tag, "objects": objs}
        if t is not None:
            rec["time_s"] = t
        if "json" in self.kinds:
            self.frames.append(rec)
        if "csv" in self.kinds:
            self.counts.append((index if self.is_video else tag, t or 0.0, count))

    def _write_polys(self, img_id: int, items, size: Tuple[int, int], yolo_path: Optional[Path]):
        h, w = size
        anns, lines = [], []
        for oid, cat, area, box, score, hard in items:
            polys = polygons(hard)
            if "coco" in self.kinds and polys:
                ann = {"image_id": img_id, "category_id": cat + 1, "segmentation": polys, "area": area,
                       "iscrowd": 0, "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]]}
                if self.is_video:
                    ann["track_id"] = oid
                if score is not None:
                    ann["score"] = round(float(score), 4)
                anns.append(ann)
            if yolo_path is not None:
                for poly in polys:
                    pts = np.asarray(poly, np.float64).reshape(-1, 2) / np.array([w, h], np.float64)
                    lines.append(f"{cat} " + " ".join(f"{v:.6f}" for v in pts.clip(0, 1).flatten()))
        if yolo_path is not None:
            yolo_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self._coco_done[img_id] = anns

    def _drain(self):
        for f in self._futures:
            f.result()
        self._futures = []
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for img_id in self._coco_pending:  # annotation ids in image order, whatever order the threads ran in
            for ann in self._coco_done.pop(img_id, []):
                self.coco_anns.append(dict(ann, id=len(self.coco_anns) + 1))
        self._coco_pending = []

    def close(self) -> Dict[str, str]:
        self._drain()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if "json" in self.kinds:
            p = self.out_dir / f"{self.stem}_objects.json"
            doc = {"source": self.source, "fps": self.fps or None,
                   "objects": {str(k): v for k, v in sorted(self.objects.items())},
                   "categories": self.categories, ("frames" if self.is_video else "images"): self.frames}
            p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            self.paths["json"] = str(p)
        if "coco" in self.kinds:
            p = self.out_dir / f"{self.stem}_coco.json"
            doc = {"info": {"description": f"SAM 3.1 annotations of {self.source}"},
                   "images": self.coco_images, "annotations": self.coco_anns,
                   "categories": [{"id": i + 1, "name": c} for i, c in enumerate(self.categories)]}
            p.write_text(json.dumps(doc), encoding="utf-8")
            self.paths["coco"] = str(p)
        if "yolo" in self.kinds:
            d = self._dir("yolo")
            (d / "classes.txt").write_text("\n".join(self.categories or ["object"]) + "\n", encoding="utf-8")
        if "csv" in self.kinds:
            p = self.out_dir / f"{self.stem}_counts.csv"
            labels = list(self.categories)
            with p.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow((["frame", "time_s"] if self.is_video else ["image"]) + ["total"] + labels)
                for idx, t, cnt in self.counts:
                    row = [idx, t] if self.is_video else [idx]
                    wr.writerow(row + [sum(cnt.values())] + [cnt.get(lb, 0) for lb in labels])
            self.paths["csv"] = str(p)
        return dict(self.paths)


def save_object_masks(out_dir: Path, stem: str, masks: Dict[int, np.ndarray], labels: Dict[int, str]) -> List[str]:
    out = []
    for oid in sorted(masks):
        p = Path(out_dir) / f"{stem}_obj{oid:02d}_{safe_name(labels.get(oid, 'object'))}_mask.png"
        Image.fromarray((np.clip(np.asarray(masks[oid], np.float32), 0, 1) * 255 + 0.5).astype(np.uint8)).save(p)
        out.append(str(p))
    return out


HARDEN = 6.0  # SAM 3.1 probability -> alpha slope: p >= 0.59 is opaque, p <= 0.41 transparent (a 1-2 px edge)
WEAK = 0.3  # uncertain parts (p >= WEAK) joined to an object's confident part (p >= 0.5) belong to the object


def _attached(reach: np.ndarray, core: np.ndarray) -> np.ndarray:
    """The connected parts (8-neighbour) of ``reach`` that touch ``core``."""
    from scipy import ndimage

    lab, n = ndimage.label(reach, structure=ndimage.generate_binary_structure(reach.ndim, reach.ndim))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[core])] = True
    keep[0] = False
    return keep[lab]


def _box(reach: np.ndarray):
    """Bounding slices of a 2-D boolean (labelling only looks there: a small object in a 6000 px photo stays cheap)."""
    rows, cols = np.flatnonzero(reach.any(1)), np.flatnonzero(reach.any(0))
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def harden(m):
    """SAM 3.1 mask probabilities -> a solid alpha with a short soft edge. numpy or torch, same shape.

    Used as alpha directly, the probabilities left low-confidence insides half see-through; a plain ramp around 0.5
    (V1.0) made them worse, because SAM 3.1 gives the parts it is unsure belong to the object p of about 0.4-0.5
    (the bedroll strapped on a backpack, the coin pile in a chest: 0.47 / 0.51 mean, 0.38 / 0.41 after the ramp).
    Hysteresis keeps them: pixels with p >= WEAK that are joined to the object's confident part (p >= 0.5) get the
    same short ramp centred on WEAK, so they are solid and their outer edge stays soft; everything else (holes,
    background gaps, stray specks: SAM 3.1 gives them p < 0.2) keeps the ramp around 0.5."""
    lo = WEAK - 0.5 / HARDEN  # the lifted ramp reaches 0 here: the joined region ends where its alpha is 0
    if torch is not None and torch.is_tensor(m):
        p = m.float()
        a = ((p - 0.5) * HARDEN + 0.5).clamp_(0.0, 1.0)
        reach, core = p > lo, p >= 0.5
        if p.ndim != 2 or not bool(core.any()) or not bool((reach & ~core).any()):
            if p.ndim == 2:
                return a
            return torch.from_numpy(harden(p.detach().cpu().numpy())).to(p.device)
        r_np = reach.cpu().numpy()
        ys, xs = _box(r_np)
        att = torch.zeros_like(reach)
        att[ys, xs] = torch.from_numpy(_attached(r_np[ys, xs], core[ys, xs].cpu().numpy())).to(p.device)
        return torch.where(att, torch.maximum(a, ((p - WEAK) * HARDEN + 0.5).clamp_(0.0, 1.0)), a)
    p = np.asarray(m, np.float32)
    a = np.clip((p - 0.5) * HARDEN + 0.5, 0.0, 1.0)
    reach, core = p > lo, p >= 0.5
    if not core.any() or not (reach & ~core).any():
        return a
    att = np.zeros(p.shape, bool)
    if p.ndim == 2:
        ys, xs = _box(reach)
        att[ys, xs] = _attached(reach[ys, xs], core[ys, xs])
    else:
        att = _attached(reach, core)
    return np.where(att, np.maximum(a, np.clip((p - WEAK) * HARDEN + 0.5, 0.0, 1.0)), a)


def save_cutouts(out_dir: Path, stem: str, rgb: np.ndarray, masks: Dict[int, np.ndarray], labels: Dict[int, str],
                 pad: int = 8) -> List[str]:
    out = []
    h, w = rgb.shape[:2]
    for oid in sorted(masks):
        m = np.clip(np.asarray(masks[oid], np.float32), 0, 1)
        ys, xs = np.nonzero(m > 0.5)
        if xs.size == 0:
            continue
        x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        x1, y1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
        rgba = np.dstack([rgb[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255 + 0.5).astype(np.uint8)])
        p = Path(out_dir) / f"{stem}_obj{oid:02d}_{safe_name(labels.get(oid, 'object'))}.png"
        Image.fromarray(rgba, "RGBA").save(p)
        out.append(str(p))
    return out
