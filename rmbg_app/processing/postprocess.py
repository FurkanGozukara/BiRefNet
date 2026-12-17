"""Matte post-processing, foreground colour decontamination, compositing, image I/O and saving.

Conventions
-----------
* ``rgb``: uint8 RGB array (H, W, 3) at source size. PIL images and torch tensors (HWC or CHW, uint8 or
  float in [0, 1]) are accepted everywhere.
* ``alpha``: float32 matte (H, W) in [0, 1] at source size. uint8 / PIL "L" / torch tensors are accepted.
* ``device``: ``None`` / ``"auto"`` picks CUDA for images of at least ``GPU_MIN_PIXELS`` pixels when CUDA is
  available, else CPU. ``"cuda"`` forces the GPU (falls back to CPU when CUDA is missing), ``"cpu"`` runs
  multi-threaded torch-CPU maths with OpenCV filters, ``"numpy"`` pure NumPy/OpenCV (also the fallback
  without torch). All back ends implement the same operations and give the same results within rounding.

Sources of the algorithms (neutral provenance):
* Foreground estimation: the blur-fusion estimator of ZhengPeng7/BiRefNet ``image_proc.py`` (main branch,
  retrieved 2026-12-05), itself after Photoroom/fast-foreground-estimation. The GPU box blur here uses
  summed-area tables instead of ``avg_pool2d`` (same result, O(1) per pixel instead of O(r^2)).
* Mask tools (sensitivity, offset, feather, fill holes, invert): the feature set of 1038lab/ComfyUI-RMBG.
* Speck removal: rembg's morphological clean-up idea, implemented with connected components.
* Source alpha preservation and EXIF transpose: fffiloni/matte-rmbg3 ``engine.py``.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import warnings
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageOps, UnidentifiedImageError

try:  # torch is part of the app; keep the module importable without it for tooling.
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None

log = logging.getLogger(__name__)

GPU_MIN_PIXELS = 1_000_000          # auto device: below this the transfer costs more than it saves
LARGE_SIGMA = 8.0                   # gaussian sigmas above this run on a downscaled copy (visually identical)
URL_MAX_BYTES = 64 * 1024 * 1024
URL_TIMEOUT = 20
PREVIEW_MAX_SIDE = 2048
SHADOW_REFERENCE_SIDE = 1024        # shadow offset / blur and bg blur are given for a 1024 px long side
BACKGROUNDS = ("transparent", "color", "image", "blur", "original")
OUTPUT_FORMATS = ("png", "webp", "tiff", "jpg")
_EXT = {"png": ".png", "webp": ".webp", "tiff": ".tif", "jpg": ".jpg"}

Image.MAX_IMAGE_PIXELS = 400_000_000  # 20000 x 20000; the default guard trips on large scans


# ----------------------------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------------------------
@dataclass
class PostSettings:
    # matte
    threshold: float = 0.0          # 0 = keep soft matte; (0,1) = binary at that level
    sensitivity: float = 0.5        # 0.5 neutral; >0.5 keeps more of uncertain areas, <0.5 removes more
    offset_px: int = 0              # +expand / -shrink, pixels at source size
    feather_px: float = 0.0         # gaussian sigma (px) softening the matte edge
    fill_holes: bool = False        # fill enclosed holes inside the subject
    remove_specks: int = 0          # drop islands whose matte mass is < N % of the largest island (0 = off)
    invert: bool = False
    # foreground colour
    refine_foreground: bool = True  # colour decontamination (blur-fusion estimator)
    refine_radius: int = 90
    # composition
    background: str = "transparent"  # transparent | color | image | blur | original (mask preview only)
    bg_color: str = "#FFFFFF"
    bg_image: str | None = None     # path or URL; cover-resized to the output
    bg_blur: int = 30               # blur radius for a 1024 px long side (scaled with the image)
    shadow: bool = False            # soft drop shadow under the subject
    shadow_opacity: float = 0.35
    shadow_offset: tuple = (0, 18)  # (dx, dy) for a 1024 px long side (scaled with the image)
    shadow_blur: int = 25           # blur radius for a 1024 px long side (scaled with the image)
    crop_to_subject: bool = False
    crop_padding_pct: float = 5.0   # padding as % of the subject box's longer side
    square_canvas: bool = False     # centre the subject on a square canvas (marketplace style)
    keep_source_alpha: bool = True  # final alpha = min(model alpha, source alpha) for inputs with alpha
    # output
    output_format: str = "png"      # png | webp (lossless, alpha) | tiff | jpg (opaque background only)
    jpg_quality: int = 95
    save_cutout: bool = True
    save_mask: bool = False         # L-mode matte PNG
    save_overlay: bool = False      # preview: red/green tint overlay

    def to_dict(self) -> dict:
        d = asdict(self)
        d["shadow_offset"] = list(self.shadow_offset)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "PostSettings":
        """Build from a preset dict; unknown keys are ignored, missing keys keep their defaults."""
        if not d:
            return cls()
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        if "shadow_offset" in kw and kw["shadow_offset"] is not None:
            kw["shadow_offset"] = tuple(kw["shadow_offset"])
        return cls(**kw)

    def updated(self, **kw) -> "PostSettings":
        return replace(self, **kw)


# ----------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------
def cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def resolve_device(device: Any = None, npix: int = 0) -> str:
    """'cpu' or a CUDA device string. ``None``/'auto' -> CUDA only for images >= GPU_MIN_PIXELS."""
    if device is None or str(device) == "auto":
        return "cuda" if (cuda_available() and npix >= GPU_MIN_PIXELS) else "cpu"
    dev = str(device)
    if dev.startswith("cuda") and not cuda_available():
        log.warning("CUDA requested but not available; using the CPU")
        return "cpu"
    return dev


COMPOSE_BYTES_PER_PIXEL = 110  # measured GPU peak of compose with edge refine, shadow and a square canvas: 94 B/px


def gpu_has_room(device: str, npix: int) -> bool:
    """True when the GPU has the memory to finish a picture of ``npix`` pixels: free memory plus what this process
    holds unused in its cache. A 6000 x 4000 photo needs about 2.3 GB; on an 8 GB card beside a loaded model, or a
    GPU shared with another job, a bigger one is finished on the CPU instead of running out of memory."""
    try:
        free, _total = torch.cuda.mem_get_info(torch.device(device))
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    except Exception:
        return True
    return COMPOSE_BYTES_PER_PIXEL * float(npix) <= 0.9 * float(free + cached)


def _cuda_oom(exc: BaseException) -> bool:
    """A CUDA out-of-memory error (torch.OutOfMemoryError, or a RuntimeError saying so)."""
    if torch is None:
        return False
    oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or (isinstance(exc, RuntimeError)
                                                           and "CUDA out of memory" in str(exc))


def _is_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


_RGBA_RE = re.compile(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*[\d.]+)?\s*\)", re.I)


def parse_color(value: Any, default=(255, 255, 255)) -> tuple[int, int, int]:
    """'#RGB', '#RRGGBB', '#RRGGBBAA', 'rgb(...)', 'rgba(...)' (floats too, as Gradio sends), 'r,g,b',
    CSS names, or a 3/4-tuple -> (r, g, b)."""
    if value is None or value == "":
        return tuple(default)
    if isinstance(value, (tuple, list, np.ndarray)):
        v = [int(round(float(c))) for c in list(value)[:3]]
        return tuple(int(min(255, max(0, c))) for c in v)
    s = str(value).strip()
    m = _RGBA_RE.fullmatch(s)
    if m:
        return tuple(int(min(255, max(0, round(float(g))))) for g in m.groups())
    if re.fullmatch(r"\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}", s):
        return tuple(int(min(255, int(c))) for c in s.split(","))
    if re.fullmatch(r"#?[0-9a-fA-F]{8}", s):
        s = "#" + s.lstrip("#")[:6]
    if re.fullmatch(r"[0-9a-fA-F]{6}|[0-9a-fA-F]{3}", s):
        s = "#" + s
    try:
        return tuple(ImageColor.getrgb(s)[:3])
    except ValueError:
        log.warning("Unrecognised colour %r; using %s", value, default)
        return tuple(default)


def as_rgb_uint8(img: Any) -> np.ndarray:
    """PIL / numpy / torch image -> contiguous uint8 RGB (H, W, 3)."""
    if isinstance(img, Image.Image):
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.asarray(img)
    if _is_tensor(img):
        t = img.detach()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
            t = t.permute(1, 2, 0)
        if t.is_floating_point():
            t = (t.clamp(0, 1) * 255 + 0.5).to(torch.uint8)
        img = t.cpu().numpy()
    a = np.asarray(img)
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
        elif a.dtype == np.uint16:
            a = (a >> 8).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.shape[2] == 4:
        a = a[:, :, :3]
    return np.ascontiguousarray(a)


def as_alpha_float(alpha: Any, size_hw: tuple[int, int] | None = None) -> np.ndarray:
    """PIL 'L' / numpy / torch matte -> float32 (H, W) in [0, 1], resized to ``size_hw`` when given."""
    if isinstance(alpha, Image.Image):
        if alpha.mode in ("RGBA", "LA", "PA"):
            alpha = alpha.getchannel("A")
        elif alpha.mode != "L":
            alpha = alpha.convert("L")
        a = np.asarray(alpha, dtype=np.float32) / 255.0
    else:
        if _is_tensor(alpha):
            t = alpha.detach().float() if alpha.is_floating_point() else alpha.detach()
            alpha = t.cpu().numpy()
        a = np.asarray(alpha)
        while a.ndim > 2:
            if a.shape[0] == 1:
                a = a[0]
            elif a.shape[-1] == 1:
                a = a[..., 0]
            else:
                a = a[..., -1] if a.shape[-1] in (2, 4) else a[..., 0]
        if a.dtype == np.uint8:
            a = a.astype(np.float32) / 255.0
        elif a.dtype == np.uint16:
            a = a.astype(np.float32) / 65535.0
        elif a.dtype == np.bool_:
            a = a.astype(np.float32)
        else:
            a = np.clip(a.astype(np.float32, copy=False), 0.0, 1.0)
    if size_hw is not None and a.shape[:2] != tuple(size_hw):
        a = cv2.resize(a, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(a, dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------
# back ends: identical operations on float32 HWC / HW arrays (NumPy+OpenCV) or tensors (torch)
# ----------------------------------------------------------------------------------------------------------
_CROSS3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _disk_rects(r: int) -> list[tuple[int, int]]:
    """Half extents (hx, hy) of rectangles whose union approximates a disk of radius r (corners on the
    circle every 15 degrees). Dilation by a union = max of rectangle dilations, each separable and fast."""
    rects = []
    for deg in range(0, 91, 15):
        th = np.deg2rad(deg)
        rc = (int(round(r * np.cos(th))), int(round(r * np.sin(th))))
        if rc not in rects:
            rects.append(rc)
    return rects


class _NumpyOps:
    name = "cpu"

    def rgb(self, x) -> np.ndarray:
        return as_rgb_uint8(x).astype(np.float32) * (1.0 / 255.0)

    def alpha(self, x, hw=None) -> np.ndarray:
        return as_alpha_float(x, hw)

    @staticmethod
    def numpy(x) -> np.ndarray:
        return x

    @staticmethod
    def to_uint8(x) -> np.ndarray:
        return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    @staticmethod
    def clip(x, lo, hi):
        return np.clip(x, lo, hi)

    @staticmethod
    def full(h, w, color) -> np.ndarray:
        out = np.empty((h, w, 3), np.float32)
        out[:] = np.asarray(color, np.float32) / 255.0
        return out

    @staticmethod
    def zeros_like(x):
        return np.zeros_like(x)

    @staticmethod
    def index_hw(x, rows, cols):
        return x[rows[:, None], cols[None, :]]

    @staticmethod
    def arange(a, b):
        return np.arange(a, b)

    @staticmethod
    def resize(x, w, h, area=False):
        interp = cv2.INTER_AREA if area else cv2.INTER_LINEAR
        return cv2.resize(x, (int(w), int(h)), interpolation=interp)

    def gaussian(self, x, sigma: float):
        if sigma <= 0:
            return x
        if sigma > LARGE_SIGMA:
            h, w = x.shape[:2]
            f = sigma / (LARGE_SIGMA / 2)
            sw, sh = max(1, int(round(w / f))), max(1, int(round(h / f)))
            small = cv2.resize(x, (sw, sh), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)

    @staticmethod
    def box(x, k: int):
        # same window as the GPU version / upstream ``mean_blur`` (even k: k/2-1 before, k/2 after)
        anc = k // 2 - 1 if k % 2 == 0 else k // 2
        return cv2.blur(x, (k, k), anchor=(anc, anc), borderType=cv2.BORDER_REPLICATE)

    @staticmethod
    def _morph(x, r: int, dilate: bool):
        op = cv2.dilate if dilate else cv2.erode
        comb = np.maximum if dilate else np.minimum
        out = None
        for hx, hy in _disk_rects(r):
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * hx + 1, 2 * hy + 1))
            y = op(x, k, borderType=cv2.BORDER_REPLICATE)
            out = y if out is None else comb(out, y, out=out)
        return out

    def dilate(self, x, r):
        return self._morph(x, r, True)

    def erode(self, x, r):
        return self._morph(x, r, False)


class _TorchOps:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.name = str(self.device)

    # conversions -----------------------------------------------------------------------------------------
    def rgb(self, x):
        if _is_tensor(x):
            t = x.detach().to(self.device)
            if t.ndim == 4:
                t = t[0]
            if t.ndim == 3 and t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
                t = t.permute(1, 2, 0)
            if t.shape[-1] == 4:
                t = t[..., :3]
            if t.is_floating_point():
                return t.float().clamp(0, 1)
            return t.float() * (1.0 / 255.0)
        a = as_rgb_uint8(x)
        return torch.from_numpy(a).to(self.device, non_blocking=True).float().mul_(1.0 / 255.0)

    def alpha(self, x, hw=None):
        if _is_tensor(x):
            t = x.detach().to(self.device)
            while t.ndim > 2:
                t = t[0] if t.shape[0] == 1 else t[..., 0]
            t = t.float() / 255.0 if t.dtype == torch.uint8 else t.float().clamp(0, 1)
            if hw is not None and tuple(t.shape) != tuple(hw):
                t = F.interpolate(t[None, None], size=hw, mode="bilinear", align_corners=False)[0, 0]
            return t.contiguous()
        return torch.from_numpy(as_alpha_float(x, hw)).to(self.device, non_blocking=True)

    @staticmethod
    def numpy(x) -> np.ndarray:
        return x.detach().float().cpu().numpy()

    @staticmethod
    def to_uint8(x) -> np.ndarray:
        return (x.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    @staticmethod
    def clip(x, lo, hi):
        return x.clamp(lo, hi)

    def full(self, h, w, color):
        c = torch.tensor(color, dtype=torch.float32, device=self.device) / 255.0
        return c.view(1, 1, 3).expand(h, w, 3).contiguous()

    @staticmethod
    def zeros_like(x):
        return torch.zeros_like(x)

    @staticmethod
    def index_hw(x, rows, cols):
        return x.index_select(0, rows).index_select(1, cols)

    def arange(self, a, b):
        return torch.arange(a, b, device=self.device)

    # NCHW helpers ----------------------------------------------------------------------------------------
    @staticmethod
    def _nchw(x):
        return (x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]), x.ndim

    @staticmethod
    def _back(t, ndim):
        return t[0, 0] if ndim == 2 else t[0].permute(1, 2, 0).contiguous()

    def resize(self, x, w, h, area=False):
        t, nd = self._nchw(x)
        mode = "area" if area else "bilinear"
        kw = {} if area else {"align_corners": False}
        return self._back(F.interpolate(t, size=(int(h), int(w)), mode=mode, **kw), nd)

    def _gauss_exact(self, t, sigma):
        r = max(1, int(math.ceil(3.0 * sigma)))
        xs = torch.arange(-r, r + 1, device=t.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (xs / sigma) ** 2)
        k = k / k.sum()
        c = t.shape[1]
        t = F.pad(t, (r, r, 0, 0), mode="replicate")
        t = F.conv2d(t, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        t = F.pad(t, (0, 0, r, r), mode="replicate")
        return F.conv2d(t, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    def gaussian(self, x, sigma: float):
        if sigma <= 0:
            return x
        t, nd = self._nchw(x)
        if sigma > LARGE_SIGMA:
            h, w = t.shape[-2:]
            f = sigma / (LARGE_SIGMA / 2)
            sh, sw = max(1, int(round(h / f))), max(1, int(round(w / f)))
            small = F.interpolate(t, size=(sh, sw), mode="area")
            small = self._gauss_exact(small, sigma / f)
            t = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
        else:
            t = self._gauss_exact(t, sigma)
        return self._back(t, nd)

    def box(self, x, k: int):
        """cv2.blur equivalent via summed-area tables (padding as upstream ``mean_blur``).

        One channel at a time: the float64 tables of a 6000 x 4000 RGB photo at once took about 1 GB each, and the
        edge refine of the E-commerce preset peaked at 4.1 GB (6.8 GB for 6300 x 6300) on top of the model."""
        t, nd = self._nchw(x)
        if k % 2 == 0:
            pl, pr = k // 2 - 1, k // 2
        else:
            pl = pr = k // 2
        out = torch.empty(t.shape, dtype=torch.float32, device=t.device)
        for ch in range(t.shape[1]):
            # float64 sums: fp32 differencing noise would be amplified where alpha ~ 0 (1e-5 denominators)
            u = F.pad(t[:, ch:ch + 1], (pl, pr, pl, pr), mode="replicate").double()
            u = F.pad(u.cumsum(2), (0, 0, 1, 0))
            u = u[:, :, k:, :] - u[:, :, :-k, :]
            u = F.pad(u.cumsum(3), (1, 0, 0, 0))
            out[:, ch:ch + 1] = (u[..., k:] - u[..., :-k]) * (1.0 / (k * k))
            del u
        return self._back(out, nd)

    def _morph(self, x, r, dilate: bool):
        t, nd = self._nchw(x)
        if not dilate:
            t = -t
        out = None
        for hx, hy in _disk_rects(r):
            y = t
            if hx > 0:
                y = F.max_pool2d(F.pad(y, (hx, hx, 0, 0), mode="replicate"), (1, 2 * hx + 1), stride=1)
            if hy > 0:
                y = F.max_pool2d(F.pad(y, (0, 0, hy, hy), mode="replicate"), (2 * hy + 1, 1), stride=1)
            out = y if out is None else torch.maximum(out, y)
        if not dilate:
            out = -out
        return self._back(out, nd)

    def dilate(self, x, r):
        return self._morph(x, r, True)

    def erode(self, x, r):
        return self._morph(x, r, False)


class _HybridCPUOps(_TorchOps):
    """CPU back end used when torch is present: multi-threaded torch element-wise maths on CPU tensors,
    OpenCV for the filters (zero-copy numpy views). About 1.7x faster than pure NumPy on the 4K
    decontamination (measured 2026-12-05: 527 ms vs 870 ms, identical output)."""

    def __init__(self):
        super().__init__("cpu")
        self.name = "cpu"

    @staticmethod
    def _cv(fn, x, *args):
        return torch.from_numpy(fn(np.ascontiguousarray(x.contiguous().numpy()), *args))

    def resize(self, x, w, h, area=False):
        return self._cv(_NumpyOps.resize, x, w, h, area)

    def gaussian(self, x, sigma: float):
        return x if sigma <= 0 else self._cv(_NP_OPS.gaussian, x, sigma)

    def box(self, x, k: int):
        return self._cv(_NumpyOps.box, x, k)

    def dilate(self, x, r):
        return self._cv(_NP_OPS.dilate, x, r)

    def erode(self, x, r):
        return self._cv(_NP_OPS.erode, x, r)


_NP_OPS = _NumpyOps()
_TORCH_OPS: dict[str, _TorchOps] = {}


def _ops(device: str):
    """'numpy' -> pure NumPy/OpenCV (also the fallback without torch); 'cpu' -> hybrid torch-CPU + OpenCV;
    'cuda[:n]' -> torch on that GPU."""
    if device == "numpy" or torch is None:
        return _NP_OPS
    if device not in _TORCH_OPS:
        _TORCH_OPS[device] = _HybridCPUOps() if device == "cpu" else _TorchOps(device)
    return _TORCH_OPS[device]


def _sync(device: str):
    if str(device).startswith("cuda") and torch is not None:
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------------------------------------
# image loading
# ----------------------------------------------------------------------------------------------------------
_HEIF_TRIED = False


def _try_register_heif() -> bool:
    """Register pillow-heif when the user has it installed (not a dependency)."""
    global _HEIF_TRIED
    if _HEIF_TRIED:
        return ".heic" in Image.registered_extensions()
    _HEIF_TRIED = True
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
        return True
    except Exception:
        return False


def supported_input_extensions() -> list[str]:
    _try_register_heif()
    exts = set(Image.registered_extensions())
    return sorted(exts)


def _download(url: str, max_bytes: int, timeout: float) -> bytes:
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (compatible; image-tool)"}
    with requests.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as r:
        r.raise_for_status()
        cl = r.headers.get("Content-Length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            raise ValueError(f"Image at URL is {int(cl) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB")
        buf = io.BytesIO()
        for chunk in r.iter_content(chunk_size=1 << 16):
            buf.write(chunk)
            if buf.tell() > max_bytes:
                raise ValueError(f"Image at URL exceeds the {max_bytes / 1e6:.0f} MB limit")
    return buf.getvalue()


def _high_bit_to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        mx = float(np.nanmax(arr)) if arr.size else 1.0
        scale = 255.0 if mx <= 1.0 + 1e-6 else (255.0 / 65535.0 if mx > 255.0 else 1.0)
        return np.clip(np.nan_to_num(arr) * scale + 0.5, 0, 255).astype(np.uint8)
    mx = int(arr.max()) if arr.size else 0
    if mx > 255:  # 16-bit data (also stored in 32-bit 'I' mode)
        return np.clip((arr.astype(np.float32) / 257.0) + 0.5, 0, 255).astype(np.uint8)
    return arr.astype(np.uint8)


def load_image(path_or_url: Any, *, max_bytes: int = URL_MAX_BYTES, timeout: float = URL_TIMEOUT
               ) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Load any image Pillow can read (+ HEIC when pillow-heif is installed) from a path, URL, bytes, PIL
    image or array.

    Returns ``(rgb uint8 HxWx3, source_alpha float32 HxW or None, info)``. ``source_alpha`` is None when the
    input has no alpha channel or a fully opaque one. EXIF orientation is applied; palette, CMYK, LA, I;16
    and 16-bit RGB(A) inputs are converted to 8-bit RGB (+ alpha). Animated files give their first frame.
    """
    info: dict[str, Any] = {"name": "image", "path": None, "url": None, "format": None, "mode": None,
                            "bit_depth": 8, "frames": 1, "exif_transposed": False, "has_alpha": False,
                            "icc_profile": None}
    if isinstance(path_or_url, np.ndarray) or _is_tensor(path_or_url):
        arr = path_or_url.detach().cpu().numpy() if _is_tensor(path_or_url) else path_or_url
        alpha = None
        if arr.ndim == 3 and arr.shape[2] == 4:
            alpha = as_alpha_float(arr[..., 3])
            info["has_alpha"] = True
        rgb = as_rgb_uint8(arr)
        info.update(width=rgb.shape[1], height=rgb.shape[0], mode="array")
        if alpha is not None and alpha.min() >= 1.0:
            alpha = None
        return rgb, alpha, info

    if isinstance(path_or_url, Image.Image):
        img = path_or_url
        if getattr(img, "filename", None):
            info["path"] = img.filename
            info["name"] = Path(img.filename).stem
    else:
        src = path_or_url
        data: bytes | None = None
        if isinstance(src, (bytes, bytearray)):
            data = bytes(src)
        else:
            s = str(src).strip()
            if re.match(r"^https?://", s, re.I):
                info["url"] = s
                stem = Path(re.sub(r"[?#].*$", "", s)).stem or "image"
                info["name"] = re.sub(r"[^\w\-.]+", "_", stem)[:80] or "image"
                data = _download(s, max_bytes, timeout)
            else:
                p = Path(s)
                if not p.is_file():
                    raise FileNotFoundError(f"Image not found: {s}")
                info["path"] = str(p)
                info["name"] = p.stem
        if Path(info["path"] or "").suffix.lower() in (".heic", ".heif") or (data and data[4:12] in (
                b"ftypheic", b"ftypheix", b"ftypmif1", b"ftypmsf1", b"ftyphevc")):
            _try_register_heif()
        try:
            img = Image.open(io.BytesIO(data) if data is not None else info["path"])
            img.load()
        except UnidentifiedImageError as e:
            ext = Path(info["path"] or info["url"] or "").suffix.lower()
            hint = ""
            if ext in (".heic", ".heif") and not _try_register_heif():
                hint = " HEIC/HEIF needs the optional package pillow-heif (pip install pillow-heif)."
            raise ValueError(f"Unsupported or corrupt image format{(' ' + ext) if ext else ''}.{hint} "
                             f"Readable here: {', '.join(e2 for e2 in supported_input_extensions())}") from e

    info["format"] = img.format
    info["mode"] = img.mode
    info["frames"] = int(getattr(img, "n_frames", 1) or 1)
    info["icc_profile"] = img.info.get("icc_profile")
    if info["frames"] > 1:
        try:
            img.seek(0)
        except EOFError:
            pass
    try:
        orient = img.getexif().get(0x0112, 1)
        if orient and orient != 1:
            img = ImageOps.exif_transpose(img)
            info["exif_transposed"] = True
    except Exception as e:  # broken EXIF must not stop the job
        log.warning("EXIF transpose skipped: %s", e)

    mode = img.mode
    alpha: np.ndarray | None = None
    if mode in ("P", "PA"):
        img = img.convert("RGBA" if ("transparency" in img.info or mode == "PA") else "RGB")
        mode = img.mode
    if mode == "1":
        img = img.convert("L")
        mode = "L"
    if mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        info["bit_depth"] = 16 if mode.startswith("I;16") or mode == "I" else 32
        g = _high_bit_to_uint8(np.asarray(img))
        rgb = np.repeat(g[:, :, None], 3, axis=2)
    elif mode in ("LA", "La", "RGBA", "RGBa"):
        if mode in ("La", "RGBa"):  # premultiplied
            img = img.convert("RGBA" if mode == "RGBa" else "LA")
        a8 = np.asarray(img.getchannel("A"))
        alpha = a8.astype(np.float32) / 255.0
        rgb = np.asarray(img.convert("RGB"))
    elif mode == "CMYK":
        rgb = np.asarray(img.convert("RGB"))
    elif mode in ("RGB", "L"):
        rgb = np.asarray(img.convert("RGB")) if mode == "L" else np.asarray(img)
    else:  # YCbCr, LAB, HSV, RGBX, BGR;xx, ...
        has_a = "A" in img.getbands()
        if has_a:
            alpha = np.asarray(img.getchannel("A")).astype(np.float32) / 255.0
        rgb = np.asarray(img.convert("RGB"))
    if info["path"] and info["bit_depth"] == 8 and info["format"] == "PNG":
        # Pillow reads 16-bit RGB(A) PNG as 8-bit (high byte) already; record the source depth (IHDR byte 24).
        try:
            with open(info["path"], "rb") as fh:
                head = fh.read(26)
            if len(head) == 26 and head[12:16] == b"IHDR" and head[24] == 16:
                info["bit_depth"] = 16
        except OSError:
            pass
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    info["has_alpha"] = alpha is not None
    if alpha is not None and float(alpha.min()) >= 1.0:
        alpha = None
    info["width"], info["height"] = rgb.shape[1], rgb.shape[0]
    return rgb, alpha, info


# ----------------------------------------------------------------------------------------------------------
# matte operations
# ----------------------------------------------------------------------------------------------------------
def _fill_holes_np(a: np.ndarray) -> np.ndarray:
    binary = (a > 0.5).astype(np.uint8)
    h, w = binary.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = binary
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2)
    holes = padded[1:-1, 1:-1] == 0
    if holes.any():
        a = a.copy()
        a[holes] = 1.0
    return a


def _remove_specks_np(a: np.ndarray, pct: float) -> np.ndarray:
    support = (a > 0.02).astype(np.uint8)
    n, labels = cv2.connectedComponents(support, connectivity=8, ltype=cv2.CV_32S)
    if n <= 2:
        return a
    mass = np.bincount(labels.ravel(), weights=a.ravel(), minlength=n)
    mass[0] = 0.0
    keep = mass >= mass.max() * (pct / 100.0)
    keep[0] = True  # background pixels keep their (tiny) values
    return a * keep[labels].astype(np.float32)


def apply_matte_ops(alpha: Any, settings: PostSettings | None = None, device: Any = None,
                    source_alpha: Any = None) -> Any:
    """Apply sensitivity, threshold, speck removal, hole filling, offset, feather, invert and the source
    alpha bound, in that order. Returns the same kind as the input (numpy float32 or torch tensor)."""
    s = settings or PostSettings()
    want_tensor = _is_tensor(alpha)
    in_device = alpha.device if want_tensor else None
    a_np_shape = tuple(alpha.shape[-2:]) if (want_tensor or isinstance(alpha, np.ndarray)) else None
    npix = (a_np_shape[0] * a_np_shape[1]) if a_np_shape else 0
    dev = resolve_device(device if device is not None else (str(in_device) if want_tensor else None), npix)
    ops = _ops(dev)
    a = ops.alpha(alpha)
    h, w = a.shape[:2]

    sens = float(min(1.0, max(0.0, s.sensitivity)))
    if abs(sens - 0.5) > 1e-6:
        gamma = 4.0 ** (1.0 - 2.0 * sens)  # 1 at 0.5, 0.25 at 1 (keeps more), 4 at 0 (removes more)
        a = a.clamp(0, 1) ** gamma if ops is not _NP_OPS else np.power(np.clip(a, 0, 1), gamma, dtype=np.float32)
    thr = float(s.threshold or 0.0)
    if 0.0 < thr < 1.0:
        a = (a >= thr).float() if ops is not _NP_OPS else (a >= thr).astype(np.float32)
    if (s.remove_specks and s.remove_specks > 0) or s.fill_holes:
        a_np = ops.numpy(a)
        if s.remove_specks and s.remove_specks > 0:
            a_np = _remove_specks_np(a_np, float(s.remove_specks))
        if s.fill_holes:
            a_np = _fill_holes_np(a_np)
        a = ops.alpha(a_np)
    off = int(s.offset_px or 0)
    if off > 0:
        a = ops.dilate(a, off)
    elif off < 0:
        a = ops.erode(a, -off)
    if s.feather_px and s.feather_px > 0:
        a = ops.gaussian(a, float(s.feather_px))
    if s.invert:
        a = 1.0 - a
    if s.keep_source_alpha and source_alpha is not None:
        sa = ops.alpha(source_alpha, (h, w))
        a = torch.minimum(a, sa) if ops is not _NP_OPS else np.minimum(a, sa)
    a = ops.clip(a, 0.0, 1.0)
    if want_tensor:
        return a.to(in_device) if ops is not _NP_OPS else torch.from_numpy(a).to(in_device)
    out = ops.numpy(a)
    return np.ascontiguousarray(out, dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------
# foreground colour estimation (decontamination)
# ----------------------------------------------------------------------------------------------------------
def _fb_blur_fusion(ops, image, fg, bg, alpha3, r):
    blurred_alpha = ops.box(alpha3, r)
    blurred_fga = ops.box(fg * alpha3, r)
    blurred_fg = blurred_fga / (blurred_alpha + 1e-5)
    blurred_b1a = ops.box(bg * (1.0 - alpha3), r)
    blurred_b = blurred_b1a / ((1.0 - blurred_alpha) + 1e-5)
    out = blurred_fg + alpha3 * (image - alpha3 * blurred_fg - (1.0 - alpha3) * blurred_b)
    return ops.clip(out, 0.0, 1.0), blurred_b


REFINE_ROWS = 1024  # GPU edge refine works in strips of this many rows (plus a halo) on tall pictures


def _refine(ops, image, alpha, radius: int, rows: int | None = None):
    """Two-pass blur-fusion estimator (radius r then 6) on float [0,1] HWC image and HW alpha.

    On the GPU a tall picture goes in horizontal strips with a halo of r + 8 rows (the two passes reach at most
    r / 2 + 4 rows), so the result is the same and the memory follows the strip, not the photo: 6000 x 4000 needed
    4.1 GB at once."""
    r = max(1, int(radius))
    step = int(rows or REFINE_ROWS)
    h = int(image.shape[0])
    halo = r + 8
    if type(ops) is _TorchOps and h > step + 2 * halo:
        out = torch.empty_like(image)
        for y0 in range(0, h, step):
            y1 = min(h, y0 + step)
            a0, a1 = max(0, y0 - halo), min(h, y1 + halo)
            out[y0:y1] = _refine_whole(ops, image[a0:a1], alpha[a0:a1], r)[y0 - a0:y1 - a0]
        return out
    return _refine_whole(ops, image, alpha, r)


def _refine_whole(ops, image, alpha, r: int):
    alpha3 = alpha[..., None]
    if ops is _NP_OPS:
        alpha3 = np.ascontiguousarray(np.repeat(alpha3, 3, axis=2))  # cv2.blur wants matching channels
    elif type(ops) is not _TorchOps:
        alpha3 = alpha3.expand(-1, -1, 3)  # the hybrid CPU ops blur with OpenCV too
    # on the GPU alpha stays one channel (broadcast): its blurs were three identical channels
    fg, blur_b = _fb_blur_fusion(ops, image, image, image, alpha3, r)
    return _fb_blur_fusion(ops, image, fg, blur_b, alpha3, 6)[0]


def refine_foreground(rgb: Any, alpha: Any, radius: int = 90, device: Any = None) -> Any:
    """Estimate the pure foreground colour so edges do not carry the old background (blur-fusion).

    Returns uint8 RGB (numpy), or a float tensor on the input device when ``rgb`` is a torch tensor."""
    want_tensor = _is_tensor(rgb)
    rgb_np = None if want_tensor else as_rgb_uint8(rgb)
    if want_tensor:
        hw = tuple(rgb.shape[-2:]) if (rgb.ndim == 3 and rgb.shape[0] in (3, 4)
                                      and rgb.shape[-1] not in (3, 4)) else tuple(rgb.shape[:2])
    else:
        hw = rgb_np.shape[:2]
    dev = resolve_device(device if device is not None else (str(rgb.device) if want_tensor else None),
                         hw[0] * hw[1])
    ops = _ops(dev)
    img = ops.rgb(rgb if want_tensor else rgb_np)
    a = ops.alpha(alpha, hw)
    fg = _refine(ops, img, a, radius)
    if want_tensor:
        return fg if ops is not _NP_OPS else torch.from_numpy(fg)
    return ops.to_uint8(fg)


# ----------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------
GEOMETRY_ALPHA = 0.2  # alpha that counts as the subject when cropping / centring (compose)


def subject_bbox(alpha: Any, thresh: float = 0.01) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) with exclusive x1/y1 of pixels with alpha > thresh, or None for an empty matte."""
    a = alpha if isinstance(alpha, np.ndarray) and alpha.dtype == np.float32 else as_alpha_float(alpha)
    m = a > thresh
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(m[rows[0]:rows[-1] + 1].any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def canvas_box(bbox: tuple[int, int, int, int] | None, width: int, height: int, crop: bool,
               padding_pct: float = 0.0, square: bool = False) -> tuple[int, int, int, int]:
    """Output canvas in source coordinates (x0, y0, x1, y1), exclusive ends.

    crop: the subject box plus ``padding_pct`` % of its longer side, clamped to the image.
    square: grow the shorter side around the centre to a square; areas outside the image become
    transparent (or the background fill)."""
    if crop and bbox is not None:
        x0, y0, x1, y1 = bbox
        pad = int(round(max(x1 - x0, y1 - y0) * max(0.0, padding_pct) / 100.0))
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(width, x1 + pad), min(height, y1 + pad)
    else:
        x0, y0, x1, y1 = 0, 0, width, height
    if square:
        w, h = x1 - x0, y1 - y0
        side = max(w, h)
        if crop and bbox is not None:
            # centre on the subject itself
            cx2, cy2 = bbox[0] + bbox[2], bbox[1] + bbox[3]
        else:
            cx2, cy2 = x0 + x1, y0 + y1
        x0 = (cx2 - side) // 2
        y0 = (cy2 - side) // 2
        x1, y1 = x0 + side, y0 + side
    return int(x0), int(y0), int(x1), int(y1)


def _take(ops, x, box, mode: str):
    """Region ``box`` of x (H, W[, C]); outside the image: zeros (mode 'zero') or edge pixels ('edge')."""
    h, w = x.shape[:2]
    x0, y0, x1, y1 = box
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return x[y0:y1, x0:x1]
    rows = ops.clip(ops.arange(y0, y1), 0, h - 1)
    cols = ops.clip(ops.arange(x0, x1), 0, w - 1)
    out = ops.index_hw(x, rows, cols)
    if mode == "zero":
        out = out.copy() if ops is _NP_OPS else out.clone()
        iy0, iy1 = max(0, -y0), max(0, min(y1, h) - y0)
        ix0, ix1 = max(0, -x0), max(0, min(x1, w) - x0)
        mask = ops.zeros_like(out[..., 0] if out.ndim == 3 else out)
        mask[iy0:iy1, ix0:ix1] = 1
        out = out * (mask[..., None] if out.ndim == 3 else mask)
    return out


def _shift(ops, x, dx: int, dy: int):
    h, w = x.shape[:2]
    out = ops.zeros_like(x)
    if abs(dx) >= w or abs(dy) >= h:
        return out
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = x[ys, xs]
    return out


def _cover_resize(rgb_u8: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = rgb_u8.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = max(w, int(math.ceil(iw * scale))), max(h, int(math.ceil(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    r = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return np.ascontiguousarray(r[y0:y0 + h, x0:x0 + w])


# ----------------------------------------------------------------------------------------------------------
# compositing
# ----------------------------------------------------------------------------------------------------------
def _compose_arrays(rgb: Any, alpha: Any, s: PostSettings, device: Any, foreground: Any = None):
    """Core of compose(): returns (uint8 HxWx3, uint8 HxW alpha or None for opaque outputs)."""
    rgb_np = None if _is_tensor(rgb) else as_rgb_uint8(rgb)
    if rgb_np is not None:
        h, w = rgb_np.shape[:2]
    else:
        h, w = (rgb.shape[-2:] if rgb.shape[0] in (3, 4) and rgb.shape[-1] not in (3, 4) else rgb.shape[:2])
    dev = resolve_device(device, h * w)
    ops = _ops(dev)
    img = ops.rgb(rgb if rgb_np is None else rgb_np)
    a = ops.alpha(alpha, (h, w))
    bg_mode = (s.background or "transparent").lower()
    bg_color = parse_color(s.bg_color)
    if bg_mode in ("white", "black"):  # old app values
        bg_color, bg_mode = ((255, 255, 255) if bg_mode == "white" else (0, 0, 0)), "color"
    if bg_mode in ("green", "greenscreen"):
        bg_color, bg_mode = (0, 255, 0), "color"
    if bg_mode not in BACKGROUNDS:
        raise ValueError(f"Unknown background {s.background!r}; use one of {BACKGROUNDS}")

    if foreground is not None:
        fg = ops.rgb(foreground)
    elif s.refine_foreground and bg_mode != "original" and s.refine_radius > 0:
        fg = _refine(ops, img, a, s.refine_radius)
    else:
        fg = img

    box = (0, 0, w, h)
    if s.crop_to_subject or s.square_canvas:
        bbox = None
        if s.crop_to_subject:
            an = ops.numpy(a)
            # frame the visible subject: faint alpha that matting models keep (soft floor shadows, haze) would pull
            # the crop and the square's centre far to one side; smoke-like subjects fall back to any alpha
            bbox = subject_bbox(an, GEOMETRY_ALPHA) or subject_bbox(an)
        if s.crop_to_subject and bbox is None:
            log.warning("crop_to_subject: the matte is empty; keeping the full image")
        box = canvas_box(bbox, w, h, s.crop_to_subject, s.crop_padding_pct, s.square_canvas)
    if box != (0, 0, w, h):
        fg = _take(ops, fg, box, "zero")
        a = _take(ops, a, box, "zero")
    ch, cw = box[3] - box[1], box[2] - box[0]
    k = max(ch, cw) / float(SHADOW_REFERENCE_SIDE)

    if bg_mode == "original":
        out = _take(ops, img, box, "edge") if box != (0, 0, w, h) else img
        return ops.to_uint8(out), None

    shadow = None
    if s.shadow and s.shadow_opacity > 0:
        dx, dy = (tuple(s.shadow_offset) + (0, 0))[:2]
        sh = _shift(ops, a, int(round(float(dx) * k)), int(round(float(dy) * k)))
        sh = ops.gaussian(sh, max(0.0, float(s.shadow_blur)) * k / 2.0)
        shadow = ops.clip(sh * float(s.shadow_opacity), 0.0, 1.0)

    if bg_mode == "transparent":
        if shadow is None:
            return ops.to_uint8(fg), ops.to_uint8(a)
        out_a = a + shadow * (1.0 - a)
        out_rgb = fg * (a / (out_a + 1e-6))[..., None]
        return ops.to_uint8(out_rgb), ops.to_uint8(out_a)

    if bg_mode == "color":
        bg = ops.full(ch, cw, bg_color)
    elif bg_mode == "image":
        if not s.bg_image:
            raise ValueError("background='image' needs bg_image (a path or URL)")
        bgi, _, _ = load_image(s.bg_image)
        bg = ops.rgb(_cover_resize(bgi, cw, ch))
    else:  # blur: matte-aware so the subject does not bleed into the blurred background
        src = _take(ops, img, box, "edge") if box != (0, 0, w, h) else img
        sigma = max(0.0, float(s.bg_blur)) * k / 2.0
        inv = 1.0 - a
        num = ops.gaussian(src * inv[..., None], sigma)
        den = ops.gaussian(inv, sigma)
        plain = ops.gaussian(src, sigma)
        wgt = ops.clip(den * 20.0, 0.0, 1.0)[..., None]
        bg = (num / (den[..., None] + 1e-6)) * wgt + plain * (1.0 - wgt)
    if shadow is not None:
        bg = bg * (1.0 - shadow)[..., None]
    a3 = a[..., None]
    out = fg * a3 + bg * (1.0 - a3)
    return ops.to_uint8(out), None


def compose(rgb: Any, alpha: Any, settings: PostSettings | None = None, device: Any = None,
            foreground: Any = None) -> Image.Image:
    """Final picture: RGBA for a transparent background, RGB for colour / image / blur / original.

    ``alpha`` should already be the final matte (see apply_matte_ops). ``foreground`` skips the
    decontamination step when the caller already has the refined colours."""
    s = settings or PostSettings()
    if _is_tensor(rgb):
        hw = tuple(rgb.shape[-2:]) if rgb.shape[0] in (3, 4) and rgb.shape[-1] not in (3, 4) else tuple(rgb.shape[:2])
    else:
        rgb = as_rgb_uint8(rgb)
        hw = rgb.shape[:2]
    dev = resolve_device(device, hw[0] * hw[1])
    if dev.startswith("cuda") and not gpu_has_room(dev, hw[0] * hw[1]):
        log.info("Not enough free GPU memory to finish a %dx%d picture there; using the CPU", hw[1], hw[0])
        dev = "cpu"
        rgb, alpha, foreground = [x.detach().cpu() if _is_tensor(x) else x for x in (rgb, alpha, foreground)]
    try:
        out_rgb, out_a = _compose_arrays(rgb, alpha, s, dev, foreground)
    except Exception as exc:
        if not _cuda_oom(exc):
            raise
        # another job on the same GPU, or a very large photo on a small card: finish this picture on the CPU
        # (same result, slower) instead of stopping the whole batch
        log.warning("GPU out of memory while finishing a picture; finishing it on the CPU")
        torch.cuda.empty_cache()
        cpu = [x.detach().cpu() if _is_tensor(x) else x for x in (rgb, alpha, foreground)]
        out_rgb, out_a = _compose_arrays(cpu[0], cpu[1], s, "cpu", cpu[2])
    if out_a is None:
        return Image.fromarray(out_rgb, "RGB")
    return Image.fromarray(np.dstack([out_rgb, out_a]), "RGBA")


def process_image(rgb: Any, alpha: Any, settings: PostSettings | None = None, device: Any = None,
                  source_alpha: Any = None) -> tuple[np.ndarray, Image.Image]:
    """apply_matte_ops + compose in one call: returns (final alpha float32 HxW, composed PIL image)."""
    s = settings or PostSettings()
    rgb_np = as_rgb_uint8(rgb)
    dev = resolve_device(device, rgb_np.shape[0] * rgb_np.shape[1])
    a = apply_matte_ops(as_alpha_float(alpha, rgb_np.shape[:2]), s, dev, source_alpha)
    return a, compose(rgb_np, a, s, dev)


# ----------------------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------------------
def _checker(h: int, w: int, cell: int = 16) -> np.ndarray:
    yy = (np.arange(h) // cell)[:, None]
    xx = (np.arange(w) // cell)[None, :]
    board = np.where(((yy + xx) & 1) == 0, 0.80, 0.62).astype(np.float32)
    return np.repeat(board[:, :, None], 3, axis=2)


def make_preview(rgb: Any, alpha: Any, mode: str = "checker", max_side: int | None = PREVIEW_MAX_SIDE,
                 cutout: Image.Image | None = None) -> Image.Image:
    """Fast UI preview (RGB PIL): 'checker' cutout over a checkerboard, 'mask', 'overlay' (green = kept,
    red = removed), 'side_by_side' (original | checker). Downscaled to ``max_side`` (None = full size).
    ``cutout`` (an RGBA image from compose) is used for the checker view when given."""
    rgb_np = as_rgb_uint8(rgb)
    h, w = rgb_np.shape[:2]
    a = as_alpha_float(alpha, (h, w))
    cut_rgb = opaque = None
    if cutout is not None and cutout.size == (w, h):
        if cutout.mode == "RGBA":
            arr = np.asarray(cutout)
            cut_rgb, a = arr[..., :3], arr[..., 3].astype(np.float32) / 255.0
        else:  # an opaque background (white, colour, picture, blur) was composed: show it as it is
            opaque = np.asarray(cutout.convert("RGB"))
    if max_side and max(h, w) > max_side:
        sc = max_side / float(max(h, w))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        rgb_np = cv2.resize(rgb_np, (nw, nh), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
        if cut_rgb is not None:
            cut_rgb = cv2.resize(np.ascontiguousarray(cut_rgb), (nw, nh), interpolation=cv2.INTER_AREA)
        if opaque is not None:
            opaque = cv2.resize(np.ascontiguousarray(opaque), (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw
    mode = (mode or "checker").lower()
    if mode == "mask":
        m = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
        return Image.fromarray(np.repeat(m[:, :, None], 3, axis=2), "RGB")
    img = rgb_np.astype(np.float32) / 255.0
    a3 = a[:, :, None]
    if mode == "overlay":
        tint = np.empty_like(img)
        tint[..., 0] = 1.0 - a
        tint[..., 1] = a
        tint[..., 2] = 0.0
        out = img * 0.55 + tint * 0.45
        edge = cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, _CROSS3) > 0
        out[edge] = (1.0, 1.0, 0.0)
        return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    fgf = (cut_rgb.astype(np.float32) / 255.0) if cut_rgb is not None else img
    checker = fgf * a3 + _checker(h, w) * (1.0 - a3)
    checker = (np.clip(checker, 0, 1) * 255 + 0.5).astype(np.uint8)
    if opaque is not None:
        checker = opaque
    if mode == "checker":
        return Image.fromarray(checker, "RGB")
    if mode in ("side_by_side", "side-by-side", "sbs"):
        gap = np.full((h, max(2, w // 200), 3), 255, np.uint8)
        return Image.fromarray(np.hstack([rgb_np, gap, checker]), "RGB")
    raise ValueError(f"Unknown preview mode {mode!r}")


# ----------------------------------------------------------------------------------------------------------
# saving
# ----------------------------------------------------------------------------------------------------------
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def safe_component(s: str, fallback: str = "image") -> str:
    s = _BAD_CHARS.sub("_", str(s)).strip(" .")
    return s[:150] or fallback


def unique_stem(folder: str | os.PathLike, stem: str, suffixes: list[str]) -> str:
    """First of ``stem``, ``stem_0001``, ``stem_0002`` ... for which no ``<stem><suffix>`` exists (the old
    app's duplicate numbering, shared across the cutout / mask / overlay files of one result)."""
    folder = Path(folder)
    cand, n = stem, 0
    while any((folder / f"{cand}{sfx}").exists() for sfx in suffixes):
        n += 1
        cand = f"{stem}_{n:04d}"
    return cand


def _save_pil(img: Image.Image, path: Path, fmt: str, s: PostSettings, overwrite: bool, icc: bytes | None):
    kw: dict[str, Any] = {}
    if icc:
        kw["icc_profile"] = icc
    if fmt == "png":
        kw.update(format="PNG", compress_level=3)
    elif fmt == "webp":
        # lossless; effort 0 measured 0.2 s / 3.2 MB on a 4K cutout vs 4.3 s / 4.9 MB at method 4 (2026-12-05).
        # exact=False lets the encoder clear colours under alpha 0 (invisible), which shrinks the file.
        kw.update(format="WEBP", lossless=True, quality=0, method=0, exact=False)
    elif fmt == "tiff":
        kw.update(format="TIFF", compression="tiff_deflate")
    elif fmt == "jpg":
        kw.update(format="JPEG", quality=int(s.jpg_quality), subsampling=0 if s.jpg_quality >= 90 else 2,
                  optimize=True)
    with open(path, "wb" if overwrite else "xb") as fh:
        img.save(fh, **kw)


def save_outputs(pil_or_arrays: Any, src_name: str, out_dir: str | os.PathLike,
                 settings: PostSettings | None = None, model_tag: str = "model", resolution_tag: str = "original",
                 organize: bool = False, naming: str = "{name}", overwrite: bool = False,
                 info: dict | None = None, warnings_out: list | None = None) -> dict[str, str]:
    """Write the cutout / mask / overlay of one result and return {kind: path}.

    ``pil_or_arrays``: a composed PIL image (cutout only) or a dict with any of ``cutout`` (PIL),
    ``mask`` / ``alpha`` (matte), ``rgb`` (source pixels, used to build a missing overlay), ``overlay`` (PIL).
    ``organize``: write into ``<model_tag>-reso_<resolution_tag>/`` (the old app's subfolder).
    ``naming``: template with ``{name}``, ``{model}``, ``{reso}``. Files never overwrite unless asked;
    duplicates get ``_0001``, ``_0002`` ... JPG cannot hold transparency: a transparent cutout is
    flattened onto ``bg_color`` (white by default) with a warning."""
    s = settings or PostSettings()
    fmt = (s.output_format or "png").lower().lstrip(".")
    fmt = {"jpeg": "jpg", "tif": "tiff"}.get(fmt, fmt)
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"Unknown output format {s.output_format!r}; use one of {OUTPUT_FORMATS}")

    if isinstance(pil_or_arrays, Image.Image):
        parts: dict[str, Any] = {"cutout": pil_or_arrays}
    elif isinstance(pil_or_arrays, dict):
        parts = dict(pil_or_arrays)
    elif isinstance(pil_or_arrays, (tuple, list)) and len(pil_or_arrays) == 2:
        rgb_np, a_np = as_rgb_uint8(pil_or_arrays[0]), as_alpha_float(pil_or_arrays[1])
        parts = {"rgb": rgb_np, "alpha": a_np, "cutout": compose(rgb_np, a_np, s)}
    else:
        raise TypeError("pil_or_arrays must be a PIL image, a dict or an (rgb, alpha) pair")
    matte = parts.get("mask", parts.get("alpha"))
    cutout = parts.get("cutout")
    if matte is None and isinstance(cutout, Image.Image) and cutout.mode == "RGBA":
        matte = cutout.getchannel("A")

    out_dir = Path(out_dir)
    if organize:
        out_dir = out_dir / safe_component(f"{model_tag}-reso_{resolution_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_src = Path(str(src_name)).stem if src_name else "image"
    try:
        base = naming.format(name=stem_src, model=model_tag, reso=resolution_tag)
    except (KeyError, IndexError, ValueError):
        base = stem_src
    base = safe_component(base)

    plan: dict[str, str] = {}
    if s.save_cutout and cutout is not None:
        plan["cutout"] = _EXT[fmt]
    if s.save_mask and matte is not None:
        plan["mask"] = "_mask.png"
    if s.save_overlay and (parts.get("overlay") is not None or (matte is not None and parts.get("rgb") is not None)):
        plan["overlay"] = "_overlay.png"
    if not plan:
        return {}

    stem = base if overwrite else unique_stem(out_dir, base, list(plan.values()))
    icc = (info or {}).get("icc_profile")
    result: dict[str, str] = {}
    for attempt in range(1000):
        try:
            for kind, sfx in plan.items():
                path = out_dir / f"{stem}{sfx}"
                if kind == "cutout":
                    img = cutout if isinstance(cutout, Image.Image) else Image.fromarray(np.asarray(cutout))
                    if fmt == "jpg" and img.mode in ("RGBA", "LA", "PA", "P"):
                        img = img.convert("RGBA")
                        color = parse_color(s.bg_color)
                        msg = (f"JPG cannot store transparency; {path.name} was flattened onto "
                               f"{'#%02X%02X%02X' % color}. Choose PNG, WebP or TIFF to keep the alpha.")
                        warnings.warn(msg, stacklevel=2)
                        log.warning(msg)
                        if warnings_out is not None:
                            warnings_out.append(msg)
                        flat = Image.new("RGB", img.size, color)
                        flat.paste(img, mask=img.getchannel("A"))
                        img = flat
                    elif fmt == "jpg" and img.mode != "RGB":
                        img = img.convert("RGB")
                    _save_pil(img, path, fmt, s, overwrite, icc)
                elif kind == "mask":
                    m = matte if isinstance(matte, Image.Image) else None
                    if m is None:
                        m = Image.fromarray((as_alpha_float(matte) * 255 + 0.5).astype(np.uint8), "L")
                    elif m.mode != "L":
                        m = m.convert("L")
                    _save_pil(m, path, "png", s, overwrite, None)
                else:
                    ov = parts.get("overlay")
                    if ov is None:
                        ov = make_preview(parts["rgb"], matte, "overlay", max_side=None)
                    _save_pil(ov, path, "png", s, overwrite, None)
                result[kind] = str(path)
            return result
        except FileExistsError:  # another worker took the name between the check and the write
            result.clear()
            stem = unique_stem(out_dir, base, list(plan.values()))
    raise RuntimeError(f"Could not find a free file name for {base} in {out_dir}")
