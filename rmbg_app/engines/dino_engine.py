"""Engines for the DINOv3-based picture models: BEN3 (PramaLLC) and BiRefNet-V2 (DIS5K / lite / COD / HRSOD).

Same contract as BiRefNetEngine (drop-in for the runner): ``load(weights, precision)``, ``predict(images, opts,
progress, cancel)`` with a BiRefNetOptions, ``unload()``, ``drop_graphs()``; PIL or uint8 RGB in, float32 alpha
(H, W) in [0, 1] at source size out; ``birefnet_engine.Cancelled`` on cancel.

Precision modes (``precision``):
  int8  INT8 ConvRot ViT linears (comfy_kitchen int8_linear) + half precision elsewhere
  fp16  BEN3's half precision (its upstream default); BiRefNet-V2 overflows in fp16 and runs bf16 instead
  bf16  BiRefNet-V2's half precision (trained and evaluated in bf16); BEN3 is less exact in bf16 and runs fp16
  fp32  full precision (TF32 matmuls on Ampere+)
Half modes keep Linear / Conv weights in half precision and LayerNorm, LayerScale and tokens in float32 under
autocast, so the ViT residual stream stays float32 exactly like the upstream mixed-precision runs.
Weights: the hosted files (native keys, BatchNorm folded, training heads dropped) or the original upstream files
(converted on load).
"""
from __future__ import annotations

import gc
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from . import ben3_arch, birefnet_v2_arch
from . import dinov3_vit as vit
from . import int8_convrot as q8
from .birefnet_engine import BiRefNetOptions, Cancelled, _dequantize_sd

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

__all__ = ["BEN3Engine", "BiRefNetV2Engine", "BiRefNetOptions", "Cancelled", "half_weights"]


def half_weights(model: nn.Module, dt: torch.dtype) -> nn.Module:
    """Linear / Conv weights and biases in dt; everything else (norms, LayerScale, tokens) stays float32."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            m.to(dt)
    return model


_LZ_CACHE: Dict[tuple, tuple] = {}


def _lanczos4_taps(n_in: int, n_out: int, device) -> tuple:
    """OpenCV INTER_LANCZOS4 taps for one axis: source indices (n_out, 8), clamped like OpenCV's border, and the
    normalised sinc(d) * sinc(d / 4) weights (imgproc resize.cpp interpolateLanczos4; no antialiasing on
    downscale, exactly as cv2.resize)."""
    key = (n_in, n_out, str(device))
    hit = _LZ_CACHE.get(key)
    if hit is not None:
        return hit
    fx = (torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5
    sx = torch.floor(fx)
    t = (fx - sx).float()
    d = t[:, None] + 3 - torch.arange(8, dtype=torch.float32)[None, :]
    w = torch.sinc(d) * torch.sinc(d / 4)
    w = w / w.sum(1, keepdim=True)
    exact = t < 1.1920929e-07  # FLT_EPSILON: the source pixel itself
    w[exact] = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.float32)
    idx = (sx.long()[:, None] - 3 + torch.arange(8)[None, :]).clamp_(0, n_in - 1)
    out = (idx.to(device), w.to(device))
    if len(_LZ_CACHE) > 32:
        _LZ_CACHE.clear()
    _LZ_CACHE[key] = out
    return out


def lanczos4_resize(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """cv2.resize(..., INTER_LANCZOS4) of a uint8 image on the GPU: x (3, H, W) float in [0, 255] -> (3, out_h,
    out_w) rounded and clipped to [0, 255] like OpenCV's uint8 output. Horizontal pass first, float32 sums of the 8
    taps (OpenCV uses 11-bit fixed-point coefficients: results differ by at most one grey level here and there)."""
    _, h, w = x.shape
    ix, wx = _lanczos4_taps(w, out_w, x.device)
    t = (x[:, :, ix] * wx).sum(-1)                       # (3, H, out_w)
    iy, wy = _lanczos4_taps(h, out_h, x.device)
    t = (t[:, iy, :] * wy[None, :, :, None]).sum(2)      # (3, out_h, out_w)
    return t.round_().clamp_(0, 255)


def _read(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("state_dict", "model"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


class _DinoMatteEngine:
    NAME = "DINOv3"
    HALF = "fp16"            # half precision the model runs correctly in
    MULTIPLE = 16            # working sizes are multiples of this
    VIT_PREFIX = ""          # module prefix of the ViT (INT8 targets)

    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.log = log
        self.model: Optional[nn.Module] = None
        self.key = None
        self.precision: Optional[str] = None
        self.backbone: Optional[str] = None
        self._graphs: dict = {}

    # ------------------------------------------------------------------ model specifics
    def _convert(self, sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _build(self, sd: Dict[str, torch.Tensor]) -> nn.Module:
        raise NotImplementedError

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # ------------------------------------------------------------------ load / unload
    def resolve_precision(self, precision: str) -> str:
        p = (precision or "auto").lower()
        if p == "auto":
            p = "int8"
        if self.device.type != "cuda":
            if p != "fp32":
                self.log(f"[{self.NAME}] {p} needs a CUDA GPU here; using FP32 on {self.device}")
            return "fp32"
        if p == "int8":
            ok, why = q8.int8_supported(self.device)
            if not ok:
                self.log(f"[{self.NAME}] INT8 unavailable ({why}); using {self.HALF.upper()}")
                p = self.HALF
        if p in ("fp16", "bf16") and p != self.HALF:
            p = self.HALF
        if p == "bf16" and not torch.cuda.is_bf16_supported():
            self.log(f"[{self.NAME}] this GPU has no BF16; using FP32")
            p = "fp32"
        if p == "int8" and self.HALF == "bf16" and not torch.cuda.is_bf16_supported():
            p = "fp32"
        return p

    def load(self, weights: Union[str, Dict[str, str]], precision: str = "int8", attention: str = "sdpa",
             backbone: Optional[str] = None):
        if isinstance(weights, dict):
            weights = weights.get("weights") or weights.get("model") or next(iter(weights.values()))
        precision = self.resolve_precision(precision)
        key = (os.path.abspath(weights), precision)
        if self.key == key and self.model is not None:
            return
        self.unload()
        t0 = time.time()
        sd = self._convert(_read(weights))
        is_int8_file = any(k.endswith(".comfy_quant") for k in sd)
        model = self._build(sd)
        half = DTYPES[self.HALF]
        if is_int8_file and precision == "int8":
            q8.load_quantized(model, sd, compute_dtype=half, strict=True)
        else:
            if is_int8_file:
                sd = _dequantize_sd(sd)
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
            if precision == "int8":
                q8.quantize_model(model.to(self.device), vit.int8_select(self.VIT_PREFIX), compute_dtype=half)
        model = model.to(self.device)
        if precision != "fp32":
            half_weights(model, half)
            q8.set_compute_dtype(model, half)
        model.eval().requires_grad_(False)
        self.model, self.key, self.precision = model, key, precision
        self._graphs = {}
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.log(f"[{self.NAME}] loaded {os.path.basename(weights)} ({self.backbone or ''} {precision}) "
                 f"in {time.time() - t0:.1f}s")

    def unload(self):
        self.model = None
        self.key = None
        self._graphs = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def drop_graphs(self):
        self._graphs = {}

    # ------------------------------------------------------------------ inference
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = None if self.precision == "fp32" else DTYPES[self.HALF]
        with torch.autocast(self.device.type, dtype=dt or torch.float16, enabled=dt is not None):
            return self._logits(x).float()

    def _graph_run(self, x: torch.Tensor) -> torch.Tensor:
        key = tuple(x.shape)
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= 2:  # every graph keeps its own memory pool
                self._graphs.clear()
                torch.cuda.empty_cache()
            static_in = x.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self._forward(static_in)
            entry = (graph, static_in, static_out)
            self._graphs[key] = entry
        graph, static_in, static_out = entry
        static_in.copy_(x)
        graph.replay()
        return static_out

    def working_size(self, w: int, h: int, opts: BiRefNetOptions):
        m = self.MULTIPLE
        if opts.size:
            return max(m, int(opts.size[0]) // m * m), max(m, int(opts.size[1]) // m * m)
        s = min(1.0, opts.max_side / max(w, h))
        return max(m, round(w * s) // m * m), max(m, round(h * s) // m * m)

    RESAMPLE = "bilinear"    # input resize: "bilinear" (antialiased, PIL-like) or "lanczos4" (cv2.resize)

    def _to_tensor(self, img) -> torch.Tensor:
        """(3, H, W) float32 in [0, 255] on the device."""
        arr = np.asarray(img.convert("RGB")) if isinstance(img, Image.Image) else np.asarray(img)[..., :3]
        return torch.from_numpy(np.ascontiguousarray(arr)).to(self.device, non_blocking=True).permute(2, 0, 1).float()

    def _resize_in(self, t: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """(3, H, W) in [0, 255] -> (1, 3, h, w) in [0, 1] with the resampling the model's upstream code uses."""
        if t.shape[-2:] == (h, w):
            return t.div(255).unsqueeze(0)
        if self.RESAMPLE == "lanczos4":
            return lanczos4_resize(t, h, w).div_(255).unsqueeze(0)
        # PIL's antialiased bilinear on uint8 (torchvision Resize upstream), rounded to grey levels like PIL
        t = F.interpolate(t.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        return t.round_().clamp_(0, 255).div_(255)

    @torch.inference_mode()
    def predict(self, images: Sequence[Union[Image.Image, np.ndarray]], opts: BiRefNetOptions,
                progress: Optional[Callable[[str, float], None]] = None, cancel=None) -> List[np.ndarray]:
        if self.model is None:
            raise RuntimeError("model not loaded")
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        sizes = [(im.width, im.height) if isinstance(im, Image.Image) else (im.shape[1], im.shape[0]) for im in images]
        out: List[Optional[np.ndarray]] = [None] * len(images)
        groups: dict = {}
        for i, (w, h) in enumerate(sizes):
            groups.setdefault(self.working_size(w, h, opts), []).append(i)
        done = 0
        bs = max(1, int(opts.batch_size))
        for (w, h), idxs in groups.items():
            for s in range(0, len(idxs), bs):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                chunk = idxs[s:s + bs]
                batch = [self._resize_in(self._to_tensor(images[i]), h, w) for i in chunk]
                x = (torch.cat(batch, 0) - mean) / std
                use_graph = opts.cuda_graphs and opts.size is not None and self.device.type == "cuda"
                if use_graph:
                    if x.shape[0] < bs and len(idxs) > bs:  # pad a short last batch to reuse the graph
                        x = torch.cat([x, x[-1:].expand(bs - x.shape[0], -1, -1, -1)], 0)
                    if progress and tuple(x.shape) not in self._graphs:
                        progress(f"Preparing GPU kernels for {w}x{h} (first run at this size only)", done / len(images))
                    try:
                        pred = self._graph_run(x).sigmoid()
                    except Exception as exc:  # pragma: no cover - driver specific
                        self.log(f"[{self.NAME}] CUDA graph failed ({str(exc)[:120]}); running eagerly")
                        opts.cuda_graphs = False
                        self._graphs = {}
                        pred = self._forward(x).sigmoid()
                else:
                    pred = self._forward(x).sigmoid()
                for j, i in enumerate(chunk):
                    sw, sh = sizes[i]
                    m = pred[j:j + 1]
                    if m.shape[-2:] != (sh, sw):
                        m = F.interpolate(m, size=(sh, sw), mode="bilinear", align_corners=False)
                    out[i] = m[0, 0].clamp(0, 1).cpu().numpy()
                done += len(chunk)
                if progress:
                    progress(f"{done}/{len(images)}", done / len(images))
        return out  # type: ignore[return-value]

    def estimate_bytes_per_image(self, w: int, h: int) -> int:
        """Activation memory per extra image in a batch at working size w x h, eager mode (each CUDA graph adds its
        own pool of about the same size). Measured on an RTX A6000 at 1024x1024 (dev_work/ben3v2, vram/*.json)."""
        per = self.BYTES_PER_PX * (1.5 if self.precision == "fp32" else 1)
        return int(w * h * per)

    BYTES_PER_PX = 1.75e3


class BEN3Engine(_DinoMatteEngine):
    """BEN3 open model: DINOv3 ViT-B/16 + DPT head, three candidate masks, the score head picks one. 1024x1024."""
    NAME = "BEN3"
    HALF = "fp16"
    MULTIPLE = 16
    VIT_PREFIX = "encoder."
    RESAMPLE = "lanczos4"  # upstream: cv2.resize INTER_LANCZOS4 to 1024x1024 (mattes depend on it)
    BYTES_PER_PX = 1.0e3   # fp16: 1.03 GB per extra 1024x1024 image; fp32: 1.58 GB

    def _convert(self, sd):
        return ben3_arch.convert_upstream(sd) if ben3_arch.is_upstream(sd) else sd

    def _build(self, sd):
        self.backbone = "dinov3_vitb16"
        return ben3_arch.BEN3()

    def _logits(self, x):
        return self.model.predict_logits(x)


class BiRefNetV2Engine(_DinoMatteEngine):
    """BiRefNet-V2 (DINOv3-L or S+ backbone) for DIS / COD / HRSOD. Trained at 1024x1024; bf16 or fp32."""
    NAME = "BiRefNet-V2"
    HALF = "bf16"
    MULTIPLE = 32
    VIT_PREFIX = "bb."
    BYTES_PER_PX = 1.75e3  # bf16: 1.75 GB (DINOv3-L) / 1.80 GB (S+ lite) per extra 1024x1024 image; fp32: 2.19 GB

    def _convert(self, sd):
        return birefnet_v2_arch.convert_upstream(sd) if birefnet_v2_arch.is_upstream(sd) else sd

    def _build(self, sd):
        self.backbone = birefnet_v2_arch.detect_backbone(sd)
        return birefnet_v2_arch.BiRefNetV2(birefnet_v2_arch.V2Config(bb=self.backbone))

    def _logits(self, x):
        return self.model(x)
