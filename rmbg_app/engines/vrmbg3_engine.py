"""VRMBG-3.0 (briaai/VRMBG-3.0) video background removal: autoregressive BiRefNet with a 6-channel input.

Model: the vendored BiRefNet architecture (birefnet_arch.build_birefnet("swin_v1_l", in_channels=6)); the upstream
model.py (briaai/VRMBG-3.0 @ 59716e19a6cc97f91311edea190938219c097b76) is the same network, verified equal at
FP32 (dev_work/vrmbg3/REPORT.md). Each frame t:

    alpha_t = sigmoid(model([norm(RGB_t), norm(RGB_{t-1}) * alpha_{t-1}]))

at S x S (1024 by default), zeros for both prior parts on the first frame of a clip. Preprocessing follows the
model card exactly: square bilinear resize without antialiasing (cv2.INTER_LINEAR) rounded to 8 bits, ImageNet
mean/std, prior = the previous frame's normalized RGB times its predicted alpha, both at S x S. The matte goes back
to the source size with bilinear interpolation.

Everything stays on the GPU: the previous frame and alpha live in static buffers, the model step (concat, model,
sigmoid, prior update) replays as one CUDA graph, frames are uploaded from pinned memory on a copy stream, and
``process`` keeps one frame in flight so upload / matte download overlap the next frame's compute.

Precision: int8 (INT8 ConvRot Swin linears + FP16, the default), fp16, bf16, fp32.
"""
from __future__ import annotations

import gc
import os
import time
from typing import Callable, Iterable, Iterator, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import birefnet_arch as arch
from . import int8_convrot as q8
from .birefnet_engine import DTYPES, MEAN, STD, _dequantize_sd, _read_state_dict, int8_select

ProgressFn = Optional[Callable[[str, float], None]]
SIZES = (768, 1024, 1280, 1536)  # tested working sizes (square); any multiple of 32 runs


class Cancelled(Exception):
    pass


def compile_cache_dir() -> str:
    """Persistent torch.compile cache: RMBG_COMPILE_CACHE, else <app>/temp/torch_compile_cache."""
    d = os.environ.get("RMBG_COMPILE_CACHE")
    if not d:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "temp",
                         "torch_compile_cache")
    return d


def enable_compile_cache() -> str:
    """Point Inductor's (and Triton's) on-disk caches at compile_cache_dir() unless the user set them, and keep the
    FX graph / AOTAutograd caches on, so only the first run of a working size compiles."""
    d = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or compile_cache_dir()
    os.makedirs(d, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", d)
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(d, "triton"))
    try:
        import torch._inductor.config as ic

        ic.fx_graph_cache = True
        if hasattr(ic, "autotune_local_cache"):
            ic.autotune_local_cache = True
        import torch._functorch.config as fc

        if hasattr(fc, "enable_autograd_cache"):
            fc.enable_autograd_cache = True
    except Exception:  # pragma: no cover
        pass
    return d


# ----------------------------------------------------------------------------------------------------------
# scene cuts
# ----------------------------------------------------------------------------------------------------------
class SceneCutDetector:
    """Cheap hard-cut detector on the CPU (about 0.1-0.3 ms per frame, no GPU sync).

    Each frame is subsampled to about ``width`` px wide (strided view, no full-size copy), converted to luma and
    compared with the previous frame by two numbers: the total-variation distance of 32-bin luma histograms
    (0 = same distribution, 1 = disjoint) and the mean absolute luma difference of a 16x9 block-average thumbnail
    (0-1). A cut needs ``hist >= hist_threshold`` and ``diff >= diff_threshold``: fast motion moves pixels but
    keeps the histogram, a cut between two similar-looking shots still changes the thumbnail. Measured on 7 clips
    (2,998 consecutive pairs: hist <= 0.029, diff <= 0.018) and 38 cuts built between different clips (hist >=
    0.154, diff >= 0.123): the defaults sit about 2.5x from both sides (dev_work/vrmbg3/REPORT.md).
    Dark film footage changes the thumbnail little at a cut (two cuts of a night scene: hist 0.23 / 0.25, diff
    0.048 / 0.045), so a strong histogram change also counts with a smaller difference: ``hist >= strong_hist`` and
    ``diff >= strong_diff``. No single-shot clip measured on 2026-12-06 (13 clips, real-time motion, a dog running
    at the lens) went above hist 0.09.
    """

    def __init__(self, hist_threshold: float = 0.08, diff_threshold: float = 0.05, width: int = 256,
                 bins: int = 32, strong_hist: float = 0.18, strong_diff: float = 0.03):
        self.hist_threshold = float(hist_threshold)
        self.diff_threshold = float(diff_threshold)
        self.strong_hist = float(strong_hist)
        self.strong_diff = float(strong_diff)
        self.width = int(width)
        self.bins = int(bins)
        self.reset()

    def reset(self):
        self._prev = None
        self.last = (0.0, 0.0)

    def _features(self, rgb):
        if isinstance(rgb, torch.Tensor):
            rgb = rgb.detach().cpu().numpy()
        h, w = rgb.shape[:2]
        step = max(1, w // self.width)
        sub = rgb[::step, ::step, :3].astype(np.float32)
        luma = sub[..., 0] * 0.299 + sub[..., 1] * 0.587 + sub[..., 2] * 0.114
        hist = np.bincount(np.minimum((luma * (self.bins / 256.0)).astype(np.int32), self.bins - 1).ravel(),
                           minlength=self.bins).astype(np.float64)
        hist /= max(1.0, hist.sum())
        lh, lw = luma.shape
        bh, bw = max(1, lh // 9), max(1, lw // 16)
        thumb = luma[: bh * 9, : bw * 16].reshape(9, bh, 16, bw).mean(axis=(1, 3)) / 255.0
        return hist, thumb

    def scores(self, rgb) -> tuple:
        """(histogram distance, thumbnail difference) to the previous frame; (0, 0) for the first frame."""
        hist, thumb = self._features(rgb)
        prev, self._prev = self._prev, (hist, thumb)
        if prev is None:
            self.last = (0.0, 0.0)
        else:
            self.last = (float(0.5 * np.abs(hist - prev[0]).sum()), float(np.abs(thumb - prev[1]).mean()))
        return self.last

    def __call__(self, rgb) -> bool:
        """True when ``rgb`` starts a new shot (never for the first frame)."""
        hd, dd = self.scores(rgb)
        return (hd >= self.hist_threshold and dd >= self.diff_threshold) or \
            (hd >= self.strong_hist and dd >= self.strong_diff)


def detect_scene_cut(prev_rgb: np.ndarray, rgb: np.ndarray, hist_threshold: float = 0.08,
                     diff_threshold: float = 0.05) -> bool:
    """Stateless helper: True when ``rgb`` is a hard cut from ``prev_rgb``."""
    d = SceneCutDetector(hist_threshold, diff_threshold)
    d.scores(prev_rgb)
    return d(rgb)


# ----------------------------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------------------------
class VRMBG3Engine:
    """Streaming VRMBG-3.0 matting. Frames: numpy uint8 RGB (H, W, 3) or a CUDA uint8 tensor (H, W, 3).
    Mattes: numpy float32 (H, W) in [0, 1] at the source size, or a CUDA float32 tensor with ``as_tensor=True``
    (valid on the current stream; no host copy)."""

    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.log = log
        self.model = None
        self.key = None
        self.precision = None
        self.size = 1024
        self.cuda_graphs = True
        # card: cv2.resize INTER_LINEAR on the CPU (bit-exact model card); gpu: bilinear on the GPU (within 1/255
        # of cv2); antialias: antialiased GPU resize (not what the model saw in the card)
        self.resize_mode = "card"
        self.scene_cuts: list = []
        self._dt = torch.float16
        self._state = None  # dict: cur, prev, pa, out (static, S x S)
        self._graph = None
        self._io = {}  # per source shape: pinned in/out ring and device frame buffers
        self._copy_stream = None
        self._slot = 0
        self.channels_last = False
        self.int8_autotune = False
        self.autotune_info = {}

    # ------------------------------------------------------------------ load / unload
    def load(self, paths, precision: str = "int8", size: int = 1024, cuda_graphs: bool = True,
             attention: str = "sdpa", cudnn_benchmark: bool = False, compile: bool = False,
             channels_last: bool = False, int8_autotune: bool = True):
        """paths: {"weights": file} (hosted vrmbg3_fp16 / vrmbg3_int8_convrot or the original model.safetensors);
        a str is accepted too. precision: int8 | fp16 | bf16 | fp32 (falls back to fp16 / fp32 when unsupported).
        cudnn_benchmark: cuDNN algorithm search on the first frame. Off by default: measured no faster here, and its
        first-frame workspace search peaked at 5.2 GB at 1024 (1.7 GB without; dev_work/vrmbg3/REPORT.md).
        compile: torch.compile (inductor) under the CUDA graph: about 1.3x faster model step, but the first frame at
        each working size compiles for about 2-2.5 minutes (CUDA only). Compiled kernels are kept in a persistent
        cache (compile_cache_dir()), so a later process re-uses them.
        channels_last: NHWC activations for the convolutions (cuDNN's native layout; saves the layout conversions).
        int8_autotune: INT8 only; per layer shape at the working size, keep the INT8 kernel or use the INT8 weights
        dequantized to FP16, whichever is faster here (int8_convrot.autotune_int8_layers; once per size)."""
        self.cudnn_benchmark = cudnn_benchmark
        weights = paths["weights"] if isinstance(paths, dict) else str(paths)
        arch.set_attention_mode(attention)
        arch.DCN["impl"] = "triton" if self.device.type == "cuda" and os.environ.get("RMBG_DCN", "triton") == "triton" else "torchvision"
        precision = self._resolve_precision(precision)
        key = (os.path.abspath(weights), precision, bool(compile), bool(channels_last), bool(int8_autotune))
        self.cuda_graphs = bool(cuda_graphs) and self.device.type == "cuda"
        if self.key == key and self.model is not None:
            self.set_size(size)
            return
        self.unload()
        t0 = time.time()
        sd = _read_state_dict(weights)
        is_int8_file = any(k.endswith(".comfy_quant") for k in sd)
        model = arch.build_birefnet("swin_v1_l", in_channels=6)
        dt = DTYPES[precision]
        if is_int8_file:
            if precision != "int8":
                model.load_state_dict({k: v.float() if v.is_floating_point() else v
                                       for k, v in _dequantize_sd(sd).items()})
            else:
                q8.load_quantized(model, sd, compute_dtype=torch.float16, strict=True)
        else:
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            if precision == "int8":
                q8.quantize_model(model.to(self.device), int8_select, compute_dtype=torch.float16)
        del sd
        model = model.to(self.device)
        if precision != "fp32":
            for p in model.parameters():
                p.data = p.data.to(dt)
            for n, b in model.named_buffers():
                if b.is_floating_point() and not n.endswith("weight_scale"):
                    b.data = b.data.to(dt)
            q8.set_compute_dtype(model, dt)
        model.eval().requires_grad_(False)
        self.channels_last = bool(channels_last) and self.device.type == "cuda"
        self.int8_autotune = bool(int8_autotune) and precision == "int8" and self.device.type == "cuda"
        self.autotune_info = {}
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)
        if compile and self.device.type == "cuda":
            enable_compile_cache()
            model = torch.compile(model, mode="default", dynamic=False)
        self.model, self.key, self.precision, self._dt = model, key, precision, dt
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = bool(self.cudnn_benchmark)  # global flag: set again by each load
            self._copy_stream = torch.cuda.Stream(self.device)
        self.size = 0
        self.set_size(size)
        self.log(f"[VRMBG-3.0] loaded {os.path.basename(weights)} ({precision}, {self.size}px) in {time.time() - t0:.1f}s")

    def _resolve_precision(self, precision: str) -> str:
        precision = (precision or "int8").lower()
        if precision not in DTYPES:
            raise ValueError(f"unknown precision {precision}")
        if self.device.type != "cuda":
            if precision != "fp32":
                self.log(f"[VRMBG-3.0] {precision} needs a CUDA GPU; using FP32 on {self.device}")
            return "fp32"
        if precision == "int8":
            ok, why = q8.int8_supported(self.device)
            if not ok:
                self.log(f"[VRMBG-3.0] INT8 unavailable ({why}); using FP16")
                return "fp16"
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            self.log("[VRMBG-3.0] this GPU has no BF16; using FP16")
            return "fp16"
        return precision

    def set_size(self, size: int):
        """Working size (square, multiple of 32). Changing it drops the graph and the temporal state."""
        size = max(256, int(size) // 32 * 32)
        if size == self.size and self._state is not None:
            return
        self.size = size
        self._graph = None
        self._state = None
        self._io = {}
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def unload(self):
        self.model = None
        self.key = None
        self._graph = None
        self._state = None
        self._io = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ state
    def _ensure_state(self):
        if self._state is None:
            s, dt, dev = self.size, self._dt, self.device
            self._state = {
                "cur": torch.zeros(1, 3, s, s, device=dev, dtype=dt),
                "prev": torch.zeros(1, 3, s, s, device=dev, dtype=dt),
                "pa": torch.zeros(1, 1, s, s, device=dev, dtype=dt),
                "out": torch.zeros(1, 1, s, s, device=dev, dtype=torch.float32),
            }
            self._mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
            self._istd = 1.0 / torch.tensor(STD, device=dev).view(1, 3, 1, 1)
        return self._state

    @torch.inference_mode()
    def reset(self):
        """Start a new clip / shot: the next frame gets the zero prior (like the first frame of a video)."""
        st = self._state
        if st is not None:
            st["prev"].zero_()
            st["pa"].zero_()

    def _core(self):
        st = self._state
        x = torch.cat([st["cur"], st["prev"] * st["pa"]], 1)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        a = self.model(x)[-1].float().sigmoid()
        st["out"].copy_(a)
        st["prev"].copy_(st["cur"])
        st["pa"].copy_(a)

    def drop_graphs(self):
        """Forget the captured CUDA graph; it is captured again on the next frame."""
        self._graph = None

    def _autotune(self):
        """INT8 layer choice at the current size (first frame of a size, before graph capture); state kept."""
        if not self.int8_autotune:
            return
        if self.size in self.autotune_info:
            q8.set_int8_layer_modes(getattr(self.model, "_orig_mod", self.model), self.autotune_info[self.size]["modes"])
            return
        st = self._state
        snap = {k: v.clone() for k, v in st.items()}
        model = getattr(self.model, "_orig_mod", self.model)
        orig = self.model
        try:
            self.model = model  # eager model for the shape probe (no compile here)
            self.autotune_info[self.size] = q8.autotune_int8_layers(model, self._core, log=self.log)
        finally:
            self.model = orig
            for k, v in snap.items():
                st[k].copy_(v)

    def _run_core(self):
        self._autotune()
        if not self.cuda_graphs or arch.DCN["impl"] != "triton":
            self._core()
            return
        if self._graph is None:
            st = self._state
            snap = {k: v.clone() for k, v in st.items()}
            try:
                stream = torch.cuda.Stream(self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._core()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._core()
                self._graph = graph
            except Exception as exc:  # pragma: no cover - driver specific
                self.log(f"[VRMBG-3.0] CUDA graph capture failed ({str(exc)[:120]}); running eagerly")
                self.cuda_graphs = False
                self._graph = None
            for k, v in snap.items():
                st[k].copy_(v)
            if self._graph is None:
                self._core()
                return
        self._graph.replay()

    # ------------------------------------------------------------------ per-frame pipeline
    def _ring(self, kind: str, shape: tuple, dtype):
        """Two pinned host buffers + device twins per input shape, reused frame after frame."""
        key = (kind, shape)
        io = self._io.get(key)
        if io is None:
            if sum(1 for k in self._io if k[0] == kind) >= 2:
                for k in [k for k in self._io if k[0] == kind]:
                    del self._io[k]
            pin = self.device.type == "cuda"
            io = {"pin": [torch.empty(shape, dtype=dtype, pin_memory=pin) for _ in range(2)],
                  "dev": [torch.empty(shape, dtype=dtype, device=self.device) for _ in range(2)],
                  "up_ev": [None, None], "used_ev": [None, None]}
            self._io[key] = io
        return io

    @staticmethod
    def _as_uint8_rgb(rgb) -> np.ndarray:
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"expected an RGB frame (H, W, 3), got {arr.shape}")
        if arr.shape[2] != 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    def _upload(self, arr: np.ndarray, slot: int):
        """Host uint8 (h, w, 3) -> device, through a pinned buffer on the copy stream. Returns (tensor, ring)."""
        if self.device.type != "cuda":
            return torch.from_numpy(np.ascontiguousarray(arr)), None
        io = self._ring("in", tuple(arr.shape), torch.uint8)
        if io["up_ev"][slot] is not None:
            io["up_ev"][slot].synchronize()  # the H2D of two frames ago has finished reading this pinned buffer
        io["pin"][slot].numpy()[...] = arr
        cs = self._copy_stream
        with torch.cuda.stream(cs):
            if io["used_ev"][slot] is not None:
                cs.wait_event(io["used_ev"][slot])  # preprocessing of two frames ago is done with dev[slot]
            io["dev"][slot].copy_(io["pin"][slot], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(cs)
        io["up_ev"][slot] = ev
        torch.cuda.current_stream().wait_event(ev)
        return io["dev"][slot], io

    def _preprocess(self, src: torch.Tensor) -> None:
        """uint8 (H, W, 3) on the device -> normalized (1, 3, S, S) into the static ``cur`` buffer. A source that
        is already S x S (CPU cv2 resize) is only normalized."""
        st = self._ensure_state()
        s = self.size
        x = src.permute(2, 0, 1).unsqueeze(0).float()
        if x.shape[-2:] != (s, s):
            aa = self.resize_mode == "antialias"
            # "gpu": bilinear with half-pixel centres rounded to 8 bit = cv2.INTER_LINEAR within 1/255
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False, antialias=aa).round_()
        st["cur"].copy_((x * (1.0 / 255.0) - self._mean) * self._istd)

    def _postprocess(self, h: int, w: int) -> torch.Tensor:
        a = self._state["out"]
        if a.shape[-2:] != (h, w):
            a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
        return a[0, 0].clamp(0.0, 1.0)

    @torch.inference_mode()
    def _launch(self, rgb, as_tensor: bool):
        """Queue one frame on the GPU; returns a handle for _finish (no host sync here)."""
        if self.model is None:
            raise RuntimeError("model not loaded")
        self._ensure_state()
        slot = self._slot
        self._slot ^= 1
        ring = None
        if isinstance(rgb, torch.Tensor) and rgb.device.type == self.device.type:
            src = rgb[..., :3]
            src = src if src.dtype == torch.uint8 else src.clamp(0, 255).to(torch.uint8)
            h, w = int(src.shape[0]), int(src.shape[1])
        else:
            arr = self._as_uint8_rgb(rgb)
            h, w = arr.shape[:2]
            if self.resize_mode == "card" and (h, w) != (self.size, self.size):
                # model card preprocessing, bit for bit: cv2.resize INTER_LINEAR on the 8-bit frame (CPU, ~1 ms
                # for 4K; also uploads S x S x 3 bytes instead of the whole frame)
                arr = cv2.resize(arr, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            src, ring = self._upload(arr, slot)
        self._preprocess(src)
        if ring is not None:
            ev = torch.cuda.Event()
            ev.record()
            ring["used_ev"][slot] = ev
        self._run_core()
        alpha = self._postprocess(h, w)
        if as_tensor or self.device.type != "cuda":
            return ("t", alpha)
        # A fresh pinned block per frame (torch's caching host allocator makes this ~0.05 ms): the returned numpy
        # array owns it, so no extra host copy (35 MB at 4K) and consumers may keep frames queued.
        out = torch.empty((h, w), dtype=torch.float32, pin_memory=True)
        out.copy_(alpha, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return ("p", out, ev)

    @staticmethod
    def _finish(handle):
        if handle[0] == "t":
            a = handle[1]
            return a if a.is_cuda else a.numpy().astype(np.float32, copy=True)
        _, out, ev = handle
        ev.synchronize()
        return out.numpy()

    # ------------------------------------------------------------------ public API
    def step(self, rgb, as_tensor: bool = False):
        """One video frame -> its matte (uses and updates the temporal state)."""
        return self._finish(self._launch(rgb, as_tensor))

    def process(self, frames: Iterable, cancel=None, progress: ProgressFn = None, total: Optional[int] = None,
                scene_cut="auto", as_tensor: bool = False, reset: bool = True) -> Iterator:
        """Stream mattes for ``frames`` (an iterator of RGB frames), one per frame, in order.

        One frame stays in flight, so frame t+1 is uploaded and computed while frame t's matte is copied back.
        scene_cut: "auto" (SceneCutDetector with default thresholds), a SceneCutDetector, or None/False. Cut frame
        indices are collected in ``self.scene_cuts``. cancel: threading.Event checked before every frame."""
        if reset:
            self.reset()
        det = SceneCutDetector() if scene_cut == "auto" else (scene_cut or None)
        if det is not None:
            det.reset()
        self.scene_cuts = []
        pending = None
        n = 0
        t0 = time.time()
        for i, rgb in enumerate(frames):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if det is not None and det(rgb) and i > 0:
                self.reset()
                self.scene_cuts.append(i)
            handle = self._launch(rgb, as_tensor)
            if pending is not None:
                yield self._finish(pending)
                n += 1
                if progress is not None:
                    fps = n / max(1e-6, time.time() - t0)
                    progress(f"frame {n}" + (f"/{total}" if total else "") + f" ({fps:.1f} fps)",
                             (n / total) if total else 0.0)
            pending = handle
        if pending is not None:
            yield self._finish(pending)
            n += 1
            if progress is not None:
                progress(f"frame {n}" + (f"/{total}" if total else ""), 1.0)

    @torch.inference_mode()
    def predict_image(self, rgb, passes: int = 1, as_tensor: bool = False):
        """Still image: zero prior (like a clip's first frame). passes=2 runs the image again with its own first
        matte as the prior. The video state is kept unchanged."""
        if self.model is None:
            raise RuntimeError("model not loaded")
        st = self._ensure_state()
        keep = (st["prev"].clone(), st["pa"].clone())
        try:
            self.reset()
            res = None
            for _ in range(max(1, int(passes))):
                res = self._finish(self._launch(rgb, as_tensor))
            return res
        finally:
            st["prev"].copy_(keep[0])
            st["pa"].copy_(keep[1])

    # torch peak reserved GB (weights + graph pool + buffers, CUDA context not included), RTX 5090, CUDA graphs on,
    # cudnn_benchmark off, 4K source; dev_work/vrmbg3/logs/bench_int8_fp16_bf16_fp32.json
    PEAK_RESERVED_GB = {
        "int8": {768: 1.96, 1024: 3.04, 1280: 4.45, 1536: 6.12},
        "fp16": {768: 2.34, 1024: 3.42, 1280: 4.84, 1536: 6.54},
        "bf16": {768: 2.50, 1024: 3.54, 1280: 4.94, 1536: 6.71},
        "fp32": {768: 3.87, 1024: 5.60, 1280: 7.79, 1536: 10.17},
    }

    @classmethod
    def peak_vram_estimate_gb(cls, precision: str = "int8", size: int = 1024) -> float:
        """Measured torch peak reserved memory, interpolated over the working-size area (CUDA context excluded)."""
        tab = cls.PEAK_RESERVED_GB.get(precision, cls.PEAK_RESERVED_GB["fp16"])
        ks = sorted(tab)
        s = int(size)
        lo = max([k for k in ks if k <= s], default=ks[0])
        hi = min([k for k in ks if k >= s], default=ks[-1])
        if lo == hi:
            return tab[lo] * (s * s) / (lo * lo) if s > ks[-1] or s < ks[0] else tab[lo]
        f = (s * s - lo * lo) / (hi * hi - lo * lo)
        return tab[lo] + f * (tab[hi] - tab[lo])
