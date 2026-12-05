"""CorridorKey engine: neural green/blue-screen keyer (unmixed straight foreground + soft alpha).

Inference path follows upstream CorridorKeyModule/inference_engine.py @ 97e55a4 (nikopueringer/CorridorKey):
  sRGB frame [0,1] and linear hint [0,1] -> bilinear (antialiased) resize to the square working size (2048 = the
  trained size; the frame is stretched, aspect is not kept) -> ImageNet normalisation of RGB -> concat hint as the
  4th channel -> GreenFormer -> sigmoid alpha + sigmoid straight sRGB foreground -> bilinear resize back to the
  source size -> despill of the foreground (screen channel, 'average' limit) and auto-despeckle of the alpha.
Precision: fp16 (upstream default), bf16, fp32, int8 (INT8 ConvRot Hiera linears + fp16 rest).
"""
from __future__ import annotations

import gc
import json
import os
import time
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .. import int8_convrot as q8
from . import color, fast_ops
from . import hints as _hints
from .hiera import Reroll, Unroll, resize_pos_embed
from .model import GreenFormer

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "int8": torch.float16}
TRAINED_SIZE = 2048
SOLID_SOURCE = 1.0  # default blend of source pixels into solid areas (see postprocess)
Size = Union[int, Tuple[int, int]]


class Cancelled(Exception):
    pass


def int8_select(name: str, lin: torch.nn.Linear) -> bool:
    return name.startswith("encoder.model.blocks.")


INT8_SCOPES = ("blocks", "all", "wide")


def int8_selector(scope: str = "blocks") -> Callable[[str, torch.nn.Linear], bool]:
    """Which Linears get INT8 ConvRot: 'blocks' = Hiera blocks; 'all' = Hiera blocks + fast-decoder Linears (needs
    fast=True; the 1- / 3-channel classifiers stay half); 'wide' = like 'all' but only in_features >= 256 (skips the
    112 / 224-wide stage 1-2 Linears, whose 16-group rotation costs more than the INT8 GEMM saves)."""
    if scope not in INT8_SCOPES:
        raise ValueError(f"int8_scope must be one of {INT8_SCOPES}, got {scope!r}")

    def sel(name: str, lin: torch.nn.Linear) -> bool:
        ok = name.startswith("encoder.model.blocks.") or (scope != "blocks" and name.startswith("fast.")
                                                           and lin.out_features >= 16)
        return ok and (scope != "wide" or lin.in_features >= 256)
    return sel


def _inductor_cache(cache_dir: Optional[str]) -> str:
    """Persistent Inductor / FX graph cache so only the first run of a shape compiles."""
    d = cache_dir or os.environ.get("RMBG_COMPILE_CACHE") or os.path.join(
        __import__("tempfile").gettempdir(), "rmbg_inductor_cache")
    os.makedirs(d, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = d
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    try:
        import torch._inductor.config as ic

        ic.fx_graph_cache = True
    except Exception:  # pragma: no cover
        pass
    return d


def _wh(size: Size) -> Tuple[int, int]:
    w, h = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    if w % 32 or h % 32 or w < 256 or h < 256:
        raise ValueError(f"working size must be multiples of 32 and >= 256, got {w}x{h}")
    return w, h


def aspect_size(w: int, h: int, long_side: int = TRAINED_SIZE) -> Tuple[int, int]:
    """Aspect-keeping working size (multiples of 32) with the given long side (an alternative to the square)."""
    s = long_side / max(w, h)
    return max(256, round(w * s / 32) * 32), max(256, round(h * s / 32) * 32)


def read_state_dict(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}


def estimate_vram_gb(working: int, precision: str = "fp16", batch: int = 1, cuda_graphs: bool = True) -> float:
    """Peak reserved VRAM (GB, PyTorch caching allocator, CUDA context not included) for a square working size.
    Fitted to RTX 5090 measurements, 768..2048 px (logs/bench_vram_final.jsonl): fp16 / bf16 with CUDA graphs
    6.43 GB at 2048, 4.11 at 1536, 2.67 at 1024; without graphs 5.39 / 3.50 / 1.99; fp32 with graphs 11.54 at 2048."""
    px = (working / 2048.0) ** 2 * max(1, batch)
    if precision == "fp32":
        return 1.6 + 9.9 * px if cuda_graphs else 1.2 + 8.3 * px
    base, act = (1.6, 4.8) if cuda_graphs else (1.1, 4.3)
    return base + act * px - (0.2 if precision == "int8" else 0.0)


class CorridorKeyEngine:
    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        self.log = log
        self.model: Optional[GreenFormer] = None
        self.key_id = None
        self.precision: Optional[str] = None
        self.screen = "green"
        self.size: Optional[Tuple[int, int]] = None
        self._pos_src: Optional[torch.Tensor] = None
        self._graphs: dict = {}
        self._src: list = []
        self.cuda_graphs = True
        self.attention = "sdpa"
        self._fwd = None
        self.compile_cache = None
        self.fused_post = True      # one Triton pass for blend / despill / despeckle multiply / uint8 packing
        self.despeckle_res = 2048   # connected components at <= this long side

    # ------------------------------------------------------------------ load / unload
    def load(self, paths: dict, precision: str = "fp16", screen: str = "green", working_size: Size = TRAINED_SIZE,
             cuda_graphs: bool = True, attention: str = "sdpa", fast: bool = False, int8_scope: str = "blocks",
             compile: bool = False, compile_mode: str = "default", compile_cache_dir: Optional[str] = None):
        """paths={"weights": <safetensors>} (original fp32, our fp16 or our INT8 ConvRot file).

        fast: channels-last decoders + refiner (same math, see GreenFormer.enable_fast).
        int8_scope: 'blocks' | 'all' | 'wide' (int8_selector). compile: torch.compile of the model with a persistent
        Inductor cache (compile_cache_dir, env RMBG_COMPILE_CACHE, else the temp folder)."""
        if screen not in color.SCREEN_CHANNEL:
            raise ValueError(f"screen must be 'green' or 'blue', got {screen!r}")
        weights = paths["weights"]
        req = precision
        if self.device.type != "cuda" and precision in ("int8", "fp16", "bf16"):
            self.log(f"[CorridorKey] {precision} needs a CUDA GPU here; using fp32 on {self.device}")
            precision = "fp32"
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            self.log("[CorridorKey] this GPU has no BF16; using fp16")
            precision = "fp16"
        if precision == "int8":
            ok, why = q8.int8_supported(self.device)
            if not ok:
                self.log(f"[CorridorKey] INT8 unavailable ({why}); using fp16")
                precision = "fp16"
        key = (os.path.abspath(weights), precision, bool(fast), int8_scope if precision == "int8" else "",
               bool(compile), compile_mode)
        self.screen = screen
        self.cuda_graphs = bool(cuda_graphs)
        self.set_attention(attention)
        if self.key_id == key and self.model is not None:
            self.set_working_size(working_size)
            return
        self.unload()
        t0 = time.time()
        sd = read_state_dict(weights)
        is_int8_file = any(k.endswith(".comfy_quant") for k in sd)
        pos = sd["encoder.model.pos_embed"]
        n = pos.shape[1]
        g = int(round(n ** 0.5))
        if g * g != n:
            raise ValueError(f"unexpected pos_embed length {n}")
        with torch.device("meta"):
            model = GreenFormer(img_size=(g * 4, g * 4))
        if is_int8_file and (precision != "int8" or fast):
            sd = _dequantize_sd(sd)
            is_int8_file = False
        dt = DTYPES[precision]
        if is_int8_file:
            sd = {k: (v.to(dt) if v.is_floating_point() and not k.endswith(("weight_scale",)) else v)
                  for k, v in sd.items()}
            q8.load_quantized(model, sd, compute_dtype=dt, strict=True, assign=True)
        else:
            sd = {k: (v.to(dt) if v.is_floating_point() else v) for k, v in sd.items()}
            model.load_state_dict(sd, strict=True, assign=True)
        model = model.to(self.device).eval().requires_grad_(False)
        if fast:
            model.enable_fast()
        if precision == "int8" and not is_int8_file:
            nq = q8.quantize_model(model, int8_selector(int8_scope), compute_dtype=dt)
            self.log(f"[CorridorKey] INT8 ConvRot: {nq} Linears ({int8_scope})")
        if (not fast and self.device.type == "cuda" and model.refiner is not None
                and os.environ.get("RMBG_CK_NHWC", "0") == "1"):
            model.refiner.to(memory_format=torch.channels_last)
            model.refiner.channels_last = True
        self._fwd = model
        if compile and self.device.type == "cuda":
            self.compile_cache = _inductor_cache(compile_cache_dir)
            # CUDA graphs live only in self._graphs (the runner clears it after any unload); Inductor's own graph
            # modes would keep captures elsewhere, so they are mapped to their no-cudagraph variants.
            mode = {"reduce-overhead": "default",
                    "max-autotune": "max-autotune-no-cudagraphs"}.get(compile_mode, compile_mode)
            self._fwd = torch.compile(model, mode=mode, dynamic=False)
        self._pos_src = model.encoder.model.pos_embed.data.detach().clone()
        self._pos_grid = (g, g)
        self.model, self.key_id, self.precision = model, key, precision
        self.size = (g * 4, g * 4)
        self._graphs = {}
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.set_working_size(working_size)
        self.log(f"[CorridorKey] loaded {os.path.basename(weights)} ({screen}, {precision}"
                 f"{'' if precision == req else f', asked {req}'}) in {time.time() - t0:.1f}s")

    def unload(self):
        self.model = None
        self._fwd = None
        self.key_id = None
        self._graphs = {}
        self._pos_src = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_attention(self, mode: str = "sdpa"):
        """'sdpa' (default) or 'sage' (SageAttention for the global-attention stages, if installed)."""
        from . import hiera

        fn = None
        if mode == "sage" and self.device.type == "cuda":
            try:
                from sageattention import sageattn

                def fn(q, k, v):
                    d = q.shape[-1]
                    pad = (-d) % 64
                    if pad:
                        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
                    o = sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=d ** -0.5)
                    return o[..., :d] if pad else o
            except Exception as exc:  # pragma: no cover - optional dependency
                self.log(f"[CorridorKey] SageAttention unavailable ({str(exc)[:100]}); using SDPA")
                mode = "sdpa"
        hiera.GLOBAL_ATTN["fn"] = fn
        if mode != self.attention:
            self._graphs = {}
        self.attention = mode

    def set_working_size(self, size: Size):
        w, h = _wh(size)
        if self.model is None or self.size == (w, h):
            return
        enc = self.model.encoder.model
        tok = (h // 4, w // 4)
        sched = [enc.q_stride] * len(enc.stage_ends[:-1])
        enc.unroll = Unroll((h, w), enc.patch_stride, sched)
        enc.reroll = Reroll((h, w), enc.patch_stride, sched, enc.stage_ends, enc.q_pool)
        enc.tokens_spatial_shape = list(tok)
        enc.pos_embed = torch.nn.Parameter(resize_pos_embed(self._pos_src, self._pos_grid, tok), requires_grad=False)
        self.size = (w, h)
        self._graphs = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ core
    def _graph_run(self, x: torch.Tensor, refiner_scale: float = 1.0):
        key = (tuple(x.shape), x.dtype, refiner_scale, self.attention)  # the scale is baked into the capture
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= 1:
                self._graphs.clear()
                torch.cuda.empty_cache()
            static_in = x.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._fwd(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._fwd(static_in)
            entry = (graph, static_in, out["alpha"], out["fg"])
            self._graphs[key] = entry
        graph, static_in, a, f = entry
        static_in.copy_(x)
        graph.replay()
        return a, f

    def _to_bchw(self, x, channels: int) -> torch.Tensor:
        """uint8/float numpy or tensor (H,W[,C]) -> float32 [1,C,H,W] on the device in [0,1]."""
        t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))
        t = t.to(self.device, non_blocking=True)
        if t.ndim == 2:
            t = t[..., None]
        if t.shape[-1] > channels and channels == 1:
            t = t[..., :1]
        t = t[..., :channels]
        t = t.permute(2, 0, 1)[None]
        return t.float().div_(255.0) if t.dtype == torch.uint8 else t.float()

    @torch.inference_mode()
    def forward_raw(self, rgbs: Sequence, hints: Sequence, working_size: Optional[Size] = None,
                    refiner_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
        """Model outputs at the working size: alpha [B,1,h,w], fg [B,3,h,w] (float32, device), source sizes."""
        if self.model is None:
            raise RuntimeError("model not loaded")
        if working_size is not None:
            self.set_working_size(working_size)
        w, h = self.size
        dt = DTYPES[self.precision]
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        xs, sizes = [], []
        self._src = []
        for rgb, hint in zip(rgbs, hints):
            im = self._to_bchw(rgb, 3)
            m = self._to_bchw(hint, 1)
            sizes.append(tuple(im.shape[-2:]))
            self._src.append(im)
            if m.shape[-2:] != im.shape[-2:]:
                m = F.interpolate(m, size=im.shape[-2:], mode="bilinear", align_corners=False)
            down = im.shape[-2] > h or im.shape[-1] > w
            im = F.interpolate(im, size=(h, w), mode="bilinear", align_corners=False, antialias=down)
            m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False, antialias=down)
            xs.append(torch.cat([(im - mean) / std, m], 1))
        x = torch.cat(xs, 0).to(dt)
        self.model.refiner_scale = float(refiner_scale)
        use_graph = self.cuda_graphs and self.device.type == "cuda"
        if use_graph:
            try:
                a, f = self._graph_run(x, float(refiner_scale))
            except Exception as exc:  # pragma: no cover - driver specific
                self.log(f"[CorridorKey] CUDA graph failed ({str(exc)[:120]}); running eagerly")
                self.cuda_graphs = False
                self._graphs = {}
                use_graph = False
        if not use_graph:
            out = self._fwd(x)
            a, f = out["alpha"], out["fg"]
        return a.float(), f.float(), sizes

    @torch.inference_mode()
    def postprocess(self, alpha: torch.Tensor, fg: torch.Tensor, size: Tuple[int, int], despill: float = 1.0,
                    despeckle: bool = True, despeckle_size: int = 400, src: Optional[torch.Tensor] = None,
                    solid_source: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """[1,1,h,w] alpha + [1,3,h,w] fg at the working size -> source size (H, W), despilled / despeckled.

        ``solid_source`` (0..1, our addition): in solid areas (alpha 0.90 -> 0.99 ramp) blend the predicted
        foreground towards the source pixels, which keeps full-resolution texture there (the network's foreground
        is decoded at 1/4 scale + refiner, so solid textures come out soft); edges keep the unmixed colour."""
        H, W = size
        if alpha.shape[-2:] != (H, W):
            down = alpha.shape[-2] > H or alpha.shape[-1] > W
            alpha = F.interpolate(alpha, size=(H, W), mode="bilinear", align_corners=False, antialias=down)
            fg = F.interpolate(fg, size=(H, W), mode="bilinear", align_corners=False, antialias=down)
        if solid_source > 0 and src is not None:
            w = ((alpha - 0.90) / 0.09).clamp_(0, 1) * float(solid_source)
            fg = torch.lerp(fg, src.to(fg.dtype), w)
        if despill > 0:
            fg = color.despill(fg, despill, color.SCREEN_CHANNEL[self.screen])
        if despeckle and despeckle_size > 0:
            alpha = alpha * self._despeckle_safe(alpha, despeckle_size)
        return alpha.clamp_(0, 1), fg.clamp_(0, 1)

    def _despeckle_safe(self, alpha: torch.Tensor, despeckle_size: int) -> torch.Tensor:
        """Safe-zone mask at the source size: connected components at <= despeckle_res px long side (default 2048);
        area / dilation / blur given in source pixels (upstream 400 / 25 / 5)."""
        H, W = alpha.shape[-2:]
        s = min(1.0, float(self.despeckle_res) / max(H, W))
        a_s = alpha if s >= 1.0 else F.interpolate(alpha, scale_factor=s, mode="area")
        safe = color.despeckle_mask(a_s, despeckle_size * s * s, 25 * s, 5 * s)
        if safe.shape[-2:] != (H, W):
            safe = F.interpolate(safe, size=(H, W), mode="bilinear", align_corners=False)
        return safe

    @torch.inference_mode()
    def _post_fused(self, alpha, fg, size, despill, despeckle, despeckle_size, src, solid_source):
        """Same result as postprocess() + uint8 packing, with one fused Triton pass after the resize."""
        H, W = size
        if alpha.shape[-2:] != (H, W):
            down = alpha.shape[-2] > H or alpha.shape[-1] > W
            af = F.interpolate(torch.cat([alpha, fg], 1), size=(H, W), mode="bilinear", align_corners=False,
                               antialias=down)  # one resize for the 4 channels
            alpha, fg = af[:, 0:1], af[:, 1:4]
        safe = self._despeckle_safe(alpha, despeckle_size) if despeckle and despeckle_size > 0 else None
        return fast_ops.fused_post(fg, alpha, src, safe, solid_source, despill, color.SCREEN_CHANNEL[self.screen])

    # ------------------------------------------------------------------ public API
    def key(self, rgb, hint, working_size: Optional[Size] = None, despill: float = 1.0, despeckle: bool = True,
            despeckle_size: int = 400, refiner_scale: float = 1.0, as_tensors: bool = False,
            cancel=None, solid_source: float = SOLID_SOURCE) -> Tuple[np.ndarray, np.ndarray]:
        """One frame. rgb: uint8 (H,W,3) sRGB (numpy or tensor); hint: float [0,1] or uint8 (H,W) at any size.
        Returns (fg uint8 HxWx3 straight sRGB, alpha float32 HxW) at the source size (tensors on the device when
        ``as_tensors``: fg float [3,H,W] 0..1, alpha [H,W])."""
        return self.key_batch([(rgb, hint)], working_size, despill, despeckle, despeckle_size, refiner_scale,
                              as_tensors, cancel, solid_source)[0]

    def key_batch(self, pairs: Sequence[Tuple], working_size: Optional[Size] = None, despill: float = 1.0,
                  despeckle: bool = True, despeckle_size: int = 400, refiner_scale: float = 1.0,
                  as_tensors: bool = False, cancel=None, solid_source: float = SOLID_SOURCE) -> List[Tuple]:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        a, f, sizes = self.forward_raw([p[0] for p in pairs], [p[1] for p in pairs], working_size, refiner_scale)
        out = []
        with torch.inference_mode():
            for i, size in enumerate(sizes):
                if not as_tensors and self.fused_post and fast_ops.fused_post_available(a):
                    fg8, al = self._post_fused(a[i:i + 1], f[i:i + 1], size, despill, despeckle, despeckle_size,
                                               self._src[i], solid_source)
                    out.append((fg8.cpu().numpy(), al.cpu().numpy()))
                    continue
                al, fg = self.postprocess(a[i:i + 1], f[i:i + 1], size, despill, despeckle, despeckle_size,
                                          self._src[i], solid_source)
                if as_tensors:
                    out.append((fg[0], al[0, 0]))
                else:
                    fg8 = (fg[0] * 255.0 + 0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0)
                    out.append((fg8.cpu().numpy(), al[0, 0].cpu().numpy()))
            self._src = []
        return out

    def key_video(self, frames: Iterable, hints: Iterable, working_size: Optional[Size] = None,
                  despill: float = 1.0, despeckle: bool = True, despeckle_size: int = 400,
                  refiner_scale: float = 1.0, total: Optional[int] = None, cancel=None,
                  progress: Optional[Callable[[str, float], None]] = None,
                  solid_source: float = SOLID_SOURCE, pipeline: bool = True) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Stream (fg, alpha) per frame from frame and hint iterators (bounded memory: at most two frames in flight).

        pipeline (CUDA + fused post): frame i+1's network runs on the GPU while frame i's despeckle connected
        components run on the CPU; outputs are identical to key()."""
        t0 = time.time()
        piped = pipeline and self.device.type == "cuda" and self.fused_post and fast_ops._HAS_TRITON
        pending = None
        n = 0
        for rgb, hint in zip(frames, hints):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if not piped:
                out = self.key(rgb, hint, working_size, despill, despeckle, despeckle_size, refiner_scale,
                               solid_source=solid_source)
            else:
                job = self._submit(rgb, hint, working_size, refiner_scale, despeckle, despeckle_size)
                out = None if pending is None else self._finish(pending, despill, solid_source)
                pending = job
            if out is not None:
                n += 1
                yield out
                self._progress(progress, n, total, t0)
        if pending is not None:
            yield self._finish(pending, despill, solid_source)
            self._progress(progress, n + 1, total, t0)

    @staticmethod
    def _progress(progress, n, total, t0):
        if progress:
            fps = n / max(1e-6, time.time() - t0)
            progress(f"CorridorKey frame {n}{'/' + str(total) if total else ''} ({fps:.1f} fps)",
                     n / total if total else 0.0)

    @torch.inference_mode()
    def _submit(self, rgb, hint, working_size, refiner_scale, despeckle, despeckle_size) -> dict:
        """GPU part of one frame: network, resize to the source size, async copy of the despeckle threshold map."""
        a, f, sizes = self.forward_raw([rgb], [hint], working_size, refiner_scale)
        src, self._src = self._src[0], []
        H, W = sizes[0]
        down = a.shape[-2] > H or a.shape[-1] > W
        af = torch.cat([a, f], 1)
        if af.shape[-2:] != (H, W):
            af = F.interpolate(af, size=(H, W), mode="bilinear", align_corners=False, antialias=down)
        job = {"alpha": af[:, 0:1], "fg": af[:, 1:4], "src": src, "size": (H, W), "host": None}
        if despeckle and despeckle_size > 0:
            s = min(1.0, float(self.despeckle_res) / max(H, W))
            a_s = af[:, 0:1] if s >= 1.0 else F.interpolate(af[:, 0:1], scale_factor=s, mode="area")
            bins = (a_s > 0.5).to(torch.uint8)
            host = torch.empty(bins.shape, dtype=torch.uint8, pin_memory=True)
            host.copy_(bins, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            job.update(host=host, event=ev, scale=s, area=despeckle_size * s * s)
        return job

    @torch.inference_mode()
    def _finish(self, job, despill, solid_source):
        safe = None
        if job["host"] is not None:
            job["event"].synchronize()
            s = job["scale"]
            safe = color.despeckle_from_bins(job["host"].numpy(), job["area"], 25 * s, 5 * s, self.device)
            if safe.shape[-2:] != job["size"]:
                safe = F.interpolate(safe, size=job["size"], mode="bilinear", align_corners=False)
        fg8, al = fast_ops.fused_post(job["fg"], job["alpha"], job["src"], safe, solid_source, despill,
                                      color.SCREEN_CHANNEL[self.screen])
        return fg8.cpu().numpy(), al.cpu().numpy()

    @staticmethod
    def auto_screen(rgb, hint=None) -> Optional[str]:
        return _hints.auto_screen(np.asarray(rgb), None if hint is None else np.asarray(hint))


def _dequantize_sd(sd: dict) -> dict:
    out = dict(sd)
    for key in [k for k in sd if k.endswith(".comfy_quant")]:
        name = key[: -len(".comfy_quant")]
        conf = json.loads(bytes(out.pop(key).tolist()).decode("utf-8"))
        q, s = out[f"{name}.weight"], out.pop(f"{name}.weight_scale")
        out[f"{name}.weight"] = q8.dequantize(q, s, int(conf.get("convrot_groupsize", 256)), torch.float32)
    return out
