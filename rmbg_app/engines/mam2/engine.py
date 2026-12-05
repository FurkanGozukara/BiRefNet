# Own streaming engine; prompt, trimap and matter steps follow github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (mam2/inference.py, sam2/sam2_video_predictor.py).
"""Matting Anything 2 engine: promptable video matting of any object (points, box or mask prompts).

Pipeline per frame: Hiera-L tracker (1024x1024 input, memory of the last 6 frames + object pointers of the last
15 frames + every prompted frame) -> per-object 3-class trimap -> MEMatte ViT-S matter on RGB + trimap at the
matter resolution -> alpha at the source size.

Streaming: frames are consumed one at a time; the tracker keeps at most ``Session.KEEP`` frames of memory per
object, so RAM and VRAM stay flat for any clip length. Prompts on a frame k > 0: frames k..k+15 are tracked
forward first (the backward pass reads their memory, as upstream does), then frames k-1..0 are tracked backward
(re-read in chunks from a re-openable source, or from a disk spool when ``frames`` is a plain iterator), their
alphas are spooled to disk as 16-bit PNGs, emitted in order, and the forward pass continues. Results equal
upstream's ``propagate_in_video`` forward + reverse passes.
"""
from __future__ import annotations

import gc
import os
import queue
import shutil
import tempfile
import threading
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import int8_convrot as q8
from . import convert
from . import mematte as mm
from .mematte import build_matter
from .tracker import MAM2Tracker, Session

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PRECISIONS = ("int8", "bf16", "fp16", "fp32")
ProgressFn = Optional[Callable[[str, float], None]]


class Cancelled(Exception):
    pass


def matter_size(height: int, width: int, max_size: Optional[int]) -> Tuple[int, int]:
    """Matter working size: the source size, or its long edge capped at ``max_size`` (aspect kept, never upscaled)."""
    if max_size is None or max_size <= 0:
        return height, width
    scale = min(1.0, float(max_size) / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


# ----------------------------------------------------------------------------- frame sources

class _FrameSource:
    """Random access over a clip for the tracker.

    ``frames`` is either a callable ``frames(start, end) -> iterator of (index, rgb)`` (end exclusive or None;
    e.g. ``lambda s, e: video.iter_frames(path, s, e)``), which allows cheap re-reads, or a plain iterator /
    iterable of (index, rgb), whose frames before the last prompt are spooled to a temporary folder as raw .npy.
    """

    def __init__(self, frames, spool_dir: Optional[str] = None):
        self.callable = callable(frames) and not hasattr(frames, "__next__")
        self._fn = frames if self.callable else None
        self._it = None if self.callable else iter(frames)
        self._next_live = 0
        self._spool_dir = spool_dir
        self._tmp = None
        self._spooled: Dict[int, str] = {}
        self.ended_at: Optional[int] = None  # number of frames, once the live iterator is exhausted
        self.protect_upto = -1

    def _spool_path(self, idx: int) -> str:
        if self._tmp is None:
            self._tmp = tempfile.mkdtemp(prefix="mam2_frames_", dir=self._spool_dir)
        return os.path.join(self._tmp, f"{idx:07d}.npy")

    def _live_next(self) -> Optional[Tuple[int, np.ndarray]]:
        try:
            idx, rgb = next(self._it)
        except StopIteration:
            self.ended_at = self._next_live
            return None
        idx = int(idx)
        if idx != self._next_live:
            raise ValueError(f"frames must be consecutive from 0 (got {idx}, expected {self._next_live})")
        self._next_live += 1
        return idx, rgb

    def get(self, idx: int) -> np.ndarray:
        """One frame (prompt frames); iterator sources spool everything they skip."""
        if self.callable:
            for i, rgb in self._fn(idx, idx + 1):
                return rgb
            raise IndexError(f"frame {idx} is beyond the end of the clip")
        if idx in self._spooled:
            return np.load(self._spooled[idx])
        while self._next_live <= idx:
            item = self._live_next()
            if item is None:
                raise IndexError(f"frame {idx} is beyond the end of the clip ({self.ended_at} frames)")
            i, rgb = item
            p = self._spool_path(i)
            np.save(p, np.ascontiguousarray(rgb))
            self._spooled[i] = p
            if i == idx:
                return rgb
        raise IndexError(idx)

    def forward(self, start: int) -> Iterator[Tuple[int, np.ndarray]]:
        """Frames start, start+1, ... to the end."""
        if self.callable:
            yield from ((int(i), rgb) for i, rgb in self._fn(start, None))
            return
        idx = start
        while idx in self._spooled or idx < self._next_live:
            if idx not in self._spooled:
                raise RuntimeError(f"frame {idx} was consumed but not spooled")
            yield idx, np.load(self._spooled[idx])
            if idx > self.protect_upto:  # frames <= protect_upto are read again by the backward pass
                self.release(idx)
            idx += 1
        while True:
            item = self._live_next()
            if item is None:
                return
            yield item

    def backward(self, start: int, chunk_bytes: int = 256 << 20) -> Iterator[Tuple[int, np.ndarray]]:
        """Frames start, start-1, ..., 0."""
        if not self.callable:
            for idx in range(start, -1, -1):
                yield idx, np.load(self._spooled[idx])
                self.release(idx)
            return
        end = start + 1
        chunk = None
        while end > 0:
            if chunk is None:  # size the chunk from the first frame
                first = self.get(end - 1)
                chunk = max(1, int(chunk_bytes // max(1, first.nbytes)))
            s = max(0, end - chunk)
            buf = [(int(i), rgb) for i, rgb in self._fn(s, end)]
            for i, rgb in reversed(buf):
                yield i, rgb
            end = s

    def release(self, idx: int):
        p = self._spooled.pop(idx, None)
        if p is not None:
            try:
                os.remove(p)
            except OSError:
                pass

    def close(self):
        self._spooled.clear()
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None


class _AlphaSpool:
    """Holds alphas produced out of order (backward pass) as 16-bit PNGs in a temp folder (written by a thread)."""

    def __init__(self, spool_dir: Optional[str] = None):
        self._dir = tempfile.mkdtemp(prefix="mam2_alpha_", dir=spool_dir)
        self._q: "queue.Queue" = queue.Queue(maxsize=8)
        self._err = None
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        self._keys: Dict[Tuple[int, int], str] = {}

    def _run(self):
        import cv2

        while True:
            item = self._q.get()
            if item is None:
                return
            path, a16 = item
            try:
                if not cv2.imwrite(path, a16, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"could not write {path}")
            except Exception as exc:  # pragma: no cover
                self._err = exc

    def put(self, frame_idx: int, obj_id: int, alpha: np.ndarray):
        if self._err:
            raise self._err
        p = os.path.join(self._dir, f"{frame_idx:07d}_{obj_id}.png")
        a16 = np.clip(np.rint(alpha * 65535.0), 0, 65535).astype(np.uint16)
        self._keys[(frame_idx, obj_id)] = p
        self._q.put((p, a16))

    def flush(self):
        self._q.put(None)
        self._t.join()
        if self._err:
            raise self._err

    def get(self, frame_idx: int, obj_id: int) -> np.ndarray:
        import cv2

        p = self._keys.pop((frame_idx, obj_id))
        a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        try:
            os.remove(p)
        except OSError:
            pass
        return a.astype(np.float32) / 65535.0

    def close(self):
        if self._t.is_alive():
            self._q.put(None)
            self._t.join(timeout=5)
        shutil.rmtree(self._dir, ignore_errors=True)


# ----------------------------------------------------------------------------- engine

class MAM2Engine:
    """Matting Anything 2 (tracker + matter). See module docstring for the streaming design."""

    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        self.log = log
        self.tracker: Optional[MAM2Tracker] = None
        self.matter: Optional[nn.Module] = None
        self.precision: Optional[str] = None
        self.dtype = torch.float32
        self.key = None
        self.tracker_resize = "gpu"   # "gpu" (bicubic antialias, rounded like PIL) or "pil" (upstream-exact)
        self.cuda_graph = True        # replay the image encoder from a captured CUDA graph
        self.fold_bn = True           # fold the matter's BatchNorms into its convs at load time (exact)
        self.channels_last = True     # NHWC layout for the matter's patch embedding and detail-capture convs
        self.int8_matter = False      # precision int8: also quantize the matter (measured slower, so off)
        self.int8_scope = "trunk"     # on-the-fly INT8 from a half file: "trunk" or "wide" (+ memory attention)
        self.sdpa_backend = None      # None (PyTorch's choice) or "cudnn" (cuDNN attention first)
        self._graph = None
        self._mean = None
        self._std = None
        self.compiled = False

    def enable_compile(self, cache_dir: Optional[str] = None, parts=("image_encoder", "memory_attention")):
        """torch.compile (Inductor) of the image encoder (then captured in the CUDA graph) and the memory attention.
        "matter" may be added to ``parts`` but measured 2.5x slower (dynamic shapes from the per-frame token routing). The Inductor / FX graph cache is kept
        in ``cache_dir`` (default $RMBG_COMPILE_CACHE or <temp>/rmbg_inductor_cache) so only the first run compiles.
        CUDA only; call after load()."""
        if self.device.type != "cuda" or self.tracker is None or self.compiled:
            return
        d = cache_dir or os.environ.get("RMBG_COMPILE_CACHE") or os.path.join(tempfile.gettempdir(),
                                                                              "rmbg_inductor_cache")
        os.makedirs(d, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = d
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
        import torch._dynamo
        import torch._inductor.config as ic

        ic.fx_graph_cache = True
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        if "image_encoder" in parts:
            enc = self.tracker.image_encoder
            enc.forward = torch.compile(enc.forward, dynamic=False)
        if "memory_attention" in parts:
            ma = self.tracker.memory_attention
            ma.forward = torch.compile(ma.forward, dynamic=None)
        if "matter" in parts:
            self.matter.forward = torch.compile(self.matter.forward, dynamic=True)
        self._graph = None
        self.compiled = True
        self.log(f"[MAM2] torch.compile enabled for {', '.join(parts)} (cache {d})")

    # ------------------------------------------------------------------ load / unload
    @staticmethod
    def _is_int8(sd: dict) -> bool:
        return any(k.endswith(".comfy_quant") for k in sd)

    def _resolve_precision(self, precision: str) -> str:
        precision = (precision or "bf16").lower()
        if precision == "auto":  # INT8 measured no faster than BF16 here (dev_work/mam2 benchmarks)
            precision = "bf16"
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS} or 'auto'")
        if self.device.type != "cuda":
            if precision != "fp32":
                self.log(f"[MAM2] {precision} needs a CUDA GPU; using fp32 on {self.device}")
            return "fp32"
        if precision == "int8":
            ok, why = q8.int8_supported(self.device)
            if not ok:
                self.log(f"[MAM2] INT8 unavailable ({why}); using half precision")
                precision = "bf16"
        if precision in ("bf16", "int8") and not torch.cuda.is_bf16_supported():
            if precision == "bf16":
                self.log("[MAM2] this GPU has no BF16; using FP16")
                precision = "fp16"
        return precision

    def _build(self, builder, sd: dict, precision: str, select) -> nn.Module:
        is_int8 = self._is_int8(sd)
        dt = self.dtype
        with torch.device("meta"):
            model = builder()
        if builder is build_matter and not self.int8_matter:
            select = _select_none
        if is_int8 and precision == "int8" and select is not _select_none:
            _materialize(model, check=False)  # non-persistent buffers first: load_quantized rejects leftover meta
            q8.load_quantized(model, sd, compute_dtype=dt, strict=True, assign=True)
        else:
            if is_int8:  # INT8 file on a GPU without INT8 kernels: back to dense weights
                sd = _dequantize_sd(sd)
            model.load_state_dict({k: v for k, v in sd.items()}, strict=True, assign=True)
        _materialize(model)
        if builder is build_matter and self.fold_bn:
            mm.fold_batchnorm(model)
        half_names = convert.matmul_param_names(model)
        for name, p in model.named_parameters():
            want = dt if (name in half_names and precision != "fp32") else torch.float32
            p.data = p.data.to(device=self.device, dtype=want)
        for name, b in model.named_buffers():
            if b.dtype == torch.int8 or name.endswith("weight_scale"):
                b.data = b.data.to(self.device)
            elif b.is_floating_point():
                keep = b.dtype if (precision == "int8" and name.endswith(".bias")) else torch.float32
                b.data = b.data.to(device=self.device, dtype=keep)
            else:
                b.data = b.data.to(self.device)
        if precision == "int8" and not is_int8:
            q8.quantize_model(model, select, compute_dtype=dt)
        if precision == "int8":
            q8.set_compute_dtype(model, dt)
        if builder is build_matter and self.channels_last and self.device.type == "cuda":
            model.decoder.to(memory_format=torch.channels_last)
            model.backbone.patch_embed.to(memory_format=torch.channels_last)
            model.channels_last = True
        return model.eval().requires_grad_(False)

    def load(self, paths: Dict[str, str], precision: str = "bf16"):
        """paths: {"main": mam2_main_*.safetensors | mam2_main.pt, "matter": mam2_matter_*.safetensors | .pth}.

        precision: int8 (INT8 ConvRot Hiera-L trunk linears, quantized on load from a half file; BF16 elsewhere), bf16 (upstream default), fp16, fp32,
        auto (= bf16; INT8 is quantized on the fly from a half file and measured no faster). Falls back: no INT8 kernels -> bf16; no BF16 -> fp16; CPU -> fp32.
        """
        precision = self._resolve_precision(precision)
        key = (os.path.abspath(paths["main"]), os.path.abspath(paths["matter"]), precision)
        if self.key == key and self.tracker is not None:
            return
        self.unload()
        t0 = time.time()
        self.precision = precision
        self.dtype = {"int8": torch.bfloat16, "bf16": torch.bfloat16, "fp16": torch.float16,
                      "fp32": torch.float32}[precision]
        if precision == "int8" and not torch.cuda.is_bf16_supported():
            self.dtype = torch.float16
        main_sd = convert.load_any(paths["main"])
        if any(".lora_A." in k or k.startswith("image_encoder.trunk.base_model.") for k in main_sd):
            main_sd = convert.canonical_main_state(main_sd)
        else:
            main_sd = {k.replace("sam_mask_decoder.", "pdd."): v for k, v in main_sd.items()}
        matter_sd = convert.canonical_matter_state(convert.load_any(paths["matter"]))
        self.tracker = self._build(MAM2Tracker, main_sd, precision, convert.main_int8_select_wide
                                   if self.int8_scope == "wide" else convert.main_int8_select)
        self.matter = self._build(build_matter, matter_sd, precision, convert.matter_int8_select)
        del main_sd, matter_sd
        mm._ABS_POS.clear()
        mm._REL_IDX.clear()
        self._mean = torch.tensor(MEAN, device=self.device, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(STD, device=self.device, dtype=torch.float32).view(3, 1, 1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False  # upstream runtime.allow_tf32: false
            torch.backends.cudnn.allow_tf32 = False
        self.key = key
        self.log(f"[MAM2] loaded {os.path.basename(paths['main'])} + {os.path.basename(paths['matter'])} "
                 f"({precision}) in {time.time() - t0:.1f}s")

    def drop_graphs(self):
        """Forget the captured CUDA graph (the image encoder's, kept only in ``_graph``); re-captured on next use."""
        self._graph = None

    def unload(self):
        self.tracker = None
        self.matter = None
        self._graph = None
        self.key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        if self.precision == "fp32" or self.device.type != "cuda":
            ac = torch.autocast("cuda", enabled=False)
        else:
            ac = torch.autocast("cuda", dtype=self.dtype)
        if not self.sdpa_backend:
            return ac
        import contextlib

        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = {"cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                           SDPBackend.MATH]}[self.sdpa_backend]
        stack = contextlib.ExitStack()
        stack.enter_context(ac)
        stack.enter_context(sdpa_kernel(order, set_priority=True))
        return stack

    def _upload(self, rgb) -> torch.Tensor:
        """uint8 RGB (H, W, 3) numpy or tensor -> uint8 [3, H, W] on the device."""
        if isinstance(rgb, torch.Tensor):
            t = rgb
        else:
            t = torch.from_numpy(np.ascontiguousarray(rgb))
            if self.device.type == "cuda":
                t = t.pin_memory()
        if t.dim() == 3 and t.shape[-1] in (3, 4) and t.shape[0] not in (3, 4):
            t = t[..., :3].permute(2, 0, 1)
        return t.to(self.device, non_blocking=True)

    def _tracker_input(self, rgb_np, rgb_dev: torch.Tensor) -> torch.Tensor:
        """[3, 1024, 1024] float32: bicubic-resized RGB /255, ImageNet-normalized (upstream VideoFrames)."""
        size = self.tracker.image_size
        if self.tracker_resize == "pil":
            from PIL import Image

            arr = rgb_np if isinstance(rgb_np, np.ndarray) else rgb_dev.permute(1, 2, 0).cpu().numpy()
            small = np.array(Image.fromarray(np.ascontiguousarray(arr[..., :3])).resize((size, size)))
            u8 = torch.from_numpy(small).to(self.device).permute(2, 0, 1)
        else:
            x = rgb_dev.unsqueeze(0).float()
            if x.shape[-2:] != (size, size):
                x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
            u8 = x.round_().clamp_(0, 255)[0]
        x = u8.double() / 255.0
        return ((x - self._mean.double()) / self._std.double()).float()

    def _forward_image(self, image: torch.Tensor):
        """Image encoder, replayed from a CUDA graph when enabled (fixed 1x3x1024x1024 input)."""
        model = self.tracker
        if not (self.cuda_graph and self.device.type == "cuda"):
            return MAM2Tracker.forward_image(model, image)
        g = self._graph
        if g is None:
            static_in = image.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), self._autocast():
                for _ in range(2):
                    MAM2Tracker.forward_image(model, static_in)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), self._autocast():
                static_out = MAM2Tracker.forward_image(model, static_in)
            g = self._graph = (graph, static_in, static_out)
        graph, static_in, static_out = g
        static_in.copy_(image)
        graph.replay()
        return {"vision_features": static_out["vision_features"],
                "vision_pos_enc": list(static_out["vision_pos_enc"]),
                "backbone_fpn": list(static_out["backbone_fpn"])}

    def _new_session(self, hw, num_frames) -> Session:
        sess = Session(self.tracker, hw, num_frames, self.device)
        engine = self

        def forward_image(img):
            try:
                return engine._forward_image(img)
            except Exception as exc:  # pragma: no cover - driver specific
                engine.log(f"[MAM2] CUDA graph failed ({str(exc)[:120]}); running eagerly")
                engine.cuda_graph = False
                engine._graph = None
                return MAM2Tracker.forward_image(engine.tracker, img)

        sess.model = _ModelView(self.tracker, forward_image)
        return sess

    @staticmethod
    def _trimap_at(trimap: torch.Tensor, video_hw: Tuple[int, int], out_hw: Tuple[int, int]) -> torch.Tensor:
        """Upstream trimap: bilinear 1024 -> video size, argmax, {0, 128, 255}/255, nearest -> matter size.

        Evaluated only at the pixels the nearest resize keeps. Returns [1, 1, h, w] float32."""
        H, W = video_hw
        h, w = out_hw
        dev = trimap.device
        src = trimap[0].float()  # [3, S, S]
        S_h, S_w = src.shape[-2:]

        def axis(n_video, n_out, n_src):
            # float32 scales as in PyTorch's CUDA kernels: (float)in / out
            if n_out == n_video:
                pos = torch.arange(n_out, device=dev, dtype=torch.float32)
            else:  # nearest: floor(dst * in / out)
                scale = torch.tensor(np.float32(n_video) / np.float32(n_out), device=dev)
                pos = torch.clamp(torch.floor(torch.arange(n_out, device=dev, dtype=torch.float32) * scale),
                                  max=n_video - 1)
            if n_video == n_src:
                i0 = pos.long()
                return i0, i0, torch.zeros_like(pos)
            scale = torch.tensor(np.float32(n_src) / np.float32(n_video), device=dev)
            s = torch.clamp(scale * (pos + 0.5) - 0.5, min=0.0)
            i0 = s.long()
            i1 = torch.clamp(i0 + 1, max=n_src - 1)
            return i0, i1, s - i0.float()

        y0, y1, ly = axis(H, h, S_h)
        x0, x1, lx = axis(W, w, S_w)
        hy0, hy1 = (1 - ly)[:, None], ly[:, None]
        wx0, wx1 = (1 - lx)[None, :], lx[None, :]
        r0 = src[:, y0]
        r1 = src[:, y1]
        val = hy0 * (wx0 * r0[:, :, x0] + wx1 * r0[:, :, x1]) + hy1 * (wx0 * r1[:, :, x0] + wx1 * r1[:, :, x1])
        cls = val.argmax(0)
        return (cls * 128).clamp_(max=255).float().div_(255)[None, None]

    def _matte(self, image01: torch.Tensor, norm: torch.Tensor, trimap: torch.Tensor, video_hw, mhw,
               out_hw) -> torch.Tensor:
        tri = self._trimap_at(trimap, video_hw, mhw)
        with self._autocast():
            alpha = self.matter(image01, tri, normalized=norm)
        alpha = alpha.float()
        if not torch.isfinite(alpha).all():
            raise FloatingPointError("non-finite alpha (try bf16 or fp32 precision)")
        if alpha.shape[-2:] != tuple(out_hw):
            alpha = F.interpolate(alpha, size=tuple(out_hw), mode="bilinear", align_corners=False)
        return alpha[0, 0].clamp_(0, 1)

    def _frame_alphas(self, sess: Session, idx: int, rgb, reverse: bool, matter_max_size, objs=None,
                      track: bool = True) -> Dict[int, torch.Tensor]:
        """Track (unless the frame is already current) and matte one frame -> {obj_id: alpha on device}."""
        dev = self._upload(rgb)
        H, W = int(dev.shape[-2]), int(dev.shape[-1])
        if (H, W) != (sess.video_h, sess.video_w):
            raise ValueError(f"frame {idx} is {W}x{H}, the clip is {sess.video_w}x{sess.video_h}")
        with self._autocast():
            sess.put_frame(idx, self._tracker_input(rgb, dev))
            trimaps = sess.track(idx, reverse=reverse)
        if objs is not None:
            trimaps = {k: v for k, v in trimaps.items() if k in objs}
        if not trimaps:
            return {}
        mhw = matter_size(H, W, matter_max_size)
        img = dev.unsqueeze(0).float().div_(255)
        if mhw != (H, W):
            img = F.interpolate(img, size=mhw, mode="bilinear", align_corners=False, antialias=True)
        norm = (img - self.matter.pixel_mean) / self.matter.pixel_std
        return {oid: self._matte(img, norm, tri, (H, W), mhw, (H, W)) for oid, tri in trimaps.items()}

    @staticmethod
    def _check(cancel):
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    @staticmethod
    def _norm_prompts(prompts) -> Dict[int, List[dict]]:
        if isinstance(prompts, dict):
            prompts = [prompts]
        if not prompts:
            raise ValueError("at least one prompt (points, box or mask) is required")
        by_frame: Dict[int, List[dict]] = {}
        seen = set()
        for p in prompts:
            f = int(p.get("frame_index", 0))
            oid = int(p.get("obj_id", p.get("object_id", 1)))
            if f < 0:
                raise ValueError("frame_index must be >= 0")
            has_mask = p.get("mask") is not None
            has_pts = p.get("points") is not None
            has_box = p.get("box") is not None
            if not (has_mask or has_pts or has_box):
                raise ValueError(f"prompt for object {oid} on frame {f} has no points, box or mask")
            if has_mask and (has_pts or has_box):
                raise ValueError("use a mask prompt or points/box for an object, not both")
            if has_pts:
                pts = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
                labels = np.asarray(p.get("labels", [1] * len(pts)), dtype=np.int32).reshape(-1)
                if labels.shape != (len(pts),) or not np.isin(labels, [0, 1]).all():
                    raise ValueError("labels must be N values of 0 (background) or 1 (foreground)")
            if (f, oid) in seen:
                raise ValueError(f"two prompts for object {oid} on frame {f}; merge them into one")
            seen.add((f, oid))
            by_frame.setdefault(f, []).append(dict(p, frame_index=f, obj_id=oid))
        return dict(sorted(by_frame.items()))

    def _add_prompts(self, sess: Session, f: int, items: List[dict]):
        for p in items:
            oid = p["obj_id"]
            if p.get("mask") is not None:
                m = p["mask"]
                m = m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
                if m.shape != (sess.video_h, sess.video_w):
                    raise ValueError(f"mask for object {oid} is {m.shape}, frames are "
                                     f"{(sess.video_h, sess.video_w)}")
                if m.dtype != np.bool_:
                    m = m > (127 if m.dtype == np.uint8 else 0.5)
                sess.add_mask(f, oid, m)
            else:
                pts = p.get("points")
                labels = p.get("labels")
                if pts is not None and labels is None:
                    labels = [1] * len(np.asarray(pts).reshape(-1, 2))
                sess.add_points_or_box(f, oid, points=None if pts is None else np.asarray(pts, np.float32).reshape(-1, 2),
                                       labels=None if labels is None else np.asarray(labels, np.int32).reshape(-1),
                                       box=p.get("box"))

    # ------------------------------------------------------------------ public API
    @torch.inference_mode()
    def track_video(self, frames: Union[Iterable, Callable], prompts: List[dict], matter_max_size: Optional[int] = None,
                    cancel=None, progress: ProgressFn = None, num_frames: Optional[int] = None,
                    output: str = "numpy", spool_dir: Optional[str] = None
                    ) -> Iterator[Tuple[int, Dict[int, Union[np.ndarray, torch.Tensor]]]]:
        """Yield (frame_index, {obj_id: alpha float32 (H, W) in [0, 1]}) for every frame, in frame order.

        frames: iterator of (index, uint8 RGB (H, W, 3)) from 0, or a re-openable ``frames(start, end)`` callable
          (preferred when a prompt is on a frame > 0: frames before it are re-read instead of spooled to disk).
        prompts: [{"frame_index", "obj_id", "points" [[x, y], ...] + "labels" [1|0, ...] | "box" [x0, y0, x1, y1]
          | "mask" (H, W) bool/float/uint8}] in source pixels; points and a box may be combined.
        matter_max_size: long-edge cap of the matter's working size (None = full source resolution).
        num_frames: clip length if known (needed only to reproduce upstream exactly on clips under 16 frames).
        output: "numpy" (CPU float32) or "torch" (device float32 tensors; valid until the next frame is consumed).
        """
        if self.tracker is None:
            raise RuntimeError("model not loaded")
        by_frame = self._norm_prompts(prompts)
        src = _FrameSource(frames, spool_dir)
        if num_frames is None and hasattr(frames, "__len__"):
            num_frames = len(frames)
        spool: Optional[_AlphaSpool] = None
        t_start = time.time()
        done = [0]

        def report(idx):
            done[0] += 1
            if progress:
                frac = done[0] / num_frames if num_frames else 0.0
                fps = done[0] / max(1e-6, time.time() - t_start)
                progress(f"frame {idx + 1}{'/' + str(num_frames) if num_frames else ''} ({fps:.1f} fps)",
                         min(1.0, frac))

        def emit(alphas: Dict[int, torch.Tensor]):
            if output == "torch":
                return alphas
            return {k: v.cpu().numpy() for k, v in alphas.items()}

        try:
            prompt_frames = list(by_frame)
            anchor, last = prompt_frames[0], prompt_frames[-1]
            # ---- phase 0: encode the prompts on their frames
            sess = None
            for f in prompt_frames:
                self._check(cancel)
                rgb = src.get(f)
                if sess is None:
                    n = num_frames
                    if n is None and not src.callable and src.ended_at is not None:
                        n = src.ended_at
                    if n is None:
                        n = self._count_short(src, last)
                    sess = self._new_session(rgb.shape[:2], n)
                    num_frames = num_frames or (n if n < (1 << 30) else None)
                dev = self._upload(rgb)
                with self._autocast():
                    sess.put_frame(f, self._tracker_input(rgb, dev))
                    self._add_prompts(sess, f, by_frame[f])
                    sess.preflight()
            sess.check_ready()
            keep = Session.KEEP
            if progress:
                progress(f"tracking {len(sess.obj_ids)} object(s) from frame {anchor}", 0.0)

            src.protect_upto = anchor
            fwd = src.forward(anchor)
            if anchor > 0:
                # ---- phase 1: frames anchor..anchor+15 forward (their memory feeds the backward pass)
                spool = _AlphaSpool(spool_dir)
                look = []
                for idx, rgb in fwd:
                    self._check(cancel)
                    alphas = self._frame_alphas(sess, idx, rgb, False, matter_max_size)
                    for oid, a in alphas.items():
                        spool.put(idx, oid, a.cpu().numpy())
                    look.append(idx)
                    sess.prune(lambda t, idx=idx: t >= idx - keep + 1 or t < anchor)
                    if idx >= anchor + keep - 1:
                        break
                # ---- phase 2: backward from anchor (anchor itself re-tracked for objects prompted later)
                for idx, rgb in src.backward(anchor):
                    self._check(cancel)
                    objs = None if idx < anchor else set()
                    alphas = self._frame_alphas(sess, idx, rgb, True, matter_max_size, objs=objs)
                    for oid, a in alphas.items():
                        spool.put(idx, oid, a.cpu().numpy())
                    sess.prune(lambda t, idx=idx: t > anchor or t <= idx + keep - 1)
                    report(idx) if idx < anchor else None
                spool.flush()
                sess.prune(lambda t: t > anchor)
                for idx in list(range(anchor)) + look:
                    out = {oid: spool.get(idx, oid) for oid in sess.obj_ids}
                    if output == "torch":
                        out = {k: torch.from_numpy(v).to(self.device) for k, v in out.items()}
                    if idx >= anchor:
                        report(idx)
                    yield idx, out
                    if idx in by_frame:
                        sess.drop_cond_trimaps(idx)
                spool.close()
                spool = None
            # ---- phase 3: forward to the end
            for idx, rgb in fwd:
                self._check(cancel)
                alphas = self._frame_alphas(sess, idx, rgb, False, matter_max_size)
                sess.prune(lambda t, idx=idx: t >= idx - keep + 1)
                if idx in by_frame:
                    sess.drop_cond_trimaps(idx)
                report(idx)
                yield idx, emit(alphas)
        finally:
            if spool is not None:
                spool.close()
            src.close()

    def _count_short(self, src: _FrameSource, last_prompt: int) -> int:
        """Clip length when it is under 16 frames (upstream scales object-pointer positions by it), else 'large'."""
        need = Session.KEEP - 1
        if last_prompt >= need:
            return 1 << 30
        if src.callable:
            n = sum(1 for _ in src._fn(0, need + 1))
            return n if n <= need else 1 << 30
        try:
            src.get(need)
            return 1 << 30
        except IndexError:
            return src.ended_at

    @torch.inference_mode()
    def matte_image(self, rgb: np.ndarray, prompt: Union[dict, List[dict]], matter_max_size: Optional[int] = None,
                    output: str = "numpy"):
        """Single image: alpha float32 (H, W) for one prompt dict, or {obj_id: alpha} for a list of prompts."""
        if self.tracker is None:
            raise RuntimeError("model not loaded")
        single = isinstance(prompt, dict)
        items = [dict(p, frame_index=0) for p in ([prompt] if single else prompt)]
        by_frame = self._norm_prompts(items)
        sess = self._new_session(rgb.shape[:2], 1)
        dev = self._upload(rgb)
        with self._autocast():
            sess.put_frame(0, self._tracker_input(rgb, dev))
            self._add_prompts(sess, 0, by_frame[0])
            sess.preflight()
        sess.check_ready()
        alphas = self._frame_alphas(sess, 0, rgb, False, matter_max_size)
        if output != "torch":
            alphas = {k: v.cpu().numpy() for k, v in alphas.items()}
        return next(iter(alphas.values())) if single else alphas


class _ModelView:
    """The tracker with ``forward_image`` routed through the engine (CUDA graph); everything else delegated."""

    def __init__(self, model: MAM2Tracker, forward_image):
        self._m = model
        self.forward_image = forward_image

    def __getattr__(self, name):
        return getattr(self._m, name)


def _select_none(name: str, lin: nn.Linear) -> bool:
    return False


def _materialize(model: nn.Module, check: bool = True):
    """Recreate tensors that are not in checkpoints (RoPE tables, pixel mean/std) after a meta-device build."""
    from .common import compute_axial_cis
    from .decoder import RoPEAttention

    for m in model.modules():
        if isinstance(m, RoPEAttention):
            m.freqs_cis = compute_axial_cis(dim=m.internal_dim // m.num_heads, end_x=64, end_y=64, theta=10000.0)
        if isinstance(m, mm.LightweightMatter):
            m.pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            m.pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if check and left:
        raise RuntimeError(f"{len(left)} tensors missing from the checkpoint, e.g. {left[:5]}")


def _dequantize_sd(sd: dict) -> dict:
    import json

    out = dict(sd)
    for key in [k for k in sd if k.endswith(".comfy_quant")]:
        name = key[: -len(".comfy_quant")]
        conf = json.loads(bytes(out.pop(key).tolist()).decode("utf-8"))
        q, s = out[f"{name}.weight"], out.pop(f"{name}.weight_scale")
        out[f"{name}.weight"] = q8.dequantize(q, s, int(conf.get("convrot_groupsize", 256)), torch.float32)
    return out
