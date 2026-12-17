# Vendored from facebookresearch/sam3 sam3/model/{video_tracking_multiplex_demo.py,sam3_multiplex_tracking.py,sam3_image_processor.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference flow, re-implemented for bounded streaming)
"""SAM 3.1 engine: open-vocabulary detector (text / exemplar box prompts), interactive clicks / boxes, and the
multiplex memory tracker for videos.

Model code is vendored from facebookresearch/sam3 (see the headers of the sibling modules); this file is our own
orchestration around it.

Public API (see REPORT.md in dev_work/sam3 for details):

    eng = SAM3Engine(device="cuda", log=print)
    eng.load({"model": ".../sam3.1_multiplex_bf16.safetensors", "tokenizer": ".../tokenizer.json"}, precision="bf16")
    dets = eng.segment_image(rgb, text="person")                      # all instances, sorted by score
    one = eng.segment_image(rgb, points=[[x, y]], point_labels=[1])   # click -> one subject
    for idx, masks in eng.track_video(frames, prompts, mode="selected"):
        ...  # masks: {obj_id: float32 HxW in [0, 1]}
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
import time
import zlib
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils._pytree as _pytree
from torch import nn

from .common import ATTN, set_attention_mode
from .detector import Detector
from .text import ClipTokenizer, TextEncoder
from .tracker import (INPUT_MASK_SIZE, IMAGE_SIZE, LOW_RES, NO_OBJ_SCORE, TrackerModel, TrackGroup, apply_non_overlap,
                      limit_points)
from .vit import TriNeck, ViT

ProgressFn = Optional[Callable[[str, float], None]]
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
_DROP_KEYS = (".attn.freqs_cis", "language_backbone.encoder.text_projection")
GRAPH_CACHE_MAX = 32  # captured CUDA graphs (image backbone + tracker steps) before the cache starts again


class Cancelled(Exception):
    pass


class _precise_attention:
    """Turns the INT8 attention off inside the block (detector paths); nests and restores."""

    def __init__(self, on: bool):
        self.on = bool(on)

    def __enter__(self):
        self.prev = ATTN["precise"]
        ATTN["precise"] = self.prev or self.on

    def __exit__(self, *exc):
        ATTN["precise"] = self.prev
        return False


class SAM31Model(nn.Module):
    """Container whose parameter names match the upstream checkpoint (`detector.*`, `tracker.model.*`)."""

    def __init__(self, vit_mlp_hidden=None):
        super().__init__()
        self.detector = Detector()
        self.detector.backbone = nn.Module()
        self.detector.backbone.vision_backbone = TriNeck(ViT(mlp_hidden=vit_mlp_hidden))
        self.detector.backbone.language_backbone = TextEncoder()
        self.tracker = nn.Module()
        self.tracker.model = TrackerModel()


def load_state_dict_file(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
    return {k: v for k, v in sd.items() if not any(d in k for d in _DROP_KEYS)}


def _mask_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [N, P] bool, b [M, P] bool -> IoU [N, M]."""
    a = a.float()
    b = b.float()
    inter = a @ b.t()
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return inter / union.clamp(min=1.0)


class SAM3Engine:
    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device)
        self.log = log
        self.model: Optional[SAM31Model] = None
        self.tokenizer: Optional[ClipTokenizer] = None
        self.dtype = torch.float32
        self.precision = None
        self._img_cache = {"key": None, "feats": None}
        self._text_cache: Dict[str, tuple] = {}
        self.last_track_info: Dict[int, dict] = {}
        self.load_seconds = 0.0
        self.attention = "sdpa"
        self.cuda_graphs = False
        self._graphs: Dict[tuple, tuple] = {}
        self._graph_pool = None
        self._graph_counts: Dict[tuple, int] = {}
        self._trunk_fn = None

    # ------------------------------------------------------------------ lifecycle
    def load(self, paths: dict, precision: str = "fp16", attention: str = "auto", cuda_graphs: bool = True,
             compile: bool = False, int8_autotune: bool = False):
        """paths: {"model": hosted half safetensors or the original .pt, "tokenizer": tokenizer.json, optional
        "int8": *_int8_convrot.safetensors (complete model: INT8 ConvRot ViT linears + fp16 rest; "model" is then
        not read)}. precision: fp32 | bf16 | fp16 | int8. Fallbacks: no INT8 -> FP16, no BF16 -> FP16, CPU -> FP32.
        attention: auto (INT8 attention for the large calls with precision int8, cuDNN attention for fp16 / bf16,
        torch SDPA for fp32) | int8 | cudnn | sdpa. The backend is process-wide (one SAM 3.1 engine per process).
        cuda_graphs: replay the per-frame image backbone (ViT + neck heads, fixed 1008 px input) and the steady-state
        tracker step as CUDA graphs.
        compile: torch.compile (Inductor) of the ViT trunk, cached on disk (vrmbg3_engine.compile_cache_dir()).
        int8_autotune: INT8 only; per ViT linear shape keep the INT8 kernel or use the INT8 weights dequantized to the
        compute dtype, whichever is faster on this GPU (one dummy 1008 px frame at load, about 10 s). Off by default:
        on the RTX 5090 all 112 ViT linears stay on the INT8 kernel when timed under CUDA graphs."""
        t0 = time.time()
        precision = (precision or "fp16").lower()
        want_int8 = precision == "int8"
        base = "fp16" if want_int8 else precision
        if base not in _DTYPES:
            raise ValueError(f"unknown precision {precision!r}")
        if self.device.type == "cuda" and base == "bf16" and not torch.cuda.is_bf16_supported():
            self.log("[SAM3] BF16 is not supported on this GPU; using FP16")
            base = "fp16"
        if self.device.type != "cuda" and base != "fp32":
            self.log("[SAM3] CPU device: using FP32")
            base = "fp32"
        if want_int8:
            from .. import int8_convrot as q8

            ok, why = q8.int8_supported(self.device) if self.device.type == "cuda" else (False, "CPU")
            if not ok or not paths.get("int8") or not os.path.isfile(paths["int8"]):
                self.log(f"[SAM3] INT8 unavailable ({why if not ok else 'no int8 file'}); using {base.upper()}")
                want_int8 = False
        if not want_int8 and not paths.get("model"):
            raise FileNotFoundError("SAM 3.1: no half-precision model file given (paths['model']); download the "
                                    "FP16 file for GPUs without INT8 support")
        dtype = _DTYPES[base]
        if want_int8:
            from .. import int8_convrot as q8
            from safetensors.torch import load_file

            sd = load_file(paths["int8"])
            if not any(k.startswith("tracker.model.") for k in sd):  # INT8 layers only: overlay on the half file
                base_sd = load_state_dict_file(paths["model"])
                base_sd.update(sd)
                sd = base_sd
            sd = {k: (v.to(dtype) if v.is_floating_point() and not k.endswith(".weight_scale") else v) for k, v in sd.items()}
            fc1 = sd.get("detector.backbone.vision_backbone.trunk.blocks.0.mlp.fc1.weight")
            with torch.device("meta"):
                model = SAM31Model(vit_mlp_hidden=int(fc1.shape[0]) if fc1 is not None else None)
            q8.load_quantized(model, sd, compute_dtype=dtype, strict=True, assign=True)
        else:
            with torch.device("meta"):
                model = SAM31Model()
            sd = load_state_dict_file(paths["model"])
            sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
            missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
            if missing or unexpected:
                raise RuntimeError(f"SAM 3.1 checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
        model.eval().requires_grad_(False)
        model.to(self.device)
        self.model = model
        self.dtype = dtype
        self.precision = "int8" if want_int8 else base
        attention = (attention or "auto").lower()
        if attention == "auto":
            attention = {"int8": "int8", "fp16": "cudnn", "bf16": "cudnn"}.get(self.precision, "sdpa")
        if self.device.type != "cuda" or self.precision == "fp32":
            attention = "sdpa"
        self.attention = set_attention_mode(attention, self.device)
        if os.environ.get("RMBG_SAM3_GRAPHS", "").strip() == "0":  # debugging / A-B switch
            cuda_graphs = False
        self.cuda_graphs = bool(cuda_graphs) and self.device.type == "cuda"
        self._graphs = {}
        self._graph_counts = {}
        self._graph_pool = None
        self._trunk_fn = None
        self.autotune_info = {}
        if want_int8 and int8_autotune and self.device.type == "cuda":
            dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                self.autotune_info = q8.autotune_int8_layers(
                    model, lambda: self._features_impl(dummy, ("interactive", "propagation")), log=self.log)
            del dummy
        if compile and self.device.type == "cuda":
            from ..vrmbg3_engine import enable_compile_cache

            enable_compile_cache()
            self._trunk_fn = torch.compile(model.detector.backbone.vision_backbone.trunk, mode="default", dynamic=False)
        tok = paths.get("tokenizer")
        self.tokenizer = ClipTokenizer(tok) if tok else None
        self._img_cache = {"key": None, "feats": None}
        self._text_cache = {}
        self.load_seconds = time.time() - t0
        self.log(f"[SAM3] loaded SAM 3.1 ({self.precision}, {self.attention} attention) in {self.load_seconds:.1f}s")
        return self

    def drop_graphs(self):
        """Forget every captured CUDA graph (and its pool); they are captured again on next use."""
        self._graphs = {}
        self._graph_pool = None

    def unload(self):
        self.model = None
        self._trunk_fn = None
        self._graphs = {}
        self._graph_pool = None
        self._img_cache = {"key": None, "feats": None}
        self._text_cache = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _autocast(self):
        if self.dtype == torch.float32 or self.device.type != "cuda":
            return torch.autocast(device_type="cuda", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.dtype)

    # ------------------------------------------------------------------ preprocessing / features
    def _prep(self, rgb) -> torch.Tensor:
        """uint8 HxWx3 (numpy or torch) -> [1, 3, 1008, 1008] normalized to [-1, 1] (antialiased resize on the GPU)."""
        if isinstance(rgb, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(rgb))
            if self.device.type == "cuda":
                t = t.pin_memory()  # a pageable upload would first wait for all queued GPU work
            t = t.to(self.device, non_blocking=True)
        else:
            t = rgb.to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0)
        if t.dtype == torch.uint8:
            from torchvision.transforms.v2 import functional as TF

            t = TF.resize(t, [IMAGE_SIZE, IMAGE_SIZE], antialias=True)
            x = t.float() / 255.0
        else:
            x = F.interpolate(t.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
        return (x - 0.5) / 0.5

    @torch.inference_mode()
    def _features(self, x: torch.Tensor, heads=("sam3", "interactive", "propagation")):
        # frames that feed the detector keep the precise attention (see common.ATTN)
        with _precise_attention("sam3" in heads):
            if self.cuda_graphs and x.is_cuda:
                return self._features_graphed(x, tuple(heads))
            return self._features_impl(x, heads)

    def _features_graphed(self, x: torch.Tensor, heads: tuple):
        """_features_impl replayed from a CUDA graph (one per head set and attention backend). The outputs are
        cloned, so callers may keep them across frames (memory bank, image cache)."""
        key = (heads, ATTN["mode"], ATTN["precise"], tuple(x.shape), x.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            try:
                if self._graph_pool is None or not self._graphs:  # all graphs dropped (Runner.drop_graphs): new pool
                    self._graph_pool = torch.cuda.graph_pool_handle()
                sx = x.clone()
                side = torch.cuda.Stream(self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):
                    for _ in range(2):  # warm-up: lazy caches (RoPE tables, position encodings), kernel selection
                        self._features_impl(sx, heads)
                torch.cuda.current_stream(self.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool):
                    out = self._features_impl(sx, heads)
                flat, spec = _pytree.tree_flatten(out)
                entry = (graph, sx, flat, spec)
                self._graphs[key] = entry
            except Exception as exc:  # pragma: no cover - driver specific
                self.log(f"[SAM3] CUDA graph capture failed ({str(exc)[:160]}); running eagerly")
                self.cuda_graphs = False
                self._graphs = {}
                torch.cuda.synchronize(self.device)
                return self._features_impl(x, heads)
        graph, sx, flat, spec = entry
        sx.copy_(x)
        graph.replay()
        return _pytree.tree_unflatten([t.clone() for t in flat], spec)

    def _run_graphed(self, key: tuple, fn, inputs: List[torch.Tensor]):
        """fn(*inputs) -> pytree of tensors, replayed from a CUDA graph once ``key`` has been seen twice
        (the tracker's memory layout settles after ~16 frames; layouts seen once run eagerly). Inputs are copied into
        static buffers, outputs are cloned. Returns None when the caller should run eagerly."""
        if not self.cuda_graphs:
            return None
        key = key + tuple((tuple(t.shape), t.dtype) for t in inputs) + (ATTN["mode"], ATTN["precise"])
        entry = self._graphs.get(key)
        if entry is None:
            n = self._graph_counts.get(key, 0) + 1
            if len(self._graph_counts) > 256:
                self._graph_counts = {}
            self._graph_counts[key] = n
            if n < 2:
                return None
            if len(self._graphs) >= GRAPH_CACHE_MAX:
                # many memory layouts (objects come and go): start again with an empty cache and a new pool. Never
                # delete single graphs: they share one memory pool, and a later capture may live in memory an earlier
                # one owned, so evicting the oldest made the next replay fail with an illegal memory access
                torch.cuda.synchronize(self.device)
                self._graphs = {}
                self._graph_pool = None
            try:
                if self._graph_pool is None or not self._graphs:  # all graphs dropped (Runner.drop_graphs): new pool
                    self._graph_pool = torch.cuda.graph_pool_handle()
                static = [t.clone() for t in inputs]
                side = torch.cuda.Stream(self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side), self._autocast():
                    for _ in range(2):
                        fn(*static)
                torch.cuda.current_stream(self.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool), self._autocast():
                    out = fn(*static)
                flat, spec = _pytree.tree_flatten(out)
                entry = (graph, static, flat, spec)
                self._graphs[key] = entry
            except Exception as exc:  # pragma: no cover - driver specific
                self.log(f"[SAM3] CUDA graph capture of the tracker step failed ({str(exc)[:160]}); running eagerly")
                self.cuda_graphs = False
                self._graphs = {}
                torch.cuda.synchronize(self.device)
                return None
        graph, static, flat, spec = entry
        for s, t in zip(static, inputs):
            s.copy_(t)
        graph.replay()
        return _pytree.tree_unflatten([t.clone() for t in flat], spec)

    def _features_impl(self, x: torch.Tensor, heads):
        m = self.model
        neck = m.detector.backbone.vision_backbone
        with self._autocast():
            trunk = (self._trunk_fn if self._trunk_fn is not None else neck.trunk)(x.to(self.dtype))
            out = neck.run_heads(trunk, heads)
            feats = {"neck": out}
            if "interactive" in out and "propagation" in out:
                feats["trk"] = m.tracker.model.frame_features(out["interactive"][0], out["interactive"][1],
                                                              out["propagation"][0], out["propagation"][1])
            elif "interactive" in out:
                d = m.tracker.model.interactive_sam_mask_decoder
                f = out["interactive"][0]
                feats["trk"] = {"inter_hr": [d.conv_s0(f[0]), d.conv_s1(f[1])],
                                "inter_pix": f[2] + m.tracker.model.interactivity_no_mem_embed.view(1, -1, 1, 1).to(f[2].dtype)}
        return feats

    @torch.inference_mode()
    def _encode_text(self, text: str):
        key = text.strip().lower()
        hit = self._text_cache.get(key)
        if hit is not None:
            return hit
        if self.tokenizer is None:
            raise RuntimeError("SAM 3.1 tokenizer.json path was not given to load()")
        tokens = self.tokenizer([text]).to(self.device)
        with self._autocast():
            mask, mem = self.model.detector.backbone.language_backbone(tokens)
        self._text_cache[key] = (mask, mem)
        if len(self._text_cache) > 64:
            self._text_cache.pop(next(iter(self._text_cache)))
        return mask, mem

    @staticmethod
    def _image_key(rgb) -> tuple:
        a = np.asarray(rgb) if isinstance(rgb, np.ndarray) else rgb.cpu().numpy()
        sub = np.ascontiguousarray(a[:: max(1, a.shape[0] // 64), :: max(1, a.shape[1] // 64)])
        return (a.shape, zlib.crc32(sub.tobytes()), zlib.crc32(np.ascontiguousarray(a[a.shape[0] // 2]).tobytes()))

    def _image_features(self, rgb):
        key = self._image_key(rgb)
        if self._img_cache["key"] != key:
            self._img_cache = {"key": key, "feats": self._features(self._prep(rgb), ("sam3", "interactive"))}
        return self._img_cache["feats"]

    # ------------------------------------------------------------------ detector
    @torch.inference_mode()
    def _detect(self, feats, text: Optional[str], boxes_xyxy_norm=None, box_labels=None, points_norm=None, point_labels=None):
        """Runs the detector head. Returns logits/boxes/masks for the 200 queries (batch 1)."""
        m = self.model
        fpn, pos = feats["neck"]["sam3"]
        tmask, tmem = self._encode_text(text if text else "visual")
        dev = self.device
        kw = {}
        if boxes_xyxy_norm is not None and len(boxes_xyxy_norm):
            b = torch.as_tensor(np.asarray(boxes_xyxy_norm, dtype=np.float32), device=dev).view(-1, 4)
            cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], -1)
            kw["boxes"] = cxcywh.view(-1, 1, 4)
            lab = box_labels if box_labels is not None else [1] * b.shape[0]
            kw["box_labels"] = torch.as_tensor(np.asarray(lab), device=dev).view(-1, 1).long()
        if points_norm is not None and len(points_norm):
            p = torch.as_tensor(np.asarray(points_norm, dtype=np.float32), device=dev).view(-1, 1, 2)
            kw["points"] = p
            lab = point_labels if point_labels is not None else [1] * p.shape[0]
            kw["point_labels"] = torch.as_tensor(np.asarray(lab), device=dev).view(-1, 1).long().clamp(0, 1)
        with self._autocast(), _precise_attention(True):
            out = m.detector(fpn, pos, tmem, tmask, **kw)
        return out

    def _upsample_logits(self, logits: torch.Tensor, size) -> torch.Tensor:
        """[N, 1, h, w] logits -> [N, H, W] probabilities (float32)."""
        up = F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)
        return torch.sigmoid(up[:, 0])

    # ------------------------------------------------------------------ image API
    @torch.inference_mode()
    def segment_image(self, rgb, text: Optional[str] = None, points=None, point_labels=None, box=None,
                      score_threshold: float = 0.5, max_objects: int = 50, multimask: Optional[bool] = None,
                      return_torch: bool = False) -> List[dict]:
        """Segment subjects in one image.

        - text (optionally with `box` as a positive exemplar): open-vocabulary detection of every instance above
          `score_threshold` (score = class prob x presence prob).
        - points / box without text: one subject from the interactive SAM decoder (clicks in pixels of `rgb`,
          labels 1 = include, 0 = exclude). With a single click three candidates are returned (best first).
        Returns [{"mask": float32 HxW, "score", "box": [x0, y0, x1, y1] px, "obj_id"}] sorted by score.
        The image features are cached, so repeated calls on the same image only run the light heads."""
        if not self.loaded:
            raise RuntimeError("SAM3Engine.load() first")
        H, W = rgb.shape[:2]
        feats = self._image_features(rgb)
        res = []
        if text:
            boxes = None
            if box is not None:
                b = np.asarray(box, dtype=np.float32).reshape(-1, 4) / np.array([W, H, W, H], dtype=np.float32)
                boxes = b
            pts = None
            if points is not None and len(points):
                pts = np.asarray(points, dtype=np.float32).reshape(-1, 2) / np.array([W, H], dtype=np.float32)
            out = self._detect(feats, text, boxes, None, pts, point_labels)
            scores = out["scores"][0]
            keep = torch.nonzero(scores > score_threshold).flatten()
            keep = keep[torch.argsort(scores[keep], descending=True)][:max_objects]
            if keep.numel():
                bxs = out["boxes"][0, keep].float() * torch.tensor([W, H, W, H], device=self.device)
                # full-size masks a chunk at a time (about 512 MB): 190 matches on a 10 MP photo would need 8 GB at once
                step = max(1, int((512 << 20) // max(1, H * W * 4)))
                for s0 in range(0, keep.numel(), step):
                    probs = self._upsample_logits(out["masks"][0, keep[s0:s0 + step]].unsqueeze(1), (H, W))
                    for k in range(probs.shape[0]):
                        i = s0 + k
                        res.append({"mask": probs[k] if return_torch else probs[k].cpu().numpy(),
                                    "score": float(scores[keep[i]]), "box": [float(v) for v in bxs[i].tolist()],
                                    "obj_id": i})
                    del probs
            return res
        if points is None and box is None:
            raise ValueError("segment_image needs text, points or a box")
        coords, labels = self._points_to_sam(points, point_labels, box, W, H)
        n_click = 0 if points is None else len(points)
        mm = multimask if multimask is not None else (box is None and n_click <= 1)
        trk = self.model.tracker.model
        with self._autocast():
            sparse_in = limit_points(coords, labels)
            pe = trk.interactive_sam_prompt_encoder
            sparse, dense = pe(sparse_in, None)
            dt = feats["trk"]["inter_pix"].dtype
            low_multi, ious, _tok, obj_logits = trk.interactive_sam_mask_decoder(
                feats["trk"]["inter_pix"], pe.get_dense_pe().to(dt), sparse.to(dt), dense.to(dt), mm, feats["trk"]["inter_hr"])
        ious = ious[0].float()
        order = torch.argsort(ious, descending=True)
        probs = self._upsample_logits(low_multi[0, order].unsqueeze(1).float(), (H, W))
        obj_p = float(torch.sigmoid(obj_logits.float()[0, 0]))
        for r, i in enumerate(order.tolist()):
            m = probs[r]
            box_px = self._mask_box(m > 0.5)
            res.append({"mask": m if return_torch else m.cpu().numpy(), "score": float(ious[i].clamp(0, 1)) * obj_p,
                        "iou_pred": float(ious[i]), "box": box_px, "obj_id": r})
        return res

    @staticmethod
    def _mask_box(m: torch.Tensor) -> List[float]:
        ys, xs = torch.nonzero(m, as_tuple=True)
        if ys.numel() == 0:
            return [0.0, 0.0, 0.0, 0.0]
        return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]

    def _points_to_sam(self, points, point_labels, box, W, H):
        """Pixel clicks / box of the source image -> SAM point prompt in 1008-px space (box = labels 2, 3 first)."""
        cs, ls = [], []
        if box is not None:
            b = np.asarray(box, dtype=np.float32).reshape(4)
            cs += [[b[0], b[1]], [b[2], b[3]]]
            ls += [2, 3]
        if points is not None:
            p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            lab = np.ones(len(p), dtype=np.int64) if point_labels is None else np.asarray(point_labels).reshape(-1)
            cs += p.tolist()
            ls += [int(v) for v in lab]
        c = torch.tensor(cs, dtype=torch.float32, device=self.device).view(1, -1, 2)
        c = c / torch.tensor([W, H], device=self.device) * IMAGE_SIZE
        return c, torch.tensor(ls, dtype=torch.int32, device=self.device).view(1, -1)

    # ------------------------------------------------------------------ video API
    def track_video(self, frames: Iterable[Tuple[int, np.ndarray]], prompts: Sequence[dict], mode: str = "selected",
                    cancel: Optional[threading.Event] = None, progress: ProgressFn = None, *,
                    num_frames: Optional[int] = None,
                    score_threshold: float = 0.5, new_object_threshold: float = 0.65, detect_every: int = 1,
                    max_objects: int = 64, non_overlap: bool = True, out_size: Optional[Tuple[int, int]] = None,
                    return_torch: bool = False, spill_dir: Optional[str] = None) -> Iterator[Tuple[int, Dict[int, np.ndarray]]]:
        """Track subjects through a clip; yields (frame_index, {obj_id: float32 mask HxW}) in frame order.

        prompts: [{"frame_index": i, "obj_id": k, and one of "text" | "points" + "labels" | "box" | "mask"}]
          - "text": every instance found on that frame (score >= score_threshold) becomes an object (ids k, k+1, ...
            unless taken). In mode "all_instances" the text is also re-detected on later frames (every `detect_every`
            frames) and new instances (score >= new_object_threshold, no overlap with tracked ones) are added.
          - "points" (pixels, labels 1/0) and/or "box" ([x0, y0, x1, y1] px): one object through the interactive head.
          - "mask": HxW bool/float mask of one object (e.g. a detection the user ticked on the preview).
        Prompts on a frame k > 0 are also propagated backwards to frame 0: frames 0..k are kept as 1008 px uint8
        in a temporary file (3 MB per frame, read back for the backward pass) and the backward results
        are stored as 288 px fp16 logits on disk, so RAM stays bounded on long clips.
        `frames` may also be a list. `num_frames` (if known) only improves progress and the pointer window."""
        if not self.loaded:
            raise RuntimeError("SAM3Engine.load() first")
        self._graph_counts = {}  # memory layouts are counted per clip: only the steady-state step is captured
        runner = _VideoRun(self, prompts, mode, cancel, progress, num_frames, score_threshold,
                           new_object_threshold, detect_every, max_objects, non_overlap, out_size, return_torch, spill_dir)
        return runner.run(frames)


DUP_IOM = 0.8     # an object lying this much inside another one of the same concept is following the same thing
DUP_FRAMES = 3    # ... for this many frames in a row: it stays hidden for the rest of the shot


def suppress_duplicates(per_obj: Dict[int, torch.Tensor], texts: Dict[int, str], state: dict,
                        log: Optional[Callable[[str], None]] = None) -> Dict[int, torch.Tensor]:
    """Hides tracks that follow the same thing as another track of the same concept.

    A track that loses its own person can drift onto another one already tracked (two agents, a police officer
    walking past). Both then score the same pixels nearly equally and "one object per pixel" hands them out in a
    regular grid: both masks fill with dots (Studio video, Highlight, from about 3 s into the shot). When the
    smaller of two same-concept objects lies at least DUP_IOM inside the bigger one (low-res masks), the smaller is
    left out of that frame; after DUP_FRAMES frames in a row it is hidden for good. ``state`` keeps
    {"hidden": set, "runs": {(a, b): frames}} between frames; objects without a concept text are never touched."""
    hidden, runs = state.setdefault("hidden", set()), state.setdefault("runs", {})
    out = {o: v for o, v in per_obj.items() if o not in hidden}
    ids = [o for o in out if texts.get(o)]
    if len(ids) < 2:
        return out
    m = torch.cat([(v.float() if v.shape[-1] == LOW_RES else
                    F.interpolate(v.float(), size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False)) > 0
                   for v in (out[o] for o in ids)], 0).flatten(1).float()
    area = m.sum(1)
    inter = m @ m.t()
    iom = (inter / torch.minimum(area[:, None], area[None, :]).clamp(min=1)).cpu()
    area = area.cpu()
    drop = set()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            key = (min(a, b), max(a, b))
            if texts[a] != texts[b] or float(area[i]) == 0 or float(area[j]) == 0 or float(iom[i, j]) < DUP_IOM:
                runs.pop(key, None)
                continue
            small = a if float(area[i]) < float(area[j]) else b
            drop.add(small)
            runs[key] = runs.get(key, 0) + 1
            if runs[key] >= DUP_FRAMES and small not in hidden:
                hidden.add(small)
                if log is not None:
                    log(f"[SAM3] object {small} follows the same {texts[small]} as object {key[0] + key[1] - small}: "
                        f"hidden from here on")
    return {o: v for o, v in out.items() if o not in drop}


def despeckle_logits(per_obj: Dict[int, torch.Tensor], min_px: int = 3, min_frac: float = 0.02) -> Dict[int, torch.Tensor]:
    """Drop the tiny islands of each tracked object's low-res mask before it is scaled up: over a busy texture (a
    striped shirt) the tracker leaves scattered one-pixel specks that become dots all over a Studio effect. A piece
    smaller than ``min_frac`` of the object's biggest piece (and below ``min_px`` low-res pixels at least) goes;
    parts joined to the object (fingers, straps) stay. One small copy to the CPU per frame."""
    import cv2

    if not per_obj:
        return per_obj
    ids = list(per_obj)
    shape = tuple(per_obj[ids[0]].shape[-2:])
    if any(tuple(per_obj[o].shape[-2:]) != shape for o in ids):
        return per_obj
    host = (torch.stack([per_obj[o].reshape(shape) for o in ids]) > 0).to("cpu", torch.uint8).numpy()
    drop = np.zeros_like(host, dtype=bool)
    for i in range(len(ids)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(host[i], connectivity=8)
        if n <= 2:  # background and at most one piece
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        small = np.nonzero(areas < max(min_px, min_frac * float(areas.max())))[0] + 1
        if small.size:
            drop[i] = np.isin(lab, small)
    if not drop.any():
        return per_obj
    d = torch.from_numpy(drop).to(per_obj[ids[0]].device)
    out = {}
    for i, o in enumerate(ids):
        t = per_obj[o]
        out[o] = t.masked_fill(d[i].reshape(t.shape), -20.0) if drop[i].any() else t
    return out


# ============================================================================ video orchestration

class _FrameStore:
    """Prepared 1008 px uint8 frames by position, in a growing disk file (bounded RAM): 3 MB per frame."""

    def __init__(self, folder: str):
        self.path = os.path.join(folder, "frames_1008.u8")
        self.fh = open(self.path, "w+b")
        self.n = 0
        self.frame_bytes = IMAGE_SIZE * IMAGE_SIZE * 3

    def put(self, p: int, x: torch.Tensor):
        """x: [1, 3, 1008, 1008] normalized float."""
        u8 = ((x[0] * 0.5 + 0.5).clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        self.fh.seek(p * self.frame_bytes)
        self.fh.write(u8.tobytes())
        self.n = max(self.n, p + 1)

    def get(self, p: int, device) -> torch.Tensor:
        self.fh.seek(p * self.frame_bytes)
        buf = np.frombuffer(self.fh.read(self.frame_bytes), dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        t = torch.from_numpy(buf.copy()).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return (t - 0.5) / 0.5

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


class _LogitStore:
    """Backward-pass results: one disk file per object holding 288x288 fp16 logits per frame position."""

    def __init__(self, folder: str):
        self.folder = folder
        self.files: Dict[int, object] = {}
        self.written: Dict[int, set] = {}
        self.nbytes = LOW_RES * LOW_RES * 2

    def ids(self):
        return list(self.files.keys())

    def put(self, p: int, obj_ids: List[int], logits: torch.Tensor):
        arr = logits.float().clamp(-60000, 60000).to(torch.float16).cpu().numpy()
        for j, o in enumerate(obj_ids):
            fh = self.files.get(o)
            if fh is None:
                fh = open(os.path.join(self.folder, f"obj_{o}.f16"), "w+b")
                self.files[o] = fh
                self.written[o] = set()
            fh.seek(p * self.nbytes)
            fh.write(np.ascontiguousarray(arr[j, 0]).tobytes())
            self.written[o].add(p)

    def get(self, p: int, obj_id: int, device) -> Optional[torch.Tensor]:
        if p not in self.written.get(obj_id, ()):
            return None
        fh = self.files[obj_id]
        fh.seek(p * self.nbytes)
        buf = np.frombuffer(fh.read(self.nbytes), dtype=np.float16).reshape(LOW_RES, LOW_RES)
        return torch.from_numpy(buf.copy()).to(device).float()[None, None]

    def close(self):
        for fh in self.files.values():
            try:
                fh.close()
            except Exception:
                pass
        self.files = {}


class _VideoRun:
    def __init__(self, eng: SAM3Engine, prompts, mode, cancel, progress, num_frames, score_threshold,
                 new_object_threshold, detect_every, max_objects, non_overlap, out_size, return_torch, spill_dir):
        if mode not in ("selected", "all_instances"):
            raise ValueError("mode must be 'selected' or 'all_instances'")
        self.e = eng
        self.mode = mode
        self.cancel = cancel
        self.progress = progress
        self.num_frames = num_frames
        self.thr = score_threshold
        self.new_thr = new_object_threshold
        self.detect_every = max(1, int(detect_every))
        self.max_objects = max_objects
        self.non_overlap = non_overlap
        self.out_size = out_size
        self.return_torch = return_torch
        self.spill_dir = spill_dir
        self.dev = eng.device
        self.trk = eng.model.tracker.model
        self.prompts_by_frame: Dict[int, List[dict]] = {}
        for p in prompts:
            if "frame_index" not in p:
                raise ValueError("every prompt needs frame_index")
            self.prompts_by_frame.setdefault(int(p["frame_index"]), []).append(dict(p))
        if not self.prompts_by_frame:
            raise ValueError("track_video needs at least one prompt")
        self.texts = sorted({p["text"] for ps in self.prompts_by_frame.values() for p in ps if p.get("text")})
        self.used_ids = {int(p["obj_id"]) for ps in self.prompts_by_frame.values() for p in ps if "obj_id" in p and not p.get("text")}
        self.groups: List[TrackGroup] = []
        self.obj_info: Dict[int, dict] = {}
        self.dup_state: dict = {}
        self.src_hw = None

    # ---------------------------------------------------------------- helpers
    def _check_cancel(self):
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled("SAM 3.1 tracking cancelled")

    def _report(self, msg, done):
        if self.progress is not None:
            frac = (done / self.num_frames) if self.num_frames else 0.0
            self.progress(msg, float(min(max(frac, 0.0), 1.0)))

    def _new_id(self, preferred=None):
        if preferred is not None and preferred not in self.used_ids:
            self.used_ids.add(preferred)
            return preferred
        i = 1 if not self.used_ids else max(self.used_ids) + 1
        self.used_ids.add(i)
        return i

    def _frame_feats(self, x, need_sam3):
        heads = ("sam3", "interactive", "propagation") if need_sam3 else ("interactive", "propagation")
        return self.e._features(x, heads)

    # ---------------------------------------------------------------- prompts -> objects
    def _prompt_objects(self, feats, prompts, p_index):
        """Turns the prompts of one frame into per-object conditioning inputs.
        Returns list of (obj_id, kind, payload) with kind 'mask' (video-res float) or 'points' (coords, labels)."""
        H, W = self.src_hw
        out = []
        for pr in prompts:
            if pr.get("text"):
                det = self.e._detect(feats, pr["text"])
                scores = det["scores"][0]
                keep = torch.nonzero(scores > self.thr).flatten()
                keep = keep[torch.argsort(scores[keep], descending=True)]
                masks = det["masks"][0, keep].float()
                keep_list = self._nms(masks > 0, scores[keep])
                base = pr.get("obj_id")
                for j, qi in enumerate(keep_list):
                    if len(self.obj_info) + len(out) >= self.max_objects:
                        break
                    oid = self._new_id(int(base) + j if base is not None else None)
                    m = torch.sigmoid(F.interpolate(masks[qi][None, None], size=(H, W), mode="bilinear", align_corners=False))[0, 0]
                    out.append((oid, "mask", (m > 0.5).float(), {"text": pr["text"], "score": float(scores[keep[qi]])}))
                continue
            oid = int(pr["obj_id"])
            if pr.get("mask") is not None:
                m = pr["mask"]
                m = torch.as_tensor(np.asarray(m) if not torch.is_tensor(m) else m, device=self.dev).float()
                if m.max() > 1.0:
                    m = m / 255.0
                if m.shape != (H, W):
                    m = F.interpolate(m[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                out.append((oid, "mask", m, {"source": "mask"}))
            elif pr.get("points") is not None or pr.get("box") is not None:
                coords, labels = self.e._points_to_sam(pr.get("points"), pr.get("labels"), pr.get("box"), W, H)
                out.append((oid, "points", (coords, labels), {"source": "points"}))
            else:
                raise ValueError(f"prompt for obj {oid} has no text/points/box/mask")
        return out

    @staticmethod
    def _nms(masks_bool: torch.Tensor, scores: torch.Tensor, iom_thr: float = 0.5) -> List[int]:
        """Greedy mask NMS by intersection-over-minimum (detections arrive sorted by score)."""
        n = masks_bool.shape[0]
        if n <= 1:
            return list(range(n))
        flat = masks_bool.flatten(1).float()
        inter = flat @ flat.t()
        area = flat.sum(1)
        iom = inter / torch.minimum(area[:, None], area[None, :]).clamp(min=1)
        keep = []
        for i in range(n):
            if all(float(iom[i, j]) < iom_thr for j in keep) and float(area[i]) > 0:
                keep.append(i)
        return keep

    # ---------------------------------------------------------------- group steps
    @torch.inference_mode()
    def _init_group(self, feats, objs, p, reverse=False) -> Tuple[TrackGroup, Dict[int, torch.Tensor]]:
        """Conditioning frame for new objects. Returns the group and {obj_id: video-res logits [1,1,H,W]}."""
        trk = self.trk
        tf = feats["trk"]
        H, W = self.src_hw
        ids = [o[0] for o in objs]
        g = TrackGroup(ids, self.dev, reverse=reverse, start_frame=p)
        lows, logits, ptrs, outs_video = [], [], [], {}
        with self.e._autocast():
            for oid, kind, payload, info in objs:
                if kind == "mask":
                    m = payload[None, None]
                    m1152 = F.interpolate(m, size=(INPUT_MASK_SIZE, INPUT_MASK_SIZE), mode="bilinear", align_corners=False, antialias=True)
                    r = trk.mask_as_output(tf, m1152)
                    vid = torch.where(m > 0.5, -NO_OBJ_SCORE, NO_OBJ_SCORE)  # binary at video res, as upstream add_new_masks
                    low_for_mem = F.interpolate(vid, size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False, antialias=True)
                    outs_video[oid] = vid
                    lows.append(low_for_mem)
                else:
                    coords, labels = payload
                    coords, labels = limit_points(coords, labels)
                    mm = int(labels.shape[1]) <= 1 and not bool((labels >= 2).any())
                    r = trk.interactive_heads(tf, coords, labels, None, multimask=mm)
                    # upstream consolidates prompt frames from the video-resolution mask (288 -> H x W -> 288 with
                    # antialias) before the memory encoder; the same round trip keeps the memory identical
                    vid = F.interpolate(r["low"].float(), size=(H, W), mode="bilinear", align_corners=False)
                    low_c = F.interpolate(vid, size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False, antialias=True)
                    outs_video[oid] = low_c
                    lows.append(low_c)
                logits.append(r["obj_logits"])
                ptrs.append(r["obj_ptr"])
                self.obj_info.setdefault(oid, {"first_frame": p, **info})
            low = torch.cat(lows, 0)
            obj_logits = torch.cat(logits, 0)
            obj_ptr = torch.cat(ptrs, 0)
            high = F.interpolate(low.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            high = apply_non_overlap(high)
            mem, mem_pos = trk.encode_memory(tf, g, high, obj_logits, list(range(len(ids))))
        g.store(p, {"maskmem": mem.to(torch.bfloat16), "maskmem_pos": mem_pos, "obj_ptr": g.mux(obj_ptr),
                    "img": tf["prop_seq"], "img_pos": tf["prop_pos_seq"]}, is_cond=True)
        return g, outs_video

    @torch.inference_mode()
    def _propagate(self, feats, g: TrackGroup, p: int, corrections=None) -> torch.Tensor:
        """One tracking step; returns low-res logits [N, 1, 288, 288] for the group's objects."""
        trk = self.trk
        tf = feats["trk"]
        nf = self.num_frames if self.num_frames else 1 << 30
        if not corrections and self.e.cuda_graphs:
            with self.e._autocast():
                mem_in = trk.gather_memory(tf, g, p, nf)
            if mem_in is not None:
                out = self._step_graphed(tf, g, mem_in)
                if out is not None:
                    low, mem, mem_pos, obj_ptr_mux = out
                    g.store(p, {"maskmem": mem, "maskmem_pos": mem_pos, "obj_ptr": obj_ptr_mux,
                                "img": tf["prop_seq"], "img_pos": tf["prop_pos_seq"]}, is_cond=False)
                    return low
        with self.e._autocast():
            pix = trk.memory_conditioned(tf, g, p, nf)
            r = trk.propagation_heads(tf, g, pix)
            low, obj_logits, obj_ptr = r["low"], r["obj_logits"], r["obj_ptr"]
            cond_objs = []
            if corrections:
                low, obj_logits, obj_ptr = low.clone(), obj_logits.clone(), obj_ptr.clone()
                for oid, kind, payload, info in corrections:
                    j = g.obj_ids.index(oid)
                    if kind == "mask":
                        m = payload[None, None]
                        m1152 = F.interpolate(m, size=(INPUT_MASK_SIZE, INPUT_MASK_SIZE), mode="bilinear", align_corners=False, antialias=True)
                        rr = trk.mask_as_output(tf, m1152)
                        vid = torch.where(m > 0.5, -NO_OBJ_SCORE, NO_OBJ_SCORE)
                        rr_low = F.interpolate(vid, size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False, antialias=True)
                    else:
                        coords, labels = limit_points(*payload)
                        mm = int(labels.shape[1]) <= 1 and not bool((labels >= 2).any())
                        rr = trk.interactive_heads(tf, coords, labels, low[j:j + 1].to(tf["inter_pix"].dtype), multimask=mm)
                        rr_low = rr["low"]
                    low[j:j + 1] = rr_low
                    obj_logits[j:j + 1] = rr["obj_logits"]
                    obj_ptr[j:j + 1] = rr["obj_ptr"].to(obj_ptr.dtype)
                    cond_objs.append(j)
            high = F.interpolate(low.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            if cond_objs:
                high = apply_non_overlap(high)
            mem, mem_pos = trk.encode_memory(tf, g, high, obj_logits, cond_objs)
        g.store(p, {"maskmem": mem.to(torch.bfloat16), "maskmem_pos": mem_pos, "obj_ptr": g.mux(obj_ptr),
                    "img": tf["prop_seq"], "img_pos": tf["prop_pos_seq"]}, is_cond=bool(cond_objs))
        return low

    def _step_graphed(self, tf, g: TrackGroup, mem_in):
        """The fixed-shape part of a tracking step without corrections (memory attention, multiplex decoder,
        memory encoder) through SAM3Engine._run_graphed; the same operations as the eager path of _propagate."""
        trk = self.trk
        mem_img, memory, mem_img_pos, memory_pos, nptr = mem_in
        B, M = g.num_buckets, g.multiplex_count

        def core(vis, vis_pos, mem_img, memory, mem_img_pos, memory_pos, hr0, hr1, prop_pix, slots):
            gv = TrackGroup.__new__(TrackGroup)  # view with the static slot tensor (mux / demux / valid_mask)
            gv.slots, gv.num_buckets, gv.multiplex_count, gv.device = slots, B, M, slots.device
            pix = trk.attend_memory(vis, vis_pos, B, mem_img, memory, mem_img_pos, memory_pos, nptr)
            tfv = {"prop_hr": [hr0, hr1], "prop_pix": prop_pix}
            r = trk.propagation_heads(tfv, gv, pix)
            low, obj_logits, obj_ptr = r["low"], r["obj_logits"], r["obj_ptr"]
            high = F.interpolate(low.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            mem, mem_pos = trk.encode_memory(tfv, gv, high, obj_logits, [])
            return low, mem.to(torch.bfloat16), mem_pos, gv.mux(obj_ptr)

        inputs = [tf["prop_seq"], tf["prop_pos_seq"], mem_img, memory, mem_img_pos, memory_pos,
                  tf["prop_hr"][0], tf["prop_hr"][1], tf["prop_pix"], g.slots]
        return self.e._run_graphed(("trk", B, M, int(nptr)), core, inputs)

    # ---------------------------------------------------------------- all-instances re-detection
    @torch.inference_mode()
    def _redetect(self, feats, p, current_low: Dict[int, torch.Tensor]):
        if len(self.obj_info) >= self.max_objects:
            return []
        new_objs = []
        tracked = None
        if current_low:
            tracked = torch.cat([v.float() > 0 for v in current_low.values()], 0).flatten(1)
        for text in self.texts:
            det = self.e._detect(feats, text)
            scores = det["scores"][0]
            keep = torch.nonzero(scores > self.new_thr).flatten()
            if keep.numel() == 0:
                continue
            keep = keep[torch.argsort(scores[keep], descending=True)]
            masks = det["masks"][0, keep].float() > 0
            for qi in self._nms(masks, scores[keep]):
                mb = masks[qi].flatten()[None]
                if tracked is not None and float(_mask_iou(mb, tracked).max()) >= 0.1:
                    continue
                if len(self.obj_info) + len(new_objs) >= self.max_objects:
                    break
                oid = self._new_id()
                H, W = self.src_hw
                m = torch.sigmoid(F.interpolate(det["masks"][0, keep[qi]][None, None].float(), size=(H, W), mode="bilinear", align_corners=False))[0, 0]
                new_objs.append((oid, "mask", (m > 0.5).float(), {"text": text, "score": float(scores[keep[qi]])}))
                tracked = mb if tracked is None else torch.cat([tracked, mb], 0)
        return new_objs

    # ---------------------------------------------------------------- output
    def _compose(self, per_obj: Dict[int, torch.Tensor]) -> Dict[int, object]:
        H, W = self.src_hw
        size = tuple(self.out_size) if self.out_size else (H, W)
        if not per_obj:
            return {}
        per_obj = despeckle_logits(per_obj)
        ids = list(per_obj.keys())
        ups = []
        for o in ids:
            t = per_obj[o].float()
            if t.shape[-2:] != size:
                t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
            ups.append(t)
        x = torch.cat(ups, 0)
        if self.non_overlap:
            x = apply_non_overlap(x)
        probs = torch.sigmoid(x[:, 0])
        if self.return_torch:
            return {o: probs[i] for i, o in enumerate(ids)}
        if probs.is_cuda:
            # a fresh pinned block that the returned arrays own, copied without a host sync; _finish_compose waits
            # for it after the next frame's work has been queued (one frame in flight)
            out = torch.empty(probs.shape, dtype=torch.float32, pin_memory=True)
            out.copy_(probs, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            return ("pending", ids, out, ev)
        arr = probs.numpy()
        return {o: arr[i] for i, o in enumerate(ids)}

    @staticmethod
    def _finish_compose(res):
        if isinstance(res, tuple) and res and res[0] == "pending":
            _, ids, out, ev = res
            ev.synchronize()
            arr = out.numpy()
            return {o: arr[i] for i, o in enumerate(ids)}
        return res

    # ---------------------------------------------------------------- main loop
    def _plan_prompts(self):
        """Splits prompts into object starts (text, or the first prompt of an obj_id) and later corrections."""
        first = {}
        for f in sorted(self.prompts_by_frame):
            for pr in self.prompts_by_frame[f]:
                if not pr.get("text"):
                    first.setdefault(int(pr["obj_id"]), f)
        self.init_prompts: Dict[int, List[dict]] = {}
        self.corr_prompts: Dict[int, List[dict]] = {}
        for f, prs in self.prompts_by_frame.items():
            for pr in prs:
                if pr.get("text") or first[int(pr["obj_id"])] == f:
                    self.init_prompts.setdefault(f, []).append(pr)
                else:
                    self.corr_prompts.setdefault(f, []).append(pr)

    def run(self, frames) -> Iterator[Tuple[int, Dict[int, np.ndarray]]]:
        e = self.e
        self._plan_prompts()
        it = iter(frames)
        k_max = max(self.init_prompts)
        tmp = tempfile.mkdtemp(prefix="sam3_", dir=self.spill_dir)
        store = None
        back = _LogitStore(tmp)
        buffered: List[int] = []  # frame index of each buffered position
        groups: List[TrackGroup] = []
        pending_init: Dict[int, Dict[int, torch.Tensor]] = {}
        try:
            # -------- phase 1: read frames up to the last object-start frame (1008 px uint8 copies on disk)
            for idx, rgb in it:
                self._check_cancel()
                if self.src_hw is None:
                    self.src_hw = tuple(rgb.shape[:2])
                if store is None:
                    store = _FrameStore(tmp)
                store.put(len(buffered), e._prep(rgb))
                buffered.append(int(idx))
                self._report(f"SAM 3.1: reading frame {idx}", 0)
                if int(idx) >= k_max:
                    break
            if not buffered:
                return
            missing = [f for f in self.init_prompts if f not in buffered]
            if missing:
                raise ValueError(f"prompt frames {missing} were not found in the frames")
            # -------- phase 2: backward pass from the last start frame down to the first frame
            back_groups: List[TrackGroup] = []
            for p in range(len(buffered) - 1, -1, -1):
                self._check_cancel()
                idx = buffered[p]
                prompts = self.init_prompts.get(idx)
                if not prompts and not back_groups:
                    continue
                need_sam3 = bool(prompts and any(pr.get("text") for pr in prompts))
                feats = self._frame_feats(store.get(p, self.dev), need_sam3)
                for g in back_groups:
                    back.put(p, g.obj_ids, self._propagate(feats, g, p))
                if prompts:
                    objs = self._prompt_objects(feats, prompts, p)
                    if objs:
                        g, vid = self._init_group(feats, objs, p, reverse=True)
                        pending_init[p] = vid
                        if p > 0:
                            back_groups.append(g)
                        groups.append(g.clone_for_direction(False))
                if back_groups:
                    self._report(f"SAM 3.1: tracking backwards, frame {idx}", 0)
            del back_groups
            # -------- phase 3: forward pass over the whole clip
            yield from self._forward(it, buffered, store, back, groups, pending_init)
        finally:
            if store is not None:
                store.close()
            back.close()
            shutil.rmtree(tmp, ignore_errors=True)

    def _forward(self, it, buffered, store, back, groups, pending_init):
        e = self.e
        n_buf = len(buffered)

        def frame_source():
            for pp, idx in enumerate(buffered):
                yield pp, idx, None
            pp = n_buf
            for idx, rgb in it:
                yield pp, int(idx), rgb
                pp += 1

        done = 0
        pending = None  # the previous frame's output, still copying to the host
        for pp, idx, rgb in frame_source():
            self._check_cancel()
            corr_prompts = self.corr_prompts.get(idx)
            late_init = self.init_prompts.get(idx) if (pp >= n_buf) else None  # only possible without buffering
            fwd_active = [g for g in groups if g.start_frame < pp]
            redetect = (self.mode == "all_instances" and bool(self.texts) and bool(self.obj_info)
                        and pp > min(i["first_frame"] for i in self.obj_info.values()) and pp % self.detect_every == 0)
            per_obj: Dict[int, torch.Tensor] = {}
            feats = None
            if fwd_active or late_init or redetect:
                x = store.get(pp, self.dev) if rgb is None else e._prep(rgb)
                need_sam3 = bool(redetect or (late_init and any(pr.get("text") for pr in late_init)))
                feats = self._frame_feats(x, need_sam3)
            corr_by_group: Dict[int, list] = {}
            if corr_prompts:
                where = {o: gi for gi, g in enumerate(groups) for o in g.obj_ids}
                for pr in corr_prompts:
                    gi = where.get(int(pr["obj_id"]))
                    if gi is not None and groups[gi].start_frame < pp:
                        corr_by_group.setdefault(gi, []).append(pr)
            for gi, g in enumerate(groups):
                if g.start_frame < pp:
                    corr = self._prompt_objects(feats, corr_by_group[gi], pp) if gi in corr_by_group else None
                    low = self._propagate(feats, g, pp, corr)
                    for j, o in enumerate(g.obj_ids):
                        per_obj[o] = low[j:j + 1]
            if pp in pending_init:
                per_obj.update(pending_init.pop(pp))
            if late_init:
                objs = self._prompt_objects(feats, late_init, pp)
                if objs:
                    g, vid = self._init_group(feats, objs, pp, reverse=False)
                    groups.append(g)
                    per_obj.update(vid)
            if redetect:
                low_view = {o: (v if v.shape[-1] == LOW_RES else
                                F.interpolate(v.float(), size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False))
                            for o, v in per_obj.items()}
                new_objs = self._redetect(feats, pp, low_view)
                if new_objs:
                    g, vid = self._init_group(feats, new_objs, pp, reverse=False)
                    groups.append(g)
                    per_obj.update(vid)
            for o in back.ids():
                if o not in per_obj:
                    t = back.get(pp, o, self.dev)
                    if t is not None:
                        per_obj[o] = t
            self.e.last_track_info = {k: dict(v) for k, v in self.obj_info.items()}
            per_obj = suppress_duplicates(per_obj, {o: i.get("text") for o, i in self.obj_info.items()},
                                          self.dup_state, self.e.log)
            cur = (idx, self._compose(per_obj))
            if pending is not None:
                done += 1
                self._report(f"SAM 3.1: frame {pending[0]}", done)
                yield pending[0], self._finish_compose(pending[1])
            pending = cur
        if pending is not None:
            done += 1
            self._report(f"SAM 3.1: frame {pending[0]}", done)
            yield pending[0], self._finish_compose(pending[1])
