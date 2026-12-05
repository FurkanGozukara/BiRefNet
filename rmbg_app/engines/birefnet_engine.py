"""BiRefNet-family engine (BiRefNet v1 general/HR/dynamic/lite/matting/portrait/..., RMBG-2.0, Lucida, ToonOut).

Precision modes:
  int8  INT8 ConvRot Swin linears + FP16 everything else (fastest; needs CUDA SM 7.5+ and comfy_kitchen)
  fp16  pure FP16 weights and activations
  bf16  pure BF16 (deformable conv runs in FP32)
  fp32  full precision (TF32 matmuls on Ampere+)
Images are resized on the GPU (antialiased), batched at fixed sizes, and the matte is resized back to each
source size on the GPU.
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import birefnet_arch as arch
from . import int8_convrot as q8

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "int8": torch.float16}


class Cancelled(Exception):
    pass


@dataclass
class BiRefNetOptions:
    precision: str = "int8"          # int8 | fp16 | bf16 | fp32
    size: Optional[Tuple[int, int]] = (1024, 1024)  # (W, H); None = each image's own size (multiple of 32)
    max_side: int = 4096             # cap for size=None (VRAM guard)
    batch_size: int = 1
    compile: bool = False
    cuda_graphs: bool = True         # replay captured graphs for fixed sizes (removes launch overhead)
    attention: str = "sdpa"          # sdpa | manual


def _round32(v: int) -> int:
    return max(32, int(v) // 32 * 32)


def native_size(w: int, h: int, max_side: int) -> Tuple[int, int]:
    s = min(1.0, max_side / max(w, h))
    return _round32(round(w * s)), _round32(round(h * s))


def _read_state_dict(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    clean = {}
    for k, v in sd.items():
        for prefix in ("module.", "_orig_mod."):  # DataParallel / torch.compile checkpoints
            if k.startswith(prefix):
                k = k[len(prefix):]
        clean[k] = v
    return clean


def detect_backbone(sd: dict) -> str:
    """swin_v1_l vs swin_v1_t from the stage-1 embedding width."""
    w = sd.get("bb.patch_embed.proj.weight")
    if w is not None:
        return {192: "swin_v1_l", 96: "swin_v1_t", 128: "swin_v1_b"}.get(int(w.shape[0]), "swin_v1_l")
    return "swin_v1_l"


def int8_select(name: str, lin: torch.nn.Linear) -> bool:
    return name.startswith("bb.")


class BiRefNetEngine:
    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.log = log
        self.model = None
        self.key = None
        self.precision = None
        self._compiled = {}
        self._graphs = {}
        self.backbone = None

    # ------------------------------------------------------------------ load / unload
    def load(self, weights: str, precision: str = "int8", attention: str = "sdpa", backbone: str | None = None):
        key = (os.path.abspath(weights), precision)
        arch.set_attention_mode(attention)
        # Triton DCNv2: exact FP32 sampling coordinates and safe inside CUDA graphs (torchvision's kernel is not)
        arch.DCN["impl"] = "triton" if self.device.type == "cuda" and os.environ.get("RMBG_DCN", "triton") == "triton" else "torchvision"
        if self.key == key and self.model is not None:
            return
        self.unload()
        t0 = time.time()
        if self.device.type != "cuda" and precision in ("int8", "fp16", "bf16"):
            self.log(f"[BiRefNet] {precision} needs a CUDA GPU here; using FP32 on {self.device}")
            precision = "fp32"
        if precision == "int8":
            ok, why = q8.int8_supported(self.device)
            if not ok:
                self.log(f"[BiRefNet] INT8 unavailable ({why}); using FP16")
                precision = "fp16"
        sd = _read_state_dict(weights)
        is_int8_file = any(k.endswith(".comfy_quant") for k in sd)
        bb = backbone or detect_backbone(sd)
        model = arch.build_birefnet(bb)
        dt = DTYPES[precision]
        if is_int8_file:
            if precision != "int8":
                # Dequantize INT8 layers back to dense weights (e.g. on GPUs without INT8 kernels).
                sd = _dequantize_sd(sd)
                model.load_state_dict({k: v.float() for k, v in sd.items()})
            else:
                q8.load_quantized(model, sd, compute_dtype=torch.float16, strict=True)
        else:
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            if precision == "int8":
                q8.quantize_model(model.to(self.device), int8_select, compute_dtype=torch.float16)
        model = model.to(self.device)
        if precision != "fp32":
            for p in model.parameters():
                p.data = p.data.to(dt)
            for n, b in model.named_buffers():
                if b.is_floating_point() and not n.endswith("weight_scale"):
                    b.data = b.data.to(dt)
            q8.set_compute_dtype(model, dt)
        model.eval().requires_grad_(False)
        self.model, self.key, self.precision, self.backbone = model, key, precision, bb
        self._compiled = {}
        self._graphs = {}
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.log(f"[BiRefNet] loaded {os.path.basename(weights)} ({bb}, {precision}) in {time.time() - t0:.1f}s")

    def unload(self):
        self.model = None
        self.key = None
        self._compiled = {}
        self._graphs = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ inference
    def _graph_run(self, x: torch.Tensor) -> torch.Tensor:
        """Run the model through a captured CUDA graph for x's shape (captured on first use)."""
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
                    self.model(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self.model(static_in)[-1]
            entry = (graph, static_in, static_out)
            self._graphs[key] = entry
        graph, static_in, static_out = entry
        static_in.copy_(x)
        graph.replay()
        return static_out

    def _forward_fn(self, shape, use_compile: bool):
        if not use_compile or self.device.type != "cuda":
            return self.model
        fn = self._compiled.get(shape)
        if fn is None:
            self.log(f"[BiRefNet] compiling for input {shape} (first run at this size takes a while)")
            fn = torch.compile(self.model, mode="default", dynamic=False)
            self._compiled[shape] = fn
        return fn

    def _to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"))
        return torch.from_numpy(arr).to(self.device, non_blocking=True).permute(2, 0, 1).float().div_(255)

    @torch.inference_mode()
    def predict(self, images: Sequence[Image.Image], opts: BiRefNetOptions,
                progress: Optional[Callable[[str, float], None]] = None, cancel=None) -> List[np.ndarray]:
        if self.model is None:
            raise RuntimeError("model not loaded")
        dt = DTYPES[self.precision]
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        out: List[Optional[np.ndarray]] = [None] * len(images)
        # group images by working size
        groups: dict = {}
        for i, im in enumerate(images):
            size = opts.size if opts.size else native_size(im.width, im.height, opts.max_side)
            groups.setdefault((int(size[0]), int(size[1])), []).append(i)
        done = 0
        bs = max(1, int(opts.batch_size))
        for (w, h), idxs in groups.items():
            for s in range(0, len(idxs), bs):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                chunk = idxs[s:s + bs]
                batch = []
                for i in chunk:
                    t = self._to_tensor(images[i]).unsqueeze(0)
                    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
                    batch.append(t)
                x = ((torch.cat(batch, 0) - mean) / std).to(dt)
                use_graph = (opts.cuda_graphs and not opts.compile and opts.size is not None
                             and self.device.type == "cuda" and arch.DCN["impl"] == "triton")
                if use_graph:
                    if x.shape[0] < bs and len(idxs) > bs:  # pad a short last batch to reuse the graph
                        x = torch.cat([x, x[-1:].expand(bs - x.shape[0], -1, -1, -1)], 0)
                    if progress and tuple(x.shape) not in self._graphs:
                        progress(f"Preparing GPU kernels for {w}x{h} (first run at this size only)", done / len(images))
                    try:
                        pred = self._graph_run(x).float().sigmoid()
                    except Exception as exc:  # pragma: no cover - driver specific
                        self.log(f"[BiRefNet] CUDA graph failed ({str(exc)[:120]}); running eagerly")
                        opts.cuda_graphs = False
                        self._graphs = {}
                        pred = self.model(x)[-1].float().sigmoid()
                else:
                    fn = self._forward_fn((len(chunk), h, w), opts.compile)
                    pred = fn(x)[-1].float().sigmoid()
                for j, i in enumerate(chunk):
                    im = images[i]
                    m = pred[j:j + 1]
                    if m.shape[-2:] != (im.height, im.width):
                        m = F.interpolate(m, size=(im.height, im.width), mode="bilinear", align_corners=False)
                    out[i] = m[0, 0].clamp_(0, 1).cpu().numpy()
                done += len(chunk)
                if progress:
                    progress(f"{done}/{len(images)}", done / len(images))
        return out  # type: ignore[return-value]

    def estimate_bytes_per_image(self, w: int, h: int) -> int:
        """Rough activation memory per image (measured on Swin-L FP16 at 2048²: ~7.5 GB peak incl. weights)."""
        px = w * h
        per = 1.6e3 if self.backbone == "swin_v1_l" else 0.9e3
        if self.precision == "fp32":
            per *= 2
        return int(px * per)


def _dequantize_sd(sd: dict) -> dict:
    import json

    out = dict(sd)
    for key in [k for k in sd if k.endswith(".comfy_quant")]:
        name = key[: -len(".comfy_quant")]
        conf = json.loads(bytes(out.pop(key).tolist()).decode("utf-8"))
        q, s = out[f"{name}.weight"], out.pop(f"{name}.weight_scale")
        out[f"{name}.weight"] = q8.dequantize(q, s, int(conf.get("convrot_groupsize", 256)), torch.float32)
    return out
