# Our own orchestration of the vendored FlowHMR SOMA-X path (toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/flow_backend.py _features, mocap/flow_sam.py build_extractor, tools/flow_soma_static.py generate).
"""FlowHMR engine (SOMA-X body mode): one person, fixed camera -> SOMA Native77 motion (body + fingers).

    eng = FlowHmrEngine(device="cuda", log=print)
    eng.load({"sam3d": ".../flowhmr/flowhmr_sam3d_body_fp16.safetensors",
              "flow": ".../flowhmr/flowhmr_0.46b_fp16.safetensors",
              "calibration": ".../flowhmr/flowhmr_soma_calibration.npz"}, precision="bf16")
    fps = FlowHmrEngine.working_fps(source_fps, options)        # 30, or the source rate (<= 120) with original_fps
    result = eng.reconstruct(frames, fps=fps, boxes=boxes_xyxy, options={"hand_sampling": 4},
                             progress=lambda msg, frac: ..., cancel=threading.Event())
    result.save("take.npz")   # rmbg_app.mocap.result.MotionResult

Pipeline (same order and arithmetic as RGB MoCap): Fast SAM 3D Body (DINOv3 ViT-H+ backbone in BF16, decoders and
MHR in FP32) gives a 3072-d body + left/right hand token per frame from the person box; hand tokens can be sampled
every 4th frame and interpolated; the FlowHMR 0.46B flow-matching generator (20 Euler steps, query-batched attention)
turns tokens + relative camera rotation into 52-joint rotations, shape and pelvis track; a rigid WV yaw + XZ offset is
fitted to the SAM pelvis anchors of the first second; RGB MoCap's SOMA-X calibration maps the result to Native77.

RAM/VRAM are bounded: frames are streamed in batches (adaptive 16/8/4/2/1, halved on CUDA OOM), only a 3072-d
token per frame is kept (12 KB), and the generator uses query-batched attention. Max clip: 5000 frames.
"""
from __future__ import annotations

import gc
import json
import math
import os
import queue
import threading
import time
import types
from typing import Callable, Optional

import numpy as np
import torch

from ...mocap.result import MotionResult, SomaRig

ProgressFn = Optional[Callable[[str, float], None]]
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
VERSION = "1"
GIB = 1024 ** 3


class Cancelled(Exception):
    pass


def fill_boxes(boxes, width, height):
    """NaN rows (person not visible) -> linear interpolation with edge hold, then clamp (RGB MoCap interpolate_track)."""
    boxes = np.asarray(boxes, np.float32).copy()
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must be a (T, 4) xyxy array")
    ok = np.isfinite(boxes).all(1)
    if not ok.any():
        raise ValueError("The person is not visible in any frame")
    t = np.arange(len(boxes))
    for j in range(4):
        boxes[:, j] = np.interp(t, t[ok], boxes[ok, j])
    boxes[:, 0] = np.clip(boxes[:, 0], 0, width - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, height - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 1, width)
    boxes[:, 3] = np.clip(boxes[:, 3], 1, height)
    return boxes


def available_ram() -> int:
    """Available physical memory in bytes (no psutil)."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total, avail = stat.ullTotalPhys, stat.ullAvailPhys
        else:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key, value = line.split(":", 1)
                    info[key] = int(value.split()[0]) * 1024
            total, avail = info["MemTotal"], info.get("MemAvailable", info["MemFree"])
        return max(0, avail - max(GIB, min(4 * GIB, int(total * .08))))  # RGB MoCap ram_reserve
    except Exception:  # noqa: BLE001 - unknown platform: assume a modest budget
        return 4 * GIB


def _options(options: Optional[dict]) -> dict:
    o = dict(options or {})
    out = dict(camera=str(o.get("camera", "static")).lower(), camera_every=int(o.get("camera_every", 0) or 0),
               hand_sampling=int(o.get("hand_sampling", 4)), low_memory=bool(o.get("low_memory", False)),
               original_fps=bool(o.get("original_fps", False)), gpu_crops=bool(o.get("gpu_crops", True)),
               batch=int(o.get("batch", 0) or 0), seed=int(o.get("seed", 0)),
               vertices=bool(o.get("vertices", True)))
    if out["camera"] not in ("static", "moving"):
        raise ValueError("options['camera'] must be 'static' or 'moving'")
    if out["hand_sampling"] not in (1, 4):
        raise ValueError("options['hand_sampling'] must be 1 or 4")
    if out["camera_every"] not in (0, 1, 2, 5, 10, 30):
        raise ValueError("options['camera_every'] must be 1, 2, 5, 10 or 30 (0 = automatic)")
    if out["batch"] not in (0, 1, 2, 4, 8, 16):
        raise ValueError("options['batch'] must be 1, 2, 4, 8 or 16 (0 = automatic)")
    return out


def _no_meta(model, what):
    left = [n for n, x in list(model.named_parameters()) + list(model.named_buffers()) if x.is_meta]
    if left:
        raise RuntimeError(f"{what}: {len(left)} tensors were not loaded, e.g. {left[:4]}")


class FlowHmrEngine:
    NAME = "flowhmr"
    MAX_FRAMES = 5000  # RGB MoCap flow_backend.MAX_FRAMES
    MIN_FRAMES = 2
    DEFAULT_FPS = 30.0
    MAX_FPS = 120.0

    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
        self.log = log
        self.sam = None
        self.cfg = None
        self.estimator = None
        self.flow = None
        self.precision = None
        self.flow_dtype = torch.float32
        self.backbone_dtype = torch.bfloat16
        self.paths = {}
        self.offload = None
        self.load_seconds = 0.0
        self.last_run = {}
        self._collectors = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def loaded(self) -> bool:
        return self.sam is not None and self.flow is not None

    @staticmethod
    def working_fps(source_fps: float, options: Optional[dict] = None) -> float:
        """The rate the app must decode frames at: 30 fps, or the source rate (1-120 fps) with original_fps."""
        if _options(options)["original_fps"]:
            if not source_fps or not math.isfinite(source_fps) or source_fps < 1:
                raise ValueError("Original FPS needs a source frame rate of at least 1 fps")
            return float(min(FlowHmrEngine.MAX_FPS, source_fps))
        return FlowHmrEngine.DEFAULT_FPS

    def load(self, paths: dict, precision: str = "fp16", low_memory: bool = False):
        """paths: {"sam3d", "flow", "calibration"} hosted files; optional "sam3d_int8" (INT8 ConvRot backbone) and
        "soma_template" (SOMA_template_rig.usda, the app's pinned SOMA-X template) for per-frame vertices.
        precision: fp16 (recommended) | fp32 | bf16 | int8. It selects the FlowHMR generator compute (fp16 autocast with
        FP16-stored Linears / fp32 / bf16 autocast) and, for int8, the INT8 ConvRot DINOv3 backbone (+ fp16 generator).
        The SAM backbone always runs in BF16 as trained (FP16 on GPUs without BF16), its decoders and MHR in FP32.
        Fallbacks: no BF16 -> FP16; no INT8 kernels/file -> FP16. BF16 generator motion is ~5x further from FP32 than
        FP16's (dancer30: 7.0 mm vs 1.5 mm max joint difference to upstream), so the app should offer fp16 / fp32.
        low_memory=True keeps the weights in CPU RAM after loading (for Low Memory runs on small GPUs); otherwise
        everything is placed on the GPU here."""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("FlowHMR needs a CUDA GPU")
        t0 = time.time()
        self.unload()
        precision = (precision or "fp16").lower()
        if precision not in ("fp32", "bf16", "fp16", "int8"):
            raise ValueError(f"unknown precision {precision!r}")
        bf16_ok = torch.cuda.get_device_capability(self.device)[0] >= 8
        if precision == "bf16" and not bf16_ok:
            self.log("[FlowHMR] BF16 is not supported on this GPU; using FP16")
            precision = "fp16"
        int8 = False
        if precision == "int8":
            from .. import int8_convrot as q8
            ok, why = q8.int8_supported(self.device)
            if not ok or not paths.get("sam3d_int8"):
                self.log(f"[FlowHMR] INT8 unavailable ({why if not ok else 'no INT8 file'}); using FP16")
                precision = "fp16"
            else:
                int8 = True
        self.precision = precision
        # INT8 runs the generator in FP16 autocast: on this model FP16 stays within the FP32 run-to-run noise, BF16 does not
        self.flow_dtype = torch.float16 if precision == "int8" else _DTYPES[precision]
        self.backbone_dtype = torch.bfloat16 if bf16_ok else torch.float16
        self.paths = dict(paths)
        from .soma import assets
        assets.configure(paths["calibration"])
        self._load_sam(paths["sam3d_int8"] if int8 else paths["sam3d"], int8, low_memory)
        self._load_flow(paths["flow"], low_memory)
        torch.cuda.synchronize(self.device)
        self.load_seconds = time.time() - t0
        self.log(f"[FlowHMR] loaded ({self.precision}) in {self.load_seconds:.1f}s")

    def _load_sam(self, path, int8, low_memory=False):
        from safetensors import safe_open
        from safetensors.torch import load_file
        from .mhr_model import MHRModel
        from .sam_3d_body import SAM3DBodyEstimator, build_sam_3d_body
        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
        state = load_file(path)
        mhr = MHRModel(json.loads(meta["mhr_pmi_sizes"]), json.loads(meta["mhr_sparse_shape"]))
        mhr.load_state_dict({k[4:]: state.pop(k) for k in [k for k in state if k.startswith("mhr.")]}, strict=True)
        with torch.device("meta"):  # no random init: every persistent tensor comes from the file
            model, cfg = build_sam_3d_body()
        expected = model.state_dict()
        if int8:
            from .. import int8_convrot as q8
            enc = {k[len("backbone.encoder."):]: state.pop(k) for k in [k for k in state if k.startswith("backbone.encoder.")]}
            q8.load_quantized(model.backbone.encoder, enc, compute_dtype=self.backbone_dtype, strict=True, assign=True)
        state = {k: (v.to(expected[k].dtype) if k in expected and v.is_floating_point() else v) for k, v in state.items()}
        result = model.load_state_dict(state, strict=False, assign=True)
        missing = [k for k in result.missing_keys if ".mhr." not in k and not (int8 and k.startswith("backbone.encoder."))]
        if missing or result.unexpected_keys:
            raise ValueError(f"FlowHMR SAM weights do not match: missing {missing[:5]}, unexpected "
                             f"{result.unexpected_keys[:5]}")
        model.image_mean = torch.tensor(cfg.MODEL.IMAGE_MEAN).view(-1, 1, 1)  # non-persistent buffers
        model.image_std = torch.tensor(cfg.MODEL.IMAGE_STD).view(-1, 1, 1)
        model.head_pose.mhr = mhr  # one MHR for the body and hand heads
        model.head_pose_hand.mhr = mhr
        del state
        _no_meta(model, "SAM 3D Body")
        if self.backbone_dtype == torch.float16 and model.backbone_dtype == torch.bfloat16:
            for p in model.backbone.parameters():  # as upstream on GPUs without BF16 tensor cores
                if p.dtype == torch.bfloat16:
                    p.data = p.data.to(torch.float16)
            for b in model.backbone.buffers():
                if b.dtype == torch.bfloat16:
                    b.data = b.data.to(torch.float16)
            model.backbone_dtype = torch.float16
        model.eval()
        self.sam, self.cfg = model, cfg
        if not low_memory:
            self._place_sam(low_memory=False)
        self.estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
        body, hands = [], []
        self._hooks = [model.decoder.register_forward_hook(lambda m, i, out: body.append(out[0].detach())),
                       model.decoder_hand.register_forward_hook(lambda m, i, out: hands.append(out[0].detach()))]
        self._collectors = (body, hands)

    def _place_sam(self, low_memory: bool):
        """Whole model on the GPU, or Low Memory: transformer blocks stay on the CPU and are moved per forward."""
        from .offload import BlockOffload
        if low_memory and self.offload is None:
            self.offload = BlockOffload(self.sam, self.device)
        elif not low_memory:
            if self.offload is not None:
                self.offload.close()  # moves the model to the CPU
                self.offload = None
            self.sam.to(self.device)

    def _load_flow(self, path, low_memory=False):
        from safetensors.torch import load_file
        from .flow_net.raw_flow import RawFlow
        from .flow_net.network.mmdit.positional_encoding import RotaryEmbedding
        with torch.device("meta"):
            flow = RawFlow(self.DEFAULT_FPS)
        state = load_file(path)
        flow.load_state_dict({k: v.float() for k, v in state.items()}, strict=True, assign=True)
        del state
        for m in flow.modules():  # non-persistent RoPE tables, rebuilt exactly as the constructor does
            if isinstance(m, RotaryEmbedding):
                with torch.device("cpu"):
                    fresh = RotaryEmbedding(m.num_feats, m.max_seq_len, m.temperature, m.use_real,
                                            m.theta_rescale_factor, m.interpolation_factor)
                m._freqs_cos, m._freqs_sin, m._freqs_complex = fresh._freqs_cos, fresh._freqs_sin, fresh._freqs_complex
        _no_meta(flow, "FlowHMR generator")
        if self.flow_dtype == torch.float16:
            # FP16 autocast casts every Linear to FP16 on each call and the hosted values are FP16 already, so storing
            # them in FP16 skips the per-call casts and halves their VRAM (dancer30: 0.47 mm max joint difference to
            # the FP32-stored autocast run, below the upstream run-to-run spread of 0.70 mm)
            for m in flow.modules():
                if isinstance(m, torch.nn.Linear):
                    m.half()
        self.flow = flow.eval() if low_memory else flow.eval().to(self.device)

    def unload(self):
        if self.offload is not None:
            self.offload.close()
            self.offload = None
        for h in getattr(self, "_hooks", []):
            h.remove()
        self._hooks = []
        self.sam = self.cfg = self.estimator = self.flow = None
        self._collectors = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ reconstruction
    def reconstruct(self, frames, fps: float = 30.0, boxes=None, options: Optional[dict] = None,
                    progress: ProgressFn = None, cancel: Optional[threading.Event] = None) -> MotionResult:
        """options: camera "static" (only mode available: moving needs the VGGT-Omega camera model), hand_sampling 4
        (default; hands every 4th frame + interpolation) or 1, low_memory (bool: CPU block offload, batch 1),
        original_fps (bool: frames come at the source rate, <= 120 fps), batch (0 = automatic 16/8/4/2/1),
        gpu_crops (default True), seed (default 0), camera_every (moving camera only)."""
        if not self.loaded:
            raise RuntimeError("FlowHmrEngine.load() first")
        o = _options(options)
        if o["camera"] == "moving":
            raise NotImplementedError("FlowHMR moving camera needs the VGGT-Omega camera model, which is not available "
                                      "in this build; use camera='static' (a fixed camera)")
        fps = float(fps)
        if not math.isfinite(fps) or fps < 1 or fps > self.MAX_FPS + 1e-6:
            raise ValueError(f"fps must be 1-{self.MAX_FPS:g}")
        if not o["original_fps"] and abs(fps - self.DEFAULT_FPS) > 1e-3:
            raise ValueError(f"FlowHMR runs on {self.DEFAULT_FPS:g} fps frames unless original_fps is set; "
                             f"use FlowHmrEngine.working_fps() to pick the decode rate")
        if boxes is None:
            raise ValueError("FlowHMR needs the person's (T, 4) xyxy boxes from the SAM 3.1 track")
        raw_boxes = np.asarray(boxes, np.float32)
        T = len(raw_boxes)
        if not self.MIN_FRAMES <= T <= self.MAX_FRAMES:
            raise ValueError(f"FlowHMR needs {self.MIN_FRAMES}-{self.MAX_FRAMES} frames (got {T})")
        report = (lambda msg, frac: progress(msg, float(min(1.0, max(0.0, frac))))) if progress else (lambda m, f: None)
        timings = {}
        torch.cuda.set_device(self.device)
        t0 = time.time()
        if o["low_memory"]:  # stage by stage: SAM with CPU block offload, then the generator
            self.flow.cpu()
            torch.cuda.empty_cache()
            self._place_sam(True)
        else:
            self._place_sam(False)
            self.flow.to(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)  # peaks of this run's stages, not of an earlier placement
        tokens, anchors, info = self._features(frames, raw_boxes, fps, o, report, cancel)
        timings["features_s"] = time.time() - t0
        timings["features_peak_vram_gib"] = torch.cuda.max_memory_allocated(self.device) / GIB
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        t1 = time.time()
        torch.cuda.reset_peak_memory_stats(self.device)
        if o["low_memory"]:
            self.sam_offload_park()
            self.flow.to(self.device)
        report("FlowHMR: generating motion (20 steps)", 0.86)
        W, H = info["width"], info["height"]
        from .camera import relative_camera, static_camera
        cam = static_camera(T, W, H)
        raw = self._generate(tokens, cam["camera_RT_yup"], fps, o["seed"])
        timings["generate_s"] = time.time() - t1
        timings["generate_peak_vram_gib"] = torch.cuda.max_memory_allocated(self.device) / GIB
        if o["low_memory"]:
            self.flow.cpu()
            torch.cuda.empty_cache()
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        report("Placing the motion and building the SOMA Native77 rig", 0.97)
        t2 = time.time()
        from .placement import placement_fit
        from .soma.motion import convert, display_tails
        placement_frames = max(1, round(fps)) if o["original_fps"] else 30  # RGB MoCap first_second
        cameras = cam["camera_RT_yup"]
        fit = placement_fit(raw["pelvis_world"], np.asarray(anchors, float), cameras, cameras[0, :3, :3], placement_frames)
        pose = convert(raw["rot6d"], raw["shapes"], raw["pelvis_world"], rotation=fit["rotation"], offset=fit["offset"])
        timings["placement_s"] = time.time() - t2
        verts = dense = None
        need = T * 18056 * 3 * 4 + (1 << 30)  # the (T, V, 3) float32 surface plus fitting/blocks
        if o["vertices"] and self.paths.get("soma_template") and available_ram() < need:
            info["notes"].append(f"vertices skipped: {need / GIB:.1f} GiB of free RAM needed")
        elif o["vertices"] and self.paths.get("soma_template"):
            report("Fitting the SOMA surface", 0.98)
            t3 = time.time()
            verts, dense = self._surface(pose, cancel)
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            timings["surface_s"] = time.time() - t3
        elif o["vertices"]:
            info["notes"].append("vertices skipped: no soma_template path")
        result = self._result(pose, fit, raw, cam, info, raw_boxes, fps, o, timings, verts, dense)
        timings["total_s"] = time.time() - t0
        result.meta["timings"] = {k: round(v, 4) for k, v in timings.items()}
        self.last_run = dict(result.meta)
        report("Done", 1.0)
        return result

    def sam_offload_park(self):
        """Low Memory between stages: the non-block SAM weights also go to the CPU while the generator runs."""
        if self.offload is not None:
            self.offload.close()
            self.offload = None
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _features(self, frames, raw_boxes, fps, o, report, cancel):
        from .hand_sampling import interpolate_hands, sample_indices
        from .sam_batch import choose_batch_size, extract_bounded
        T = len(raw_boxes)
        source = _FrameSource(frames).open()
        first = None
        for item in source:
            first = np.asarray(item[1] if isinstance(item, tuple) else item)
            break
        if first is None or first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
            raise ValueError("frames must be uint8 RGB (H, W, 3) arrays")
        H, W = first.shape[:2]
        boxes = fill_boxes(raw_boxes, W, H)
        focal = math.hypot(W, H)
        k = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], np.float32)
        placement_frames = max(1, round(fps)) if o["original_fps"] else 30
        hand_samples = sample_indices(T, o["hand_sampling"] == 4)
        if o["batch"]:
            batch = o["batch"]
        else:
            # Low Memory measures what is left after the block offload: the per-frame activations are small next to
            # the streamed ViT blocks, so several frames share each upload (RGB MoCap used one frame per batch here)
            free, total = torch.cuda.mem_get_info(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            cached = max(0, torch.cuda.memory_reserved(self.device) - allocated)
            reserve = (600 + (100 if total > 15 * GIB else 0)) * 1024 ** 2 if os.name == "nt" else 400 * 1024 ** 2
            batch = choose_batch_size(T, W, H, max(0, free + cached - reserve), available_ram(),
                                      enabled=True, low_memory=False, gpu_crops=o["gpu_crops"])
        extractor = types.SimpleNamespace(estimator=self.estimator, _flow_fast_collectors=self._collectors)
        tokens = torch.empty((T, 3072), dtype=torch.float32)
        anchors = []
        limit = batch
        notes = []

        def emit(kind, message="", **kw):
            notes.append(message)
            self.log(f"[FlowHMR] {message}")

        def frame_iter():
            yield first
            for item in source:
                yield item[1] if isinstance(item, tuple) else item

        intr = torch.from_numpy(k[None])
        done = 0
        for begin, images in _prefetch(frame_iter(), T, batch, cancel):
            count = len(images)
            if any(im.shape != first.shape for im in images):
                raise ValueError("All frames must have the same size")
            sel = (hand_samples[(hand_samples >= begin) & (hand_samples < begin + count)] - begin).tolist()
            values, outputs, limit = extract_bounded(extractor, images, boxes[begin:begin + count], intr,
                                                     gpu_crops=o["gpu_crops"], placement=begin < placement_frames,
                                                     limit=min(limit, batch), emit=emit,
                                                     hand_indices=sel if o["hand_sampling"] == 4 else None)
            if values.shape != (count, 3072) or not torch.isfinite(values).all():
                raise ValueError(f"Body/hand feature extraction failed at frame {begin + 1}")
            tokens[begin:begin + count] = values.float()
            for off, person in enumerate(outputs):
                idx = begin + off
                if idx >= min(T, placement_frames):
                    break
                pelvis = person["pred_keypoints_3d"][[9, 10]].mean(0) + person["pred_cam_t"]  # MHR70 hips, metres
                if np.isfinite(pelvis).all() and pelvis[2] > .05:
                    anchors.append([idx, *pelvis.tolist()])
            done = begin + count
            report(f"Body and hand features {done}/{T}", 0.85 * done / T)
        if done != T:
            raise ValueError(f"Expected {T} frames (one per box row), got {done}")
        if o["hand_sampling"] == 4:
            interpolate_hands(tokens, hand_samples)
        if not torch.isfinite(tokens).all():
            raise ValueError("Invalid interpolated FlowHMR features")
        if not anchors:
            raise ValueError("No valid SAM placement anchors in the first second")
        return tokens, anchors, dict(width=W, height=H, K=k, batch=batch, final_batch=limit, notes=notes,
                                     hand_frames=int(len(hand_samples)), boxes=boxes)

    @torch.inference_mode()
    def _generate(self, tokens, camera_rt_yup, fps, seed):
        from .camera import relative_camera
        n = len(tokens)
        self.flow.fps = float(fps)
        relative = relative_camera(torch.as_tensor(camera_rt_yup, dtype=torch.float32))
        features = dict(feature=tokens[None].float().to(self.device),
                        camera_R=relative[:, :3, :3].reshape(1, n, 9).to(self.device))
        if self.flow_dtype == torch.float32:
            result = self.flow.generate(feature=features, seeds=[seed], length=n, cfg_scale=1.)
        else:
            with torch.autocast("cuda", dtype=self.flow_dtype):
                result = self.flow.generate(feature=features, seeds=[seed], length=n, cfg_scale=1.)
        raw = {k: result[k][0].float().cpu().numpy() for k in ("rot6d", "shapes", "pelvis_world", "foot_contacts")}
        if raw["foot_contacts"].shape != (n, 4) or not all(np.isfinite(v).all() for v in raw.values()):
            raise ValueError("FlowHMR produced invalid motion")
        return raw

    def _surface(self, pose, cancel):
        """RGB MoCap's calibrated SOMA MID preview surface for this actor, posed per frame (T, 18056, 3) float32,
        and its dense skin weights (V, 77)."""
        from .soma.surface import fit_surface, skin_frames
        skin, weights, _ = fit_surface(pose["bind"], self.paths["soma_template"])
        return skin_frames(skin, weights, pose["bind"], pose["positions"], pose["rotations"],
                           cancel=None if cancel is None else cancel.is_set), weights

    @staticmethod
    def _sparse_skin(dense):
        """Dense (V, 77) weights as the rig's (V, K) influences, K = the most any vertex has (nothing is cut).
        The surface is linear blend skinning with world @ inv(rest), so exports re-skin and invert it exactly."""
        k = max(1, int((np.asarray(dense) > 0).sum(1).max()))
        order = np.argsort(-dense, axis=1, kind="stable")[:, :k]
        w = np.take_along_axis(dense, order, 1).astype(np.float32)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        return np.where(w > 0, order, 0).astype(np.int16), w

    def _result(self, pose, fit, raw, cam, info, raw_boxes, fps, o, timings, verts=None, dense=None) -> MotionResult:
        from .soma import assets
        from .soma.motion import display_tails
        bind, basis = pose["bind"], pose["basis"]
        T = len(pose["positions"])
        rest = np.zeros((77, 4, 4), np.float32)
        rest[:, :3, :3], rest[:, :3, 3], rest[:, 3, 3] = basis, bind, 1
        world = np.zeros((T, 77, 4, 4), np.float32)
        world[..., :3, :3] = pose["rotations"] @ basis
        world[..., :3, 3] = pose["positions"]
        world[..., 3, 3] = 1
        rig = SomaRig(names=np.asarray(pose["names"]), parents=np.asarray(pose["parents"], np.int32),
                      rest=rest, ends=display_tails(bind, pose["parents"]).astype(np.float32),
                      faces=np.asarray(assets.extra("soma_faces")).astype(np.uint32),
                      **(dict(zip(("skin_joints", "skin_weights"), self._sparse_skin(dense))) if dense is not None else {}))
        # OpenCV world->camera of the fixed camera in the placed WV world: p_cam = R (p - [0, h, 0])
        R = np.asarray(fit["camera_rotation"][0], np.float64)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = -R @ np.array([0.0, fit["camera_height"], 0.0])
        camera = {"mode": "static", "K": info["K"].astype(np.float32), "world_to_cam": w2c,
                  "width": int(info["width"]), "height": int(info["height"])}
        params = {"rot6d": raw["rot6d"].astype(np.float32), "shapes": raw["shapes"].astype(np.float32),
                  "pelvis_world": raw["pelvis_world"].astype(np.float32),
                  "foot_contacts": raw["foot_contacts"].astype(np.float32),
                  "placement_rotation": np.asarray(fit["rotation"], np.float32),
                  "placement_offset": np.asarray(fit["offset"], np.float32)}
        result = MotionResult(
            rig=rig, world=world, fps=float(fps), vertices=verts, frame_index=np.arange(T, dtype=np.int64), params=params,
            camera=camera, person={"id": 0, "label": "person", "boxes": raw_boxes.astype(np.float32),
                                   "boxes_filled": info["boxes"].astype(np.float32)},
            meta={"engine": "flowhmr", "version": VERSION, "precision": self.precision,
                  "flow_dtype": str(self.flow_dtype).replace("torch.", ""),
                  "backbone_dtype": str(self.backbone_dtype).replace("torch.", ""),
                  "options": o, "image_batch": info["batch"], "final_batch": info["final_batch"],
                  "hand_frames": info["hand_frames"], "camera_height_m": float(fit["camera_height"]),
                  "anchor_residual_m": fit["anchor_residual_m"], "notes": info["notes"],
                  "files": {k: os.path.basename(str(v)) for k, v in self.paths.items()}})
        result.validate()
        return result


class _FrameSource:
    """A list/array (re-iterable), a callable returning a fresh iterable, or a one-shot iterable."""

    def __init__(self, frames):
        self.frames = frames

    def open(self):
        f = self.frames
        return iter(f()) if callable(f) else iter(f)


def _prefetch(frames, T, chunk, cancel, depth: int = 2):
    """Yield (start, [frame, ...]) chunks of ``chunk`` frames read on a worker thread (bounded queue)."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def work():
        try:
            items, start = [], 0
            for t, f in enumerate(frames):
                if t >= T or stop.is_set():
                    break
                if cancel is not None and cancel.is_set():
                    q.put(Cancelled())
                    return
                items.append(np.ascontiguousarray(f))
                if len(items) == chunk:
                    q.put((start, items))
                    start, items = start + chunk, []
            if items:
                q.put((start, items))
            q.put(None)
        except BaseException as e:  # noqa: BLE001 - surfaced in the consumer
            q.put(e)

    th = threading.Thread(target=work, name="flowhmr-frames", daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            yield item
    finally:
        stop.set()
        while th.is_alive():
            try:
                q.get_nowait()
            except queue.Empty:
                th.join(0.05)


__all__ = ["FlowHmrEngine", "Cancelled", "fill_boxes"]
