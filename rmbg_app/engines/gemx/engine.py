# Our own orchestration of the vendored GEM-X modules (NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/inference/body_video.py and gem/motion/pipeline.py flow; toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/gemx_pipeline.py fixed-camera policy, batches and floor offset).
"""GEM-X engine: fixed-camera video of one person -> SOMA Native77 motion (body + fingers) and MID surface.

    eng = GemxEngine(device="cuda", log=print)
    eng.load({"detector": ".../gemx/gemx_vitpose77_fp16.safetensors", "pose": ".../gemx/gemx_pose_body_fp16.safetensors",
              "motion": ".../gemx/gemx_motion_native77_fp16.safetensors", "soma": ".../gemx/soma_mid.safetensors"},
             precision="fp16")
    result = eng.reconstruct(frames, fps=30.0, boxes=boxes_xyxy, options={"smoothing": "normal"},
                             progress=lambda msg, frac: ..., cancel=threading.Event())
    result.save("take.npz")   # rmbg_app.mocap.result.MotionResult

Frames are uint8 RGB (H, W, 3) at 30 fps (the engine's working rate), as a list, an iterable or a callable that
returns a fresh iterable. Boxes are the person's (T, 4) xyxy boxes from the app's SAM 3.1 track (NaN rows where
the person is not visible); without boxes the engine tracks "person" with SAM 3.1 itself (paths["sam3"] or
options["sam3_engine"]), which needs a re-iterable frame source.

One pass over the frames runs both image models (Native77 keypoints with flip test, Pose tokens), then the
temporal Motion model, optional smoothing, and SOMA evaluation in chunks. RAM and VRAM stay bounded: per frame
only the keypoints, the token and the result (world transforms, optional vertices) are kept.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
import torch

from ...mocap.result import MotionResult, SomaRig
from . import boxes as box_utils
from .detector import Native77, crop_native77, decode_heatmaps, normalize_native77
from .motion import MotionNet, bbox_info, decode, rollout_world, transl_full_cam
from .pose_features import PoseFeatures, cliff_condition, crop_pose, normalize_pose
from .smoothing import LEVELS as SMOOTHING_LEVELS
from .smoothing import smooth_parameters
from .soma import SomaBody

ProgressFn = Optional[Callable[[str, float], None]]
SMOOTHING = ("off", "weak", "normal", "strong")
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
VIT_LINEARS = (".attn.qkv", ".attn.proj", ".mlp.w12", ".mlp.w3")


class Cancelled(Exception):
    pass


def _load_safetensors(path: str) -> dict:
    from safetensors.torch import load_file
    return load_file(path)


def _file_half(path: str) -> torch.dtype:
    """The half dtype of a safetensors file's floating tensors (FP16 if it has none)."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            dt = {"F16": torch.float16, "BF16": torch.bfloat16}.get(sl.get_dtype())
            if dt is not None:
                return dt
    return torch.float16


def _is_vit_linear(name: str, module) -> bool:
    return name.startswith("backbone.blocks.") and name.endswith(VIT_LINEARS)


def fit_static_camera(w2c, Hc, Hw, observed=None, min_spread_m: float = 0.5):
    """The best-fit fixed camera of one person (rotation mean projected to SO(3), translation least squares) from
    their per-frame cameras ``w2c`` (T,4,4) and the camera / world Hips transforms ``Hc`` / ``Hw`` (T,4,4); float64
    torch. Returns (static (4,4), number of frames used).

    Only frames where the person was seen count (``observed``; boxes the app filled in while they were out of the
    shot give cameras 100-200 m away), and of those only the ones whose camera centre is near the median centre (a
    person half out of the frame gives a wild camera): averaged in, they put a second person of a scene 60 m away
    from the first (two men, one walks out at 8.5 s)."""
    T = int(w2c.shape[0])
    sel = torch.ones(T, dtype=torch.bool)
    if observed is not None:
        obs = torch.as_tensor(np.asarray(observed, bool).reshape(-1)[:T])
        if len(obs) == T and int(obs.sum()) > 0:
            sel = obs
    idx = torch.nonzero(sel).flatten()
    eye = -(w2c[:, :3, :3].transpose(1, 2) @ w2c[:, :3, 3:4])[..., 0]
    ok = torch.isfinite(eye).all(1)
    idx = idx[ok[idx]] if bool(ok[idx].any()) else idx
    if len(idx) >= 3:
        d = (eye[idx] - eye[idx].median(0).values).norm(dim=-1)
        near = d <= max(min_spread_m, 3.0 * float(d.median()))
        idx = idx[near]
    U, _, Vh = torch.linalg.svd(w2c[idx, :3, :3].mean(0))
    Rs = U @ Vh
    if torch.linalg.det(Rs) < 0:
        U[:, -1] *= -1
        Rs = U @ Vh
    ts = (Hc[idx, :3, 3] - (Rs @ Hw[idx, :3, 3].T).T).mean(0)
    static = torch.eye(4, dtype=torch.float64)
    static[:3, :3], static[:3, 3] = Rs, ts
    return static, len(idx)


class GemxEngine:
    FPS = 30.0
    MIN_FRAMES = 4
    MAX_FRAMES = 1800  # 60 s at 30 fps, as RGB MoCap; options["max_frames"] raises it (memory stays bounded)

    def __init__(self, device: str = "cuda", log: Callable[[str], None] = print):
        self.device = torch.device(device)
        self.log = log
        self.detector: Optional[Native77] = None
        self.pose: Optional[PoseFeatures] = None
        self.motion: Optional[MotionNet] = None
        self.body: Optional[SomaBody] = None
        self.precision: Optional[str] = None
        self.dtype = torch.float32
        self.paths: dict = {}
        self.load_seconds = 0.0
        self._sam3 = None
        self._graphs: Optional[_Graphs] = None  # CUDA graphs of the two image models, per batch size
        self._graphs_failed = False
        self.last_run: dict = {}  # intermediates of the last clip (keypoints, tokens, crops, raw params)

    # ------------------------------------------------------------------ lifecycle
    @property
    def loaded(self) -> bool:
        return self.detector is not None

    def load(self, paths: dict, precision: str = "fp16"):
        """paths: {"detector", "pose", "motion", "soma"} hosted safetensors; optional "detector_int8", "pose_int8"
        (complete INT8 ConvRot image models) and "sam3": {"model", "tokenizer"} for the box fallback.
        precision: fp32 | fp16 | bf16 | int8 for the two ViT-H image models (Motion and SOMA always run in FP32).
        FP16 is the default: on the test clip it stays within 0.5 mm (mean) of FP32, BF16 drifts ~4 mm.
        Fallbacks: CPU -> FP32; no BF16 (SM < 8.0) -> FP16; no INT8 kernels or files -> FP16. INT8 runs its
        non-quantized layers in the half dtype stored in the INT8 files (FP16; BF16 files become FP16 on SM < 8.0)."""
        t0 = time.time()
        self.unload()
        precision = (precision or "fp16").lower()
        if precision not in ("fp32", "bf16", "fp16", "int8"):
            raise ValueError(f"unknown precision {precision!r}")
        cuda = self.device.type == "cuda"
        bf16_ok = not cuda or torch.cuda.is_bf16_supported()
        if not cuda:
            if precision != "fp32":
                self.log("[GEM-X] CPU: using FP32")
            precision = "fp32"
        elif precision == "bf16" and not bf16_ok:
            self.log("[GEM-X] BF16 is not supported on this GPU; using FP16")
            precision = "fp16"
        if precision == "int8":
            from .. import int8_convrot as q8
            ok, why = q8.int8_supported(self.device)
            if not ok or not paths.get("detector_int8") or not paths.get("pose_int8"):
                self.log(f"[GEM-X] INT8 unavailable ({why if not ok else 'no INT8 files'}); using FP16")
                precision = "fp16"
        self.precision = precision
        if precision == "int8":
            self.dtype = _file_half(paths["detector_int8"])
            if self.dtype == torch.bfloat16 and not bf16_ok:
                self.dtype = torch.float16
        else:
            self.dtype = _DTYPES[precision]
        self.paths = dict(paths)
        self.detector = self._load_image_model(Native77, paths, "detector", precision == "int8")
        self.pose = self._load_image_model(PoseFeatures, paths, "pose", precision == "int8")
        motion = MotionNet()
        motion.load_state_dict({k: v.float() for k, v in _load_safetensors(paths["motion"]).items()}, strict=True)
        self.motion = motion.to(self.device).eval()
        self.body = SomaBody.load(paths["soma"], self.device).eval()
        if cuda:
            torch.cuda.synchronize(self.device)
        self.load_seconds = time.time() - t0
        self.log(f"[GEM-X] loaded ({self.precision}) in {self.load_seconds:.1f}s")

    def _load_image_model(self, cls, paths, key, int8: bool):
        with torch.device("meta"):
            model = cls()
        if int8:
            from .. import int8_convrot as q8
            sd = _load_safetensors(paths[key + "_int8"])
            periods = sd["backbone.rope_embed.periods"].float()
            sd = {k: (v.to(self.dtype) if v.is_floating_point() and not k.endswith("weight_scale") else v)
                  for k, v in sd.items()}
            q8.load_quantized(model, sd, compute_dtype=self.dtype, strict=True, assign=True)
        else:
            sd = _load_safetensors(paths[key])
            periods = sd["backbone.rope_embed.periods"].float()
            sd = {k: v.to(self.dtype) if v.is_floating_point() else v for k, v in sd.items()}
            model.load_state_dict(sd, strict=True, assign=True)
        model = model.to(self.device).eval()
        model.backbone.rope_embed.periods = periods.to(self.device)  # rotary periods stay exact
        return model

    def drop_graphs(self):
        """Free the captured CUDA graphs and their memory pool (they are captured again on the next clip)."""
        self._graphs = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def unload(self):
        self._graphs = None
        self.detector = self.pose = self.motion = self.body = None
        self.last_run = {}
        if self._sam3 is not None:
            self._sam3.unload()
            self._sam3 = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ reconstruction
    def reconstruct(self, frames, fps: float = 30.0, boxes=None, options: Optional[dict] = None,
                    progress: ProgressFn = None, cancel: Optional[threading.Event] = None) -> MotionResult:
        """options: smoothing off|weak|normal|strong (default off), batch (image batch; default 4, 1 with
        low_memory or < 5 GiB free VRAM), low_memory (bool), floor ("auto" = lowest surface point of most frames on
        y=0, RGB MoCap's rule; "off"; or a number of metres added to Y), vertices (bool, default True),
        max_frames (default 1800), sam3_engine (a loaded SAM3Engine for the box fallback).
        TF32 is switched off for the call (other engines enable it process-wide): the SOMA geometry and the
        world rollout need true FP32 matrix products."""
        with _exact_fp32(), torch.inference_mode():
            return self._reconstruct(frames, fps, boxes, options, progress, cancel)

    def _reconstruct(self, frames, fps, boxes, options, progress, cancel) -> MotionResult:
        if not self.loaded:
            raise RuntimeError("GemxEngine.load() first")
        o = dict(options or {})
        level = o.get("smoothing", "off")
        if level not in SMOOTHING:
            raise ValueError(f"smoothing must be one of {SMOOTHING}")
        if abs(float(fps) - self.FPS) > 1e-3:
            raise ValueError(f"GEM-X runs on {self.FPS:g} fps frames; resample the clip to {self.FPS:g} fps first")
        max_frames = int(o.get("max_frames", self.MAX_FRAMES))
        report = progress or (lambda msg, frac: None)
        t_start = time.time()
        timings = {}
        source = _FrameSource(frames)

        # ---- boxes
        if boxes is None:
            t0 = time.time()
            boxes = self._sam3_boxes(source, o, cancel, report)
            timings["sam3_boxes_s"] = round(time.time() - t0, 3)
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        T = len(boxes)
        if not self.MIN_FRAMES <= T <= max_frames:
            raise ValueError(f"GEM-X needs {self.MIN_FRAMES}-{max_frames} frames at 30 fps (got {T})")

        # ---- image models (one pass)
        batch = self._batch_size(o)
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if (o.get("cuda_graphs", True) and self.device.type == "cuda" and not self._graphs_failed
                and self._graphs is None):
            self._graphs = _Graphs(self.device)
        elif not o.get("cuda_graphs", True):
            self.drop_graphs()
        base = 0.1 if "sam3_boxes_s" in timings else 0.0  # progress after the SAM 3.1 fallback
        kp2d, tokens, xys, xyxy, observed, (W, H), batch = self._image_pass(
            source, boxes, batch, cancel, lambda m, f: report(m, base + (1 - base / 0.85) * f))
        timings["images_s"] = round(time.time() - t0, 3)
        K = torch.tensor([[math.hypot(W, H), 0, W / 2], [0, math.hypot(W, H), H / 2], [0, 0, 1]], dtype=torch.float32)

        # ---- temporal motion
        report("Predicting SOMA motion", 0.86)
        t0 = time.time()
        world_p, cam_p = self._motion(kp2d, tokens, xys, K)
        timings["motion_s"] = round(time.time() - t0, 3)
        params = dict(world_p)
        self.last_run = {"kp2d": kp2d, "tokens": tokens.numpy(), "xys": xys, "world_params": dict(world_p),
                         "cam_params": dict(cam_p)}
        if level != "off":
            report("Smoothing body motion", 0.88)
            t0 = time.time()
            sm = smooth_parameters(params, self.body.public_names[1:], level, self.FPS)
            params.update(sm)
            timings["smoothing_s"] = round(time.time() - t0, 3)

        # ---- SOMA geometry
        t0 = time.time()
        rig, world, verts, offset, ident = self._geometry(params, o, cancel, report)
        timings["geometry_s"] = round(time.time() - t0, 3)
        camera, cam_stats = self._camera(cam_p, ident, world, K, W, H, kp2d, observed)
        if self.device.type == "cuda":
            timings["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 3)
        timings["total_s"] = round(time.time() - t_start, 3)
        report("Done", 1.0)
        return MotionResult(
            rig=rig, world=world, fps=self.FPS, vertices=verts, frame_index=np.arange(T, dtype=np.int64),
            params={k: np.asarray(v, np.float32) for k, v in params.items()},
            camera=camera,
            person={"id": 0, "label": "person", "boxes": xyxy, "observed": observed, "crops_xys": xys},
            meta={"engine": "gemx", "precision": self.precision, "image_batch": batch, "smoothing": level,
                  "vertical_offset_m": offset, "units": "metres", "axes": "y-up (native SOMA)",
                  "transforms": "joint-to-world", "geometry": "soma-mid-correctives",
                  "params_convention": "native SOMA world params used for the geometry (after smoothing, before "
                                       "the vertical offset); scale_params = [1, local56]",
                  "camera_convention": "OpenCV (x right, y down, z forward): uv ~ K @ (world_to_cam[t] @ X); "
                                       "per frame because GEM-X's world trajectory drifts against the fixed camera",
                  "timings": timings, **cam_stats})

    # ------------------------------------------------------------------ stages
    def _batch_size(self, o) -> int:
        if o.get("batch"):
            return max(1, int(o["batch"]))
        if o.get("low_memory"):
            return 1
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            if free < 5 * 2 ** 30:  # RGB MoCap's memory-pressure rule
                return 1
            if free >= 8 * 2 ** 30:  # ours: batch 16 measured ~15% faster than 4 for +0.6 GiB
                return 16
        return 4

    def _sam3_boxes(self, source, o, cancel, report):
        sam3 = o.get("sam3_engine")
        if sam3 is None:
            spec = self.paths.get("sam3")
            if not spec:
                raise ValueError("No person boxes: pass boxes from the SAM 3.1 track (or load paths['sam3']).")
            if self._sam3 is None:
                from ..sam3 import SAM3Engine
                self._sam3 = SAM3Engine(str(self.device), log=self.log)
                self._sam3.load(spec, precision="fp16" if self.precision != "fp32" else "fp32")
            sam3 = self._sam3
        report("Tracking the person (SAM 3.1)", 0.0)
        out = box_utils.sam3_person_boxes(sam3, source.open(), cancel=cancel,
                                          progress=lambda m, f: report(m, 0.1 * f))
        if sam3 is self._sam3:  # free its memory for the image models
            self._sam3.unload()
            self._sam3 = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return out

    def _image_pass(self, source, boxes, batch, cancel, report):
        T = len(boxes)
        kp2d = np.zeros((T, 77, 3), np.float32)
        tokens = torch.zeros((T, 1024), dtype=torch.float32)
        state = {}

        def prepare(t, frame):
            if "WH" not in state:
                H, W = frame.shape[:2]
                state["WH"] = (W, H)
                state["xyxy"], state["xys"], state["observed"] = box_utils.crop_boxes(boxes, W, H)
            if frame.shape[:2] != (state["WH"][1], state["WH"][0]) or frame.dtype != np.uint8 or frame.ndim != 3:
                raise ValueError("frames must be uint8 RGB (H, W, 3) of one size")
            box = state["xys"][t]
            return crop_native77(frame, box, normalize=False), crop_pose(frame, box, normalize=False)

        def finish(p):  # CPU side of a launched batch, overlapped with the next batch on the GPU
            s0, n, maps_h, tok_h, event = p
            if event is not None:
                event.synchronize()
            kp2d[s0:s0 + n] = decode_heatmaps(maps_h[:n].numpy(), state["xys"][s0:s0 + n])
            tokens[s0:s0 + n] = tok_h[:n]

        pending = None
        done = 0
        for start, items in _prefetch(source.open(), T, max(batch, 4), prepare, cancel):
            n = len(items)
            det = torch.from_numpy(np.stack([a for a, _ in items]))
            pos = torch.from_numpy(np.stack([b for _, b in items]))
            i = 0
            while i < n:
                j = min(n, i + batch)
                try:
                    launched = self._launch_images(det[i:j], pos[i:j], state["xys"][start + i:start + j],
                                                   state["WH"], batch)
                except torch.cuda.OutOfMemoryError:
                    if batch == 1:
                        raise
                    if pending is not None:
                        finish(pending)
                        pending = None
                    self.drop_graphs()
                    batch = max(1, batch // 2)
                    self.log(f"[GEM-X] CUDA out of memory; retrying with image batch {batch}")
                    continue
                if pending is not None:
                    finish(pending)
                pending = (start + i, j - i) + launched
                i = j
            done = start + n
            report("Reading body pose from the frames", 0.85 * done / T)
        if pending is not None:
            finish(pending)
        if done < T:
            raise ValueError(f"the clip has {done} frames but {T} boxes")
        return kp2d, tokens, state["xys"], state["xyxy"], state["observed"], state["WH"], batch

    def _det_fn(self, crops_u8):
        return self.detector(normalize_native77(crops_u8).to(self.dtype))

    def _pose_fn(self, crops_u8, cliff):
        return self.pose(normalize_pose(crops_u8).to(self.dtype), cliff).float()

    def _launch_images(self, det, pos, xys, WH, batch):
        """Queue both image models on one batch of uint8 crops; returns host buffers + a completion event."""
        dev = self.device
        cuda = dev.type == "cuda"
        n = det.shape[0]
        graphs = self._graphs if cuda else None
        if graphs is not None and n < batch:  # one captured shape per batch size: pad the last batch
            det = torch.cat((det, det[-1:].expand(batch - n, *det.shape[1:])))
            pos = torch.cat((pos, pos[-1:].expand(batch - n, *pos.shape[1:])))
            xys = np.concatenate((xys, np.repeat(xys[-1:], batch - n, 0)))
        W, H = WH
        K = torch.tensor([[math.hypot(W, H), 0, W / 2], [0, math.hypot(W, H), H / 2], [0, 0, 1]], dtype=torch.float32)
        cliff = cliff_condition(torch.from_numpy(np.ascontiguousarray(xys)), K)
        if cuda:
            det, pos, cliff = (x.pin_memory().to(dev, non_blocking=True) for x in (det, pos, cliff))
        maps = tok = None
        if graphs is not None:
            try:
                maps = graphs.run("det", self._det_fn, det)
                tok = graphs.run("pose", self._pose_fn, pos, cliff)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:  # pragma: no cover - driver specific
                self.log(f"[GEM-X] CUDA graphs unavailable ({str(exc)[:160]}); running eagerly")
                self._graphs_failed = True
                self.drop_graphs()
                maps = tok = None
        if maps is None:
            maps = self._det_fn(det)
            tok = self._pose_fn(pos, cliff)
        if not cuda:
            return maps.cpu(), tok.cpu(), None
        maps_h = torch.empty(maps.shape, dtype=maps.dtype, pin_memory=True)
        tok_h = torch.empty(tok.shape, dtype=tok.dtype, pin_memory=True)
        maps_h.copy_(maps, non_blocking=True)
        tok_h.copy_(tok, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return maps_h, tok_h, event

    @torch.inference_mode()
    def _motion(self, kp2d, tokens, xys, K):
        dev = self.device
        T = len(kp2d)
        kp = torch.from_numpy(kp2d).to(dev)[None]
        box = torch.from_numpy(xys).to(dev)[None]
        Kd = K.to(dev).expand(1, T, 3, 3)
        center, size = box[..., :2], box[..., 2:]
        xy, conf = kp[..., :2], kp[..., 2]
        lower, upper = center - size / 2, center + size / 2
        outside = ((xy[..., 0] < lower[..., None, 0]) | (xy[..., 0] > upper[..., None, 0])
                   | (xy[..., 1] < lower[..., None, 1]) | (xy[..., 1] > upper[..., None, 1]))
        obs = torch.cat((2 * (xy - center.unsqueeze(-2)) / size.unsqueeze(-2), (conf * ~outside)[..., None]), -1)
        angvel = torch.tensor([1.0, 0, 0, 0, 1.0, 0], device=dev).expand(1, T, 6)  # fixed camera
        positions = ((torch.arange(T, dtype=torch.float64, device=dev) / self.FPS) * self.FPS).float()[None]
        sample, pred_cam, _ = self.motion(obs, bbox_info(box, Kd), angvel, tokens.to(dev)[None], positions)
        d = decode(sample, self.motion.stats_mean, self.motion.stats_std)
        transl_c = transl_full_cam(pred_cam, box, Kd)
        orient_w, transl_w = rollout_world(d["global_orient_gv"], d["local_transl_vel"], d["global_orient"], angvel)
        common = {"body_pose": d["body_pose"][0], "identity_coeffs": d["identity_coeffs"][0],
                  "scale_params": d["scale_params"][0]}
        world = {"global_orient": orient_w[0], "transl": transl_w[0], **common}
        cam = {"global_orient": d["global_orient"][0], "transl": transl_c[0]}
        return ({k: v.float().cpu().numpy() for k, v in world.items()},
                {k: v.float().cpu().numpy() for k, v in cam.items()})

    @torch.inference_mode()
    def _geometry(self, params, o, cancel, report, chunk: int = 64):
        body = self.body
        dev = self.device
        T = len(params["global_orient"])
        ident = body.prepare(torch.from_numpy(params["identity_coeffs"][0]).to(dev),
                             torch.from_numpy(params["scale_params"][0]).to(dev))
        z = torch.zeros(1, 3, device=dev)
        rest_t, neutral = body.pose(ident, z, torch.zeros(1, 228, device=dev), z)
        rest = rest_t[0, 1:].cpu().numpy()
        neutral = neutral[0].cpu().numpy()
        rest[:, 1, 3] -= neutral[:, 1].min()
        parents = (body.public_parents[1:].cpu().numpy() - 1).astype(np.int32)
        ends = np.tile(np.array([0., .02, 0.], np.float32), (77, 1))
        for i, p in enumerate(parents):
            if p >= 0:
                ends[i] = .35 * (rest[i, :3, 3] - rest[p, :3, 3])
        skin_j = (body.public_skin_idx.cpu().numpy() - 1).clip(0).astype(np.int16)  # virtual Root -> Hips
        skin_w = body.public_skin_w.cpu().numpy().astype(np.float32)
        skin_w = skin_w / np.maximum(skin_w.sum(1, keepdims=True), 1e-8)
        rig = SomaRig(names=np.asarray(body.public_names[1:]), parents=parents, rest=rest.astype(np.float32),
                      ends=ends, faces=body.faces.cpu().numpy().astype(np.uint32),
                      skin_joints=skin_j, skin_weights=skin_w)
        want_vertices = bool(o.get("vertices", True))
        floor = o.get("floor", "auto")
        need_vertices = want_vertices or floor == "auto"
        world = np.empty((T, 77, 4, 4), np.float32)
        verts = np.empty((T, body.V, 3), np.float32) if want_vertices else None
        lowest = np.empty(T, np.float32)
        tensors = {k: torch.from_numpy(np.ascontiguousarray(params[k])) for k in ("global_orient", "body_pose", "transl")}
        for a in range(0, T, chunk):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            b = min(T, a + chunk)
            tr, v = body.pose(ident, tensors["global_orient"][a:b].to(dev), tensors["body_pose"][a:b].to(dev),
                              tensors["transl"][a:b].to(dev), vertices=need_vertices)
            w = tr[:, 1:]
            R = w[..., :3, :3]
            eye = torch.eye(3, device=dev)
            if (not torch.isfinite(w).all() or (R @ R.mT - eye).abs().max() > 1e-4
                    or (torch.linalg.det(R) - 1).abs().max() > 1e-4):
                raise ValueError("GEM-X produced invalid native pose or geometry.")
            world[a:b] = w.cpu().numpy()
            if v is not None:
                if not torch.isfinite(v).all():
                    raise ValueError("GEM-X produced invalid native pose or geometry.")
                lowest[a:b] = v[..., 1].amin(1).cpu().numpy()
                if verts is not None:
                    verts[a:b] = v.cpu().numpy()
            report("Evaluating SOMA bones and surface", 0.9 + 0.1 * b / T)
        if floor == "auto":
            offset = -float(np.percentile(lowest, 5))  # one floor offset for the clip, as RGB MoCap
        elif floor in ("off", None):
            offset = 0.0
        else:
            offset = float(floor)
        world[:, :, 1, 3] += offset
        if verts is not None:
            verts[:, :, 1] += offset
        return rig, world, verts, offset, ident

    @torch.inference_mode()
    def _camera(self, cam_p, ident, world, K, W, H, kp2d, observed=None):
        """Per-frame world->camera from the camera-space and world-space Hips transforms (same body pose)."""
        body, dev = self.body, self.device
        go = torch.from_numpy(cam_p["global_orient"]).to(dev)
        # camera-space Hips transforms from the same SOMA evaluation (the Hips only depend on Root, orient, transl)
        tr, _ = body.pose(ident, go, torch.zeros(len(go), 228, device=dev),
                          torch.from_numpy(cam_p["transl"]).to(dev), vertices=False)
        Hc = tr[:, 1].double().cpu()
        Hw = torch.from_numpy(world[:, 0]).double()
        w2c = Hc @ torch.linalg.inv(Hw)
        static, used = fit_static_camera(w2c, Hc, Hw, observed)
        joints = torch.from_numpy(world[:, :, :3, 3]).double()
        hom = torch.cat((joints, torch.ones_like(joints[..., :1])), -1)
        Kd = K.double()

        def reproj(M):
            pc = torch.einsum("tij,tnj->tni" if M.ndim == 3 else "ij,tnj->tni", M, hom)[..., :3]
            uv = torch.einsum("ij,tnj->tni", Kd, pc)
            return uv[..., :2] / uv[..., 2:3]

        kp = torch.from_numpy(kp2d).double()
        vis = kp[..., 2] > 0.5
        e_frame = (reproj(w2c) - kp[..., :2]).norm(dim=-1)[vis]
        e_static = (reproj(static) - kp[..., :2]).norm(dim=-1)[vis]
        drift = (w2c[:, :3, 3] - w2c[:1, :3, 3]).norm(dim=-1)
        stats = {}
        if e_frame.numel():
            stats = {"reproj_px_per_frame_median": float(e_frame.median()),
                     "reproj_px_per_frame_p95": float(e_frame.quantile(0.95)),
                     "reproj_px_static_median": float(e_static.median()),
                     "camera_translation_drift_max_m": float(drift.max())}
        stats["world_to_cam_static"] = static.float().tolist()
        stats["static_camera_frames"] = int(used)
        camera = {"mode": "static", "K": K.numpy().astype(np.float32), "world_to_cam": w2c.float().numpy(),
                  "width": int(W), "height": int(H)}
        return camera, stats


class _Graphs:
    """CUDA graphs of the image models, one per input shape (= batch size), sharing one memory pool.

    The models run once eagerly on the capture shapes first (lazy tables, kernel selection). Outputs are static
    buffers: the caller copies them out before the next replay of the same graph."""

    def __init__(self, device):
        self.device = device
        self.pool = None
        self.items = {}

    def run(self, name, fn, *xs):
        key = (name,) + tuple((tuple(x.shape), x.dtype) for x in xs)
        item = self.items.get(key)
        if item is None:
            static = [x.clone() for x in xs]
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                fn(*static)
            torch.cuda.current_stream(self.device).wait_stream(side)
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = fn(*static)
            item = self.items[key] = (graph, static, out)
        graph, static, out = item
        for dst, x in zip(static, xs):
            dst.copy_(x, non_blocking=True)
        graph.replay()
        return out


class _exact_fp32:
    """Turn TF32 off for matmul and cuDNN inside the block, then restore the caller's settings.

    Only the allow_tf32 flags the app's other engines use: reading float32_matmul_precision raises in torch 2.13
    once those flags were set ("mix of the legacy and new APIs")."""

    def __enter__(self):
        self.saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.saved


class _FrameSource:
    """A list/array (re-iterable), a callable returning a fresh iterable, or a one-shot iterable."""

    def __init__(self, frames):
        self.frames = frames
        self.used = False

    def open(self):
        f = self.frames
        if callable(f):
            return iter(f())
        if isinstance(f, (list, tuple, np.ndarray)):
            return iter(f)
        if self.used:
            raise ValueError("frames is a one-shot iterator: pass boxes, or a list / callable frame source")
        self.used = True
        return iter(f)


def _prefetch(frames, T, chunk, prepare, cancel, depth: int = 2):
    """Yield (start, [prepare(t, frame) ...]) chunks of ``chunk`` frames, prepared on a worker thread."""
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
                if isinstance(f, tuple):
                    f = f[1]
                items.append(prepare(t, np.asarray(f)))
                if len(items) == chunk:
                    q.put((start, items))
                    start, items = start + chunk, []
            if items:
                q.put((start, items))
            q.put(None)
        except BaseException as e:  # surfaced in the consumer
            q.put(e)

    th = threading.Thread(target=work, name="gemx-frames", daemon=True)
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


__all__ = ["GemxEngine", "Cancelled", "SMOOTHING", "SMOOTHING_LEVELS"]
