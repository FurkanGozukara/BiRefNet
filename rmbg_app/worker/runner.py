"""Job execution inside the GPU worker process.

Pipeline per batch job: decode threads (prefetch) -> GPU inference (BiRefNet batch / RMBG-3.0 staged)
-> matte ops + composition (GPU for large images) -> save threads. Events go to the UI through `emit`.
"""
from __future__ import annotations

import gc
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from .. import catalog, vram
from ..config import MODELS_DIR, TEMP_DIR
from ..settings import AppSettings

Emit = Callable[[dict], None]
VIDEO_HEADROOM_GB = 12.0  # free VRAM a video job gets on 24 GB+ cards before other engines are unloaded


class JobCancelled(Exception):
    pass


def _post_settings(s: AppSettings):
    from ..processing.postprocess import PostSettings

    return PostSettings.from_dict({
        "threshold": s.threshold, "sensitivity": s.sensitivity, "offset_px": s.offset_px, "feather_px": s.feather_px,
        "fill_holes": s.fill_holes, "remove_specks": s.remove_specks, "invert": s.invert,
        "refine_foreground": s.refine_foreground, "refine_radius": s.refine_radius,
        "background": s.background, "bg_color": s.bg_color, "bg_image": s.bg_image or None, "bg_blur": s.bg_blur,
        "shadow": s.shadow, "shadow_opacity": s.shadow_opacity, "crop_to_subject": s.crop_to_subject,
        "crop_padding_pct": s.crop_padding_pct, "square_canvas": s.square_canvas,
        "keep_source_alpha": s.keep_source_alpha, "output_format": s.output_format, "jpg_quality": s.jpg_quality,
        "save_cutout": s.save_cutout, "save_mask": s.save_mask, "save_overlay": s.save_overlay,
    })


def image_files(folder: str, recursive: bool) -> List[Path]:
    from ..processing.postprocess import supported_input_extensions

    exts = {e.lower() for e in supported_input_extensions()}
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)


class Runner:
    def __init__(self, emit: Emit, cancel):
        self.emit = emit
        self.cancel = cancel
        self.birefnet = None
        self.rmbg3 = None
        self.rmbg3_key = None
        self._device = None
        self.video: Dict[str, object] = {}      # video engines: vrmbg3 | sam3 | mam2 | corridorkey_green | _blue
        self.video_keys: Dict[str, tuple] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def log(self, msg: str, job: Optional[str] = None):
        print(msg, flush=True)
        self.emit({"t": "log", "job": job, "msg": msg})

    def check_cancel(self):
        if self.cancel.is_set():
            raise JobCancelled()

    def state(self, job: str, phase: str, msg: str, frac: float = 0.0, eta: Optional[float] = None, **extra):
        self.emit({"t": "state", "job": job, "phase": phase, "msg": msg, "frac": float(frac), "eta": eta, **extra})

    def resolve_precision(self, s: AppSettings, model: catalog.ModelInfo) -> str:
        from ..engines import int8_convrot as q8

        p = s.precision
        if model.family == "rmbg3":
            return "int8" if p in ("auto", "int8") else "bf16"
        if p == "auto" or p not in model.precisions:  # BEN3 / V2 have no INT8 file: their own half precision
            p = model.default_precision
        if p == "int8" and (self.device != "cuda" or not q8.int8_supported()[0]):
            p = "fp16" if self.device == "cuda" else "fp32"
        if self.device != "cuda":
            p = "fp32"
        return p

    @staticmethod
    def te_precision(s: AppSettings) -> str:
        """Qwen3-VL text encoder precision: BF16 on 24 GB+ (fits beside the INT8 DiT, a little closer to BF16
        results), INT8 below."""
        return vram.rmbg3_text_encoder(s.rmbg3_te_precision, s.vram_preset)

    def ensure_files(self, job: str, model_id: str, precision: str, te_precision: str = "int8", offline=False):
        if catalog.resolve(model_id).family == "rmbg3" and self.device == "cuda":
            import torch

            if torch.cuda.get_device_capability()[0] < 8:
                raise RuntimeError("RMBG-3.0 needs an NVIDIA GPU with BF16 support (RTX 30-series, A-series or newer). "
                                   "On this GPU use RMBG-2.0 or a BiRefNet model: they run in FP16 and INT8 here.")
        self.ensure_specs(job, catalog.files_for(model_id, precision, te_precision), offline)

    def ensure_specs(self, job: str, specs, offline=False):
        """Download (resume, SHA-256 verify) the files in ``specs`` that are not ready yet."""
        from ..downloader import DownloadCancelled, ensure_files, is_file_ready

        missing = [sp for sp in specs if not is_file_ready(sp)]
        if not missing:
            return
        total = sum(sp.size for sp in missing)
        msg = f"Downloading {len(missing)} file(s), {total / 1e9:.2f} GB (first use only)"
        print(f"[Download] {msg}: " + ", ".join(Path(sp.path).name for sp in missing), flush=True)
        self.state(job, "download", msg, 0.0)
        last = {"t": 0.0}
        t0 = time.time()

        def prog(d: dict):
            self.emit({"t": "dl", "job": job, **{k: d.get(k) for k in ("file", "done_bytes", "total_bytes",
                                                                       "speed_bps", "eta_s", "phase", "index", "count")}})
            now = time.time()
            if now - last["t"] >= 5.0 and d.get("total_bytes"):
                last["t"] = now
                done, tot = d.get("done_bytes") or 0, d.get("total_bytes") or 1
                spd, eta = (d.get("speed_bps") or 0) / 1e6, d.get("eta_s")
                what = "verifying" if d.get("phase") == "verify" else "downloading"
                print(f"[Download] {what} {d.get('file') or ''} {100 * done / tot:5.1f}% of {tot / 1e9:.2f} GB, "
                      f"{spd:.0f} MB/s" + (f", ~{eta:.0f} s left" if eta else ""), flush=True)

        try:
            ensure_files(missing, progress=prog, cancel=self.cancel, offline=offline)
        except DownloadCancelled:
            print("[Download] cancelled; it resumes where it stopped next time", flush=True)
            raise JobCancelled()
        print(f"[Download] done in {time.time() - t0:.0f} s, SHA-256 verified", flush=True)

    def drop_graphs(self):
        """Every engine captures its CUDA graphs again on next use. Called after any engine unloads or reloads: a
        graph captured while another engine was loaded can point at memory of that engine's graph pool, and replaying
        it after that engine's unload fails ("CUDA error: unspecified launch failure"; RTX A6000, Linux: VRMBG-3.0
        replayed after SAM 3.1 or BiRefNet unloaded; dev_work/linux_test/graph_probe.py). A capture costs well
        under a second."""
        engines = [e for e in (self.birefnet, self.rmbg3, *self.video.values()) if e is not None]
        if not any(getattr(e, "_graph", None) is not None or getattr(e, "_graphs", None) for e in engines):
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        for e in engines:
            own = getattr(e, "drop_graphs", None)
            if callable(own):  # the engine's own reset (VRMBG-3.0, SAM 3.1: also a fresh graph pool)
                try:
                    own()
                    continue
                except Exception as exc:
                    print(f"[CUDA graphs] {type(e).__name__}.drop_graphs failed ({exc}); clearing directly", flush=True)
            if getattr(e, "_graph", None) is not None:
                e._graph = None
            if isinstance(getattr(e, "_graphs", None), dict) and e._graphs:
                e._graphs = {}

    def image_headroom_gb(self, s: AppSettings, model: catalog.ModelInfo, precision: str) -> float:
        """Free VRAM a picture model needs before it loads (24 GB+ cards; smaller ones free by the tier).
        RMBG-3.0: its weight files (DiT + text encoder + VAE: INT8 about 16.4 GB with the BF16 text encoder, BF16
        about 23.7 GB) plus the engine's own activation estimate (make_plan: 2.6 GB per megapixel + 0.6) and 0.5 GB
        for the driver; an RMBG-3.0 that stays loaded for this job needs only what it does not hold yet. BiRefNet
        family: its catalog minimum + 2 GB for batches, at least 6 GB."""
        if model.family != "rmbg3":
            return max(6.0, float(model.min_vram_gb) + 2.0)
        te = self.te_precision(s)
        try:
            weights = sum(sp.size for sp in catalog.files_for(model.id, precision, te)) / 2**30
        except Exception:
            weights = 23.7 if precision == "bf16" else 16.4
        act = 2.6 * max(0.25, float(s.rmbg3_megapixels or 1.0)) + 0.6 + 0.5
        if self.rmbg3 is not None and self.rmbg3_key == (precision, te):
            held = getattr(self.rmbg3, "_held_on_gpu", None)
            try:
                held_gb = held() / 2**30 if callable(held) else 0.0
            except Exception:
                held_gb = 0.0
            return max(act, weights + act - held_gb)
        return weights + act

    def _unload_named(self, name: str) -> bool:
        """Unload one engine by name ("rmbg3", "birefnet" or a video key); False when nothing was loaded."""
        if name == "rmbg3":
            if self.rmbg3 is None:
                return False
            self.rmbg3.unload()
            self.rmbg3, self.rmbg3_key = None, None
            return True
        if name == "birefnet":
            if self.birefnet is None or getattr(self.birefnet, "key", 1) is None:
                return False
            self.birefnet.unload()
            return True
        if name not in self.video:
            return False
        try:
            self.video.pop(name).unload()
        except Exception:
            pass
        self.video_keys.pop(name, None)
        return True

    def _free_other(self, s: AppSettings, model: catalog.ModelInfo, precision: str, picture: bool = False):
        """Make room for a picture model (Pictures, Batch, Compare). Below 24 GB: unload the other image engine and
        every video engine. 24 GB+: keep them loaded for the next job while the card has the model's headroom
        (image_headroom_gb), else unload the video engines and then the other image engine until it has. Video jobs
        leave SAM 3.1, VRMBG-3.0, the Keyer and others loaded; an RMBG-3.0 job on top of them ran out of memory on a
        32 GB RTX 5090 (28.8 GB held). SAM 3.1 goes last when the job's "Keep only" uses it.
        ``picture=False`` (video, Keyer hints: free_for_video already sized the card for them): only the image
        engine rule below 24 GB."""
        import torch

        family = model.family
        tier = vram.effective_tier("Auto")
        keep_sam = bool((s.image_subject_text or "").strip())
        other = "birefnet" if family == "rmbg3" else "rmbg3"
        video = sorted(self.video, key=lambda k: keep_sam and k == "sam3")  # stable: SAM 3.1 last when kept
        freed = False
        if tier < 24:
            if self._unload_named(other):
                freed = True
            for k in video if picture else []:
                if keep_sam and k == "sam3":
                    continue  # this job's "Keep only" runs it next
                if self._unload_named(k):
                    freed = True
                    self.log(f"[memory] {k} unloaded to make room for {model.label}")
        elif picture:
            need = None
            order = video + [other]
            if family == "rmbg3" and self.rmbg3 is not None and self.rmbg3_key != (precision, self.te_precision(s)):
                order.insert(0, "rmbg3")  # reloads at the new precision anyway: its memory counts as free first
            for name in order:
                free = self._free_vram_gb()
                if free is None:
                    break
                if need is None:
                    need = self.image_headroom_gb(s, model, precision)
                if free >= need:
                    break
                if not self._unload_named(name):
                    continue
                freed = True
                self.log(f"[memory] {name} unloaded to make room for {model.label} "
                         f"({free:.1f} GB were free, it needs about {need:.1f} GB)")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if freed:
            self.drop_graphs()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release_all_but(self, engine) -> List[str]:
        """Unload every loaded engine except ``engine`` (a picture job's retry after the GPU ran out of memory).
        Returns the names unloaded."""
        import torch

        names = [k for k in list(self.video) if self.video[k] is not engine]
        if self.rmbg3 is not None and self.rmbg3 is not engine:
            names.append("rmbg3")
        if self.birefnet is not None and self.birefnet is not engine:
            names.append("birefnet")
        names = [n for n in names if self._unload_named(n)]
        if names:
            self.drop_graphs()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return names

    def load_image_engine(self, job: str, s: AppSettings, model: catalog.ModelInfo, precision: str):
        """get_engine for picture jobs (Pictures, Batch, Compare): makes room beside the video engines first, and
        after a GPU out-of-memory while loading unloads every engine and loads once more."""
        import torch

        try:
            return self.get_engine(job, s, model, precision, picture=True)
        except torch.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.log(f"[memory] GPU memory full while loading {model.label}: unloading every model and retrying", job)
            self.unload_all()
            self.drop_graphs()
            return self.get_engine(job, s, model, precision, picture=True)

    def get_engine(self, job: str, s: AppSettings, model: catalog.ModelInfo, precision: str, picture: bool = False):
        """Load (or reuse) the engine for model at precision. Returns (engine, opts)."""
        self.state(job, "load", f"Loading {model.label} ({precision.upper()})", 0.0)
        self._free_other(s, model, precision, picture=picture)
        tier_preset = vram.preset_tier(s.vram_preset)
        if model.family in catalog.MATTE_FAMILIES:
            from ..engines.birefnet_engine import BiRefNetEngine, BiRefNetOptions
            from ..engines.dino_engine import BEN3Engine, BiRefNetV2Engine

            cls = {"birefnet": BiRefNetEngine, "ben3": BEN3Engine, "birefnet_v2": BiRefNetV2Engine}[model.family]
            if self.birefnet is not None and type(self.birefnet) is not cls:  # one image engine at a time
                self.birefnet.unload()
                self.birefnet = None
                self.drop_graphs()
            if self.birefnet is None:
                self.birefnet = cls(self.device, log=lambda m: self.log(m, job))
            if catalog.is_custom(model.id):
                weights = catalog.custom_path(model.id)
                if not os.path.isfile(weights):
                    raise RuntimeError(f"Custom model file not found: {weights}")
            else:
                weights = catalog.model_weights_file(model.id, precision).dest
            old_key = getattr(self.birefnet, "key", None)
            self.birefnet.load(weights, precision, "sdpa" if s.attention != "manual" else "manual",
                               model.backbone or None)
            if old_key is not None and getattr(self.birefnet, "key", None) != old_key:
                self.drop_graphs()  # the old model's graphs and memory are gone
            if s.resolution_mode == "Custom":
                size = (max(32, s.custom_width // 32 * 32), max(32, s.custom_height // 32 * 32))
            elif s.resolution_mode == "Original size":
                size = None
            else:
                size = model.default_size
            tier = vram.effective_tier(s.vram_preset)
            if s.batch_size > 0:
                bs = s.batch_size
            elif size is None:
                bs = 1
            else:
                bs = vram.birefnet_batch(tier, size[0], size[1], lite=model.backbone in ("swin_v1_t", "dinov3_vitb16"))
            opts = BiRefNetOptions(precision=precision, size=size, max_side=s.max_side, batch_size=bs,
                                   compile=s.torch_compile, cuda_graphs=s.cuda_graphs)
            return self.birefnet, opts
        from ..engines.rmbg3_engine import RMBG3Engine, RMBG3Options, paths_from_models_dir

        te = self.te_precision(s)
        key = (precision, te)
        if self.rmbg3 is not None and self.rmbg3_key != key:
            self.rmbg3.unload()
            self.rmbg3 = None
            self.drop_graphs()
        if self.rmbg3 is None:
            paths = paths_from_models_dir(MODELS_DIR, "int8" if precision == "int8" else "bf16", te)
            self.rmbg3 = RMBG3Engine(paths, self.device, log=lambda m: self.log(m, job))
            self.rmbg3_key = key
        opts = RMBG3Options(steps=s.rmbg3_steps, megapixels=s.rmbg3_megapixels, seed=s.rmbg3_seed,
                            attention=s.attention, residency=s.rmbg3_residency, blocks_on_gpu=s.rmbg3_blocks_on_gpu,
                            vram_budget_gb=float(tier_preset or 0))
        self.rmbg3.load(opts)
        self.rmbg3.apply_plan(self.rmbg3.make_plan(opts))
        if not self.rmbg3._warm:
            self.state(job, "load", "Warming up RMBG-3.0 (once per session)", 0.0)
            self.rmbg3.warmup(opts)
        return self.rmbg3, opts

    # ------------------------------------------------------------------ video engines (V12)
    def video_precision(self, s: AppSettings, key: str) -> str:
        """auto / int8 -> INT8 ConvRot when that model has an INT8 file and the GPU has INT8 kernels; fp16 / bf16
        -> the model's half precision; fp32 -> fp32; CPU -> fp32."""
        from ..engines import int8_convrot as q8

        if self.device != "cuda" or s.precision == "fp32":
            return "fp32"
        half = catalog.VIDEO_HALF.get(key, "fp16")
        if s.precision in ("auto", "int8") and catalog.VIDEO_FILES.get(key, {}).get("int8") and q8.int8_supported()[0]:
            return "int8"
        return half

    def free_for_video(self, keep: set, s: AppSettings):
        """Make room for the video engines in ``keep``: below 24 GB unload every other engine; on 24 GB+ unload only
        RMBG-3.0 (its 8-16 GB transformer) when the card has under 32 GB."""
        import torch

        tier = vram.effective_tier(s.vram_preset)
        freed = False
        if self.rmbg3 is not None and tier < 32:
            self.rmbg3.unload()
            self.rmbg3, self.rmbg3_key = None, None
            freed = True
        if tier < 24:
            if self.birefnet is not None:
                freed = freed or getattr(self.birefnet, "key", 1) is not None
                self.birefnet.unload()
            for k in [k for k in self.video if k not in keep]:
                try:
                    self.video.pop(k).unload()
                except Exception:
                    pass
                self.video_keys.pop(k, None)
                freed = True
        else:
            # 24 GB+: the tier alone is not enough. RMBG-3.0, the Keyer and SAM 3.1 together held 30.5 GB of a 32 GB
            # card and the next VRMBG-3.0 / MAM2 job ran out of memory, so unload what the job does not need (the
            # biggest first) until VIDEO_HEADROOM_GB are free
            for name in ["rmbg3"] + [k for k in list(self.video) if k not in keep] + ["birefnet"]:
                free = self._free_vram_gb()
                if free is None or free >= VIDEO_HEADROOM_GB:
                    break
                if name == "rmbg3":
                    if self.rmbg3 is None:
                        continue
                    self.rmbg3.unload()
                    self.rmbg3, self.rmbg3_key = None, None
                elif name == "birefnet":
                    if self.birefnet is None or getattr(self.birefnet, "key", 1) is None:
                        continue
                    self.birefnet.unload()
                else:
                    try:
                        self.video.pop(name).unload()
                    except Exception:
                        pass
                    self.video_keys.pop(name, None)
                freed = True
                self.log(f"[memory] {name} unloaded to make room for the video job ({free:.1f} GB were free)")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if freed:
            self.drop_graphs()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _free_vram_gb(self):
        """Free VRAM in GB on this process's GPU (driver free + this process's cached blocks); None without CUDA."""
        try:
            import torch

            if not torch.cuda.is_available() or str(self.device) == "cpu":
                return None
            free, _total = torch.cuda.mem_get_info()
            cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            return (free + max(0, cached)) / 2**30
        except Exception:
            return None

    def drop_video(self, key: str):
        eng = self.video.pop(key, None)
        self.video_keys.pop(key, None)
        if eng is not None:
            try:
                eng.unload()
            except Exception:
                pass
            self.drop_graphs()
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

    def get_video_engine(self, job: str, key: str, s: AppSettings, precision: Optional[str] = None):
        """Download (first use), load or reuse one video engine."""
        precision = precision or self.video_precision(s, key)
        self.ensure_specs(job, catalog.video_model_files(key, precision), offline=s.offline_mode)
        paths = catalog.video_paths(key, precision)
        if not paths:
            raise RuntimeError(f"{catalog.VIDEO_LABEL.get(key, key)} is not available in this version yet.")
        lk = (tuple(sorted(paths.items())), precision, int(s.vrmbg3_size) if key == "vrmbg3" else 0,
              int(s.corridorkey_size) if key.startswith("corridorkey") else 0)
        if key == "vrmbg3" and self.device == "cuda":
            # BiRefNet loads turn the process-wide cuDNN search on; for VRMBG-3.0 it gains nothing and its first
            # frame would pay a 5 GB transient search (dev_work/vrmbg3/REPORT.md)
            import torch

            torch.backends.cudnn.benchmark = False
        eng = self.video.get(key)
        if eng is not None and self.video_keys.get(key) == lk:
            return eng
        self.state(job, "load", f"Loading {catalog.VIDEO_LABEL.get(key, key)} ({precision.upper()})", 0.0)
        if eng is not None:
            self.drop_graphs()  # this engine reloads: graphs captured beside its old weights are suspect
        log = lambda m: self.log(m, job)  # noqa: E731
        if key == "vrmbg3":
            from ..engines.vrmbg3_engine import VRMBG3Engine

            eng = eng or VRMBG3Engine(self.device, log=log)
            eng.load(paths, precision, size=int(s.vrmbg3_size), cuda_graphs=bool(s.cuda_graphs))
        elif key == "sam3":
            from ..engines.sam3.sam3_engine import SAM3Engine

            eng = eng or SAM3Engine(self.device, log=log)
            eng.load(paths, precision)
        elif key == "mam2":
            from ..engines.mam2.engine import MAM2Engine

            eng = eng or MAM2Engine(self.device, log=log)
            eng.load(paths, precision)
        elif key == "gemx":
            from ..engines.gemx.engine import GemxEngine

            eng = eng or GemxEngine(self.device, log=log)
            eng.load(paths, precision=precision)
        elif key == "flowhmr":
            import torch

            from ..engines.flowhmr import FlowHmrEngine

            # Low Memory (weights in CPU RAM, streamed per block) where the normal 4.5 GiB peak would not fit
            free_gib = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else 0.0
            eng = eng or FlowHmrEngine(self.device, log=log)
            eng.app_low_memory = free_gib < 5.5
            eng.load(paths, precision=precision, low_memory=eng.app_low_memory)
        elif key.startswith("corridorkey"):
            from ..engines.corridorkey.engine import CorridorKeyEngine

            if eng is not None:
                eng.unload()
            eng = CorridorKeyEngine(self.device, log=log)
            # fast path (same output as plain, about 1.4x with SageAttention: dev_work/corridorkey/REPORT.md 7b);
            # the app's Attention backend picks Sage ("auto" / "sage") or exact SDPA
            eng.load(paths, precision, screen=key.rsplit("_", 1)[1], working_size=int(s.corridorkey_size),
                     cuda_graphs=bool(s.cuda_graphs), fast=True,
                     attention="sage" if s.attention in ("auto", "sage") else "sdpa")
        else:
            raise ValueError(f"unknown video engine {key}")
        self.video[key] = eng
        self.video_keys[key] = lk
        return eng

    def keep_subject(self, jid: str, s: AppSettings, rgbs, mattes, text: str):
        """Image tab "Keep only": limit each matte to what SAM 3.1 finds for ``text`` (every match)."""
        from .video_job import find_concepts, restrict_to_subject

        sam = self.get_video_engine(jid, "sam3", s)
        out = []
        for rgb, m in zip(rgbs, mattes):
            found = find_concepts(sam, rgb, text)  # "person, guitar": every match of each
            if not found:
                self.log(f'[SAM 3.1] no "{text}" found in this image; the matte is kept unchanged', jid)
                out.append(m)
                continue
            mask = found[0]["mask"]
            for d in found[1:]:
                mask = np.maximum(mask, d["mask"])
            out.append(restrict_to_subject(np.asarray(m, np.float32), mask, s.subject_expand_px))
        return out

    def run_subject(self, job: dict) -> dict:
        """SAM 3.1 on one frame of a video: what the text or the clicks select, as a numbered overlay."""
        from ..processing.video import iter_frames
        from ..ui import subject as subj

        jid = job["id"]
        s = AppSettings.from_dict(job.get("settings"))
        extra = job.get("extra") or {}
        src = job["inputs"][0]
        idx = max(0, int(extra.get("frame_index") or 0))
        frame = next(iter(iter_frames(src, start=idx, end=idx + 1)), None)
        if frame is None:
            raise RuntimeError(f"Could not read frame {idx} of {Path(src).name}")
        self.free_for_video({"sam3"}, s)
        sam = self.get_video_engine(jid, "sam3", s)
        self.check_cancel()
        self.state(jid, "process", "Finding the subject with SAM 3.1", 0.5)
        t0 = time.time()
        text = (extra.get("text") or "").strip()
        pts, labels = extra.get("points") or [], extra.get("labels") or []
        if text:
            from .video_job import find_concepts

            found = find_concepts(sam, frame, text)  # several concepts: "person, cup"
        elif pts:
            found = sam.segment_image(frame, points=pts, point_labels=labels)[:1]
        else:
            raise RuntimeError("Type what to keep or click the subject first.")
        disp, scale = subj.display_frame(src, idx)
        img = subj.overlay_masks(disp, [d["mask"] for d in found], [int(d["obj_id"]) for d in found])
        if pts:
            img = subj.draw_points(np.asarray(img), pts, labels, to_display=1.0 / scale)
        path = subj.save_pick(img, "found")
        cands = [{"obj_id": int(d["obj_id"]), "score": round(float(d.get("score", 0.0)), 4)} for d in found]
        self.emit({"t": "item", "job": jid, "index": 1, "total": 1, "input": src, "outputs": {"overlay": path},
                   "candidates": cands, "seconds": round(time.time() - t0, 2), "model": "sam3"})
        return {"found": len(found), "frame_index": idx}

    def predict(self, engine, opts, pil_images, progress=None, release_others: bool = False):
        """Run the engine; on out-of-memory adapt (smaller batch / fewer resident blocks) and retry. Picture jobs
        (``release_others``) first unload every other engine and retry once; video jobs keep theirs (they hold them)."""
        import torch

        from ..engines.birefnet_engine import Cancelled as C1
        from ..engines.rmbg3_engine import Cancelled as C2

        released = not release_others
        for attempt in range(5 if release_others else 4):
            try:
                return engine.predict(pil_images, opts, progress=progress, cancel=self.cancel)
            except (C1, C2):
                raise JobCancelled()
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if not released:
                    released = True
                    names = self.release_all_but(engine)
                    if names:
                        self.log(f"[memory] GPU memory full: unloaded {', '.join(names)} and retrying")
                        continue
                if hasattr(opts, "batch_size") and getattr(opts, "batch_size", 1) > 1:
                    opts.batch_size = max(1, opts.batch_size // 2)
                    getattr(engine, "_graphs", {}).clear()
                    self.log(f"[memory] GPU memory full: retrying with batch size {opts.batch_size}")
                    continue
                if hasattr(engine, "make_plan") and engine.plan is not None:
                    resident = engine.plan.get("resident_blocks", 44)
                    if resident > 0:
                        opts.residency = "offload_blocks"
                        opts.blocks_on_gpu = max(0, (resident if engine.plan["mode"] == "offload_blocks" else 36) - 10)
                        engine.apply_plan(engine.make_plan(opts))
                        self.log(f"[memory] GPU memory full: streaming more transformer blocks "
                                 f"({opts.blocks_on_gpu} kept on the GPU) and retrying")
                        continue
                if hasattr(opts, "cuda_graphs") and opts.cuda_graphs:
                    opts.cuda_graphs = False
                    getattr(engine, "_graphs", {}).clear()
                    self.log("[memory] GPU memory full: retrying without CUDA graphs")
                    continue
                raise
        raise torch.OutOfMemoryError("out of memory after adapting batch size and memory plan")

    # ------------------------------------------------------------------ jobs
    def run(self, job: dict):
        jid = job["id"]
        self.cancel.clear()
        t0 = time.time()
        try:
            kind = job["kind"]
            if kind in ("images", "folder"):
                summary = self.run_images(job)
            elif kind == "video":
                from .video_job import VideoJob

                summary = VideoJob(self, job).run()
            elif kind == "subject":
                summary = self.run_subject(job)
            elif kind in ("sam_find", "sam_run"):
                from .studio_job import StudioJob

                summary = StudioJob(self, job).run()
            elif kind in ("ck_preview", "ck_run"):
                from .keyer_job import KeyerJob

                summary = KeyerJob(self, job).run()
            elif kind == "mocap":
                from .mocap_job import MocapJob

                summary = MocapJob(self, job).run()
            elif kind == "compare":
                summary = self.run_compare(job)
            elif kind == "download":
                summary = self.run_download(job)
            elif kind == "unload":
                summary = self.unload_all()
            else:
                raise ValueError(f"unknown job kind {kind}")
            summary["seconds"] = round(time.time() - t0, 2)
            self.emit({"t": "done", "job": jid, "status": "done", "summary": summary})
        except JobCancelled:
            self.emit({"t": "done", "job": jid, "status": "cancelled", "summary": {"seconds": round(time.time() - t0, 2)}})
        except Exception as exc:  # report every failure to the UI
            tb = traceback.format_exc()
            print(tb, flush=True)
            msg = _friendly_error(exc)
            fatal = "illegal memory access" in tb or "AcceleratorError" in tb or "CUDA error" in tb
            # restart_worker: the queue stops this worker before it sends the next job (no job lands on a dying one)
            self.emit({"t": "done", "job": jid, "status": "error", "error": msg, "trace": tb[-3000:],
                       "restart_worker": fatal})
            if fatal:
                # The CUDA context is unusable after such an error: end this worker so the next job gets a fresh one.
                import os as _os
                import time as _time

                _time.sleep(0.5)
                _os._exit(3)

    def unload_all(self) -> dict:
        import torch

        if self.rmbg3 is not None:
            self.rmbg3.unload()
            self.rmbg3 = None
        if self.birefnet is not None:
            self.birefnet.unload()
        for k in list(self.video):
            self.drop_video(k)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"unloaded": True}

    def run_download(self, job: dict) -> dict:
        s = AppSettings.from_dict(job.get("settings"))
        done = []
        for mid in job.get("models", []):
            if mid in catalog.VIDEO_FILES:
                for prec in job.get("precisions") or ["int8"]:
                    self.check_cancel()
                    self.ensure_specs(job["id"], catalog.video_model_files(mid, prec), offline=s.offline_mode)
                    done.append(f"{mid}:{prec}")
                continue
            m = catalog.resolve(mid)
            for prec in job.get("precisions", [self.resolve_precision(s, m)]):
                self.check_cancel()
                self.ensure_files(job["id"], m.id, prec, self.te_precision(s), offline=s.offline_mode)
                done.append(f"{m.id}:{prec}")
        return {"downloaded": done}

    def run_images(self, job: dict) -> dict:
        from ..processing.postprocess import apply_matte_ops, compose, load_image, make_preview, save_outputs

        jid = job["id"]
        s = AppSettings.from_dict(job.get("settings"))
        model = catalog.resolve(job.get("model") or s.model)
        precision = self.resolve_precision(s, model)
        post = _post_settings(s)
        # inputs
        if job["kind"] == "folder":
            root = Path(job["input_dir"])
            if not root.is_dir():
                raise ValueError(f"Input folder not found: {root}")
            files = image_files(str(root), s.recursive)
            out_root = Path(job.get("output_dir") or s.batch_output or (str(root) + "_rmbg"))
        else:
            root = None
            files = [Path(p) for p in job["inputs"]]
            out_root = Path(job.get("output_dir") or s.output_dir)
        if not files:
            raise ValueError("No images found to process.")
        self.ensure_files(jid, model.id, precision, self.te_precision(s), offline=s.offline_mode)
        engine, opts = self.load_image_engine(jid, s, model, precision)
        res_tag = "auto" if model.family == "rmbg3" else (
            f"{opts.size[0]}x{opts.size[1]}" if getattr(opts, "size", None) else "original")
        tag_dir = f"{catalog.file_tag(model.id)}-reso_{res_tag}" if s.organize_by_model else ""
        ext = "jpg" if post.output_format == "jpg" else post.output_format

        def target_dir(p: Path) -> Path:
            rel = p.parent.relative_to(root) if (root is not None and s.mirror_structure) else Path()
            return out_root / tag_dir / rel

        todo = []
        skipped = 0
        for p in files:
            if job["kind"] == "folder" and s.skip_existing and not s.overwrite:
                if (target_dir(p) / f"{p.stem}.{ext}").exists():
                    skipped += 1
                    continue
            todo.append(p)
        n = len(todo)
        keep_text = (s.image_subject_text or "").strip()
        bs = max(1, int(getattr(opts, "batch_size", 1)))
        if model.family in catalog.MATTE_FAMILIES:
            chunk = bs
        else:  # per image when the text encoder stays on the GPU; staged chunks only when it is swapped
            chunk = 1 if (engine.plan or {}).get("te_on_gpu", True) else max(1, min(int(opts.encode_chunk), n))
        self.state(jid, "process", f"Processing {n} image(s) with {model.label} ({precision.upper()})"
                   + (f", skipped {skipped} existing" if skipped else ""), 0.0, total=n)
        loader = ThreadPoolExecutor(4)
        saver = ThreadPoolExecutor(3)
        pending_saves = []
        outputs: List[dict] = []
        started = time.time()
        done_n = 0
        single = job["kind"] == "images" and n == 1
        try:
            futures = [loader.submit(load_image, str(p)) for p in todo[: chunk * 2]]
            nxt = len(futures)
            for c0 in range(0, n, chunk):
                self.check_cancel()
                batch_paths = todo[c0:c0 + chunk]
                loaded = []
                for _ in batch_paths:
                    loaded.append(futures.pop(0).result())
                    if nxt < n:
                        futures.append(loader.submit(load_image, str(todo[nxt])))
                        nxt += 1
                pil = [Image.fromarray(rgb) for rgb, _a, _i in loaded]
                t_inf = time.time()

                def prog(msg, frac, c0=c0):
                    if model.family == "rmbg3" or msg.startswith("Preparing"):
                        g = (c0 + frac * len(batch_paths)) / n
                        el = time.time() - started
                        eta = el / max(1e-6, g) * (1 - g) if g > 0.02 else None
                        self.state(jid, "process", msg, g, eta, total=n, done=done_n)

                mattes = self.predict(engine, opts, pil, progress=prog, release_others=True)
                if keep_text:
                    mattes = self.keep_subject(jid, s, [x[0] for x in loaded], mattes, keep_text)
                inf_s = (time.time() - t_inf) / max(1, len(batch_paths))
                for p, (rgb, src_alpha, info), matte in zip(batch_paths, loaded, mattes):
                    self.check_cancel()
                    alpha = apply_matte_ops(matte, post, device="auto", source_alpha=src_alpha)
                    out_img = compose(rgb, alpha, post, device="auto")
                    preview = None
                    matte_path = None
                    if single:
                        tmp = Path(TEMP_DIR) / "session"
                        tmp.mkdir(parents=True, exist_ok=True)
                        matte_path = str(tmp / f"{jid}_matte.png")
                        Image.fromarray((np.clip(matte, 0, 1) * 255 + 0.5).astype(np.uint8)).save(matte_path)
                    parts = {"cutout": out_img, "alpha": alpha, "rgb": rgb}
                    if post.save_overlay:
                        parts["overlay"] = make_preview(rgb, alpha, "overlay", max_side=100000)
                    d = target_dir(p)
                    fut = saver.submit(save_outputs, parts, p.name, str(d), post, catalog.file_tag(model.id), res_tag, False,
                                       s.naming, s.overwrite, info)
                    pending_saves.append((p, fut, matte_path, inf_s))
                # flush finished saves
                still = []
                for p, fut, mp, sec in pending_saves:
                    if fut.done():
                        res = fut.result()
                        done_n += 1
                        outputs.append({"input": str(p), **res})
                        self.emit({"t": "item", "job": jid, "index": done_n, "total": n, "input": str(p),
                                   "outputs": res, "matte": mp, "seconds": round(sec, 3), "model": model.id})
                    else:
                        still.append((p, fut, mp, sec))
                pending_saves = still
                g = min(1.0, (c0 + len(batch_paths)) / n)
                el = time.time() - started
                self.state(jid, "process", f"{min(n, c0 + len(batch_paths))}/{n} images", g,
                           el / g * (1 - g) if g > 0 else None, total=n, done=done_n)
            for p, fut, mp, sec in pending_saves:
                res = fut.result()
                done_n += 1
                outputs.append({"input": str(p), **res})
                self.emit({"t": "item", "job": jid, "index": done_n, "total": n, "input": str(p), "outputs": res,
                           "matte": mp, "seconds": round(sec, 3), "model": model.id})
        finally:
            loader.shutdown(wait=False, cancel_futures=True)
            saver.shutdown(wait=True)
        el = time.time() - started
        return {"processed": done_n, "skipped": skipped, "output_dir": str(out_root / tag_dir), "model": model.id,
                "precision": precision, "per_image_s": round(el / max(1, done_n), 3),
                "timings": getattr(engine, "timings", {})}

    def run_compare(self, job: dict) -> dict:
        from ..processing.postprocess import PostSettings, apply_matte_ops, compose, load_image

        jid = job["id"]
        s = AppSettings.from_dict(job.get("settings"))
        rgb, src_alpha, info = load_image(job["inputs"][0])
        pil = Image.fromarray(rgb)
        out_dir = Path(TEMP_DIR) / "compare" / jid
        out_dir.mkdir(parents=True, exist_ok=True)
        post = _post_settings(s)
        results = []
        models = job.get("models") or [s.model]
        for k, mid in enumerate(models):
            self.check_cancel()
            m = catalog.resolve(mid)
            prec = self.resolve_precision(s, m)
            self.ensure_files(jid, m.id, prec, self.te_precision(s), offline=s.offline_mode)
            eng, opts = self.load_image_engine(jid, s, m, prec)
            self.state(jid, "process", f"{m.label}: running ({k + 1}/{len(models)})", k / len(models))
            self.predict(eng, opts, [pil], release_others=True)  # warm (first run includes kernel start-up)
            t0 = time.time()
            matte = self.predict(eng, opts, [pil], release_others=True)[0]
            sec = time.time() - t0
            alpha = apply_matte_ops(matte, post, device="auto", source_alpha=src_alpha)
            cut = compose(rgb, alpha, PostSettings.from_dict({**post.to_dict(), "background": "transparent"}),
                          device="auto")
            cpath = out_dir / f"{k:02d}_{catalog.file_tag(m.id)}.png"
            cut.save(cpath)
            mpath = out_dir / f"{k:02d}_{catalog.file_tag(m.id)}_matte.png"
            Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)).save(mpath)
            item = {"model": m.id, "label": m.label, "precision": prec, "seconds": round(sec, 3),
                    "cutout": str(cpath), "matte": str(mpath)}
            results.append(item)
            self.emit({"t": "item", "job": jid, "index": k + 1, "total": len(models), "input": job["inputs"][0],
                       "outputs": {"cutout": str(cpath), "mask": str(mpath)}, "seconds": round(sec, 3),
                       "model": m.id, "label": m.label, "precision": prec})
        return {"results": results, "output_dir": str(out_dir)}


def _friendly_error(exc: Exception) -> str:
    name = type(exc).__name__
    text = str(exc)
    if "out of memory" in text.lower() or name == "OutOfMemoryError":
        return ("The GPU ran out of memory. Pick a lower VRAM preset in Settings (it streams model blocks), "
                "a smaller batch size or resolution, or close other GPU apps, then try again.")
    if name == "DownloadError":
        return text
    return f"{name}: {text}"
