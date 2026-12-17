"""Video jobs: trim range, engine choice, SAM 3.1 subject, scene cuts, outputs.

Engines (settings.video_engine):
  vrmbg3       Bria VRMBG-3.0, autoregressive video matting (automatic)
  frame        the image model of the first tab on every frame (+ flicker reduction)
  mam2         Matting Anything 2: prompt (SAM 3.1 masks, clicks or the main subject) -> video alpha
  corridorkey  CorridorKey green / blue screen keyer: frame + coarse hint -> unmixed foreground + alpha
Subject (settings.video_subject): all | text | clicks. With text or clicks SAM 3.1 tracks the subject and its
mask limits the matte (vrmbg3 / frame), guides the keyer (corridorkey) or prompts Matting Anything 2.

Frame indices given to the engines are relative to the processed range (0 = the first processed frame, one per
``video_frame_step`` source frames). A second decoder feeds the outputs in step with a tracker that reads ahead, so
RAM stays bounded on long clips.
"""
from __future__ import annotations

import collections
import queue as _queue
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

from .. import catalog, vram
from ..processing.encoding import Encoding
from ..settings import AppSettings, video_outputs_problem

# the worker cannot tell the Video tab from the Green Screen Keyer tab (both send a "video" job), so it names both
BG_PICTURE_NEEDED_ANY_TAB = ("Cutout on background image needs a background picture: pick one under Background → "
                             "Image on the Pictures tab (Green Screen Keyer: Background picture in the Save step), "
                             "or untick this output.")

# ------------------------------------------------------------------------------------------------ frames
class FramePump:
    """Decode source frames [start, end) every ``step`` on a thread (ahead of the GPU); iterate (rel, rgb) with
    rel = (index - base) // step."""

    def __init__(self, src: str, start: int, end: int, step: int = 1, ahead: int = 12, base: Optional[int] = None):
        from ..processing.video import iter_frames

        self.q: "_queue.Queue" = _queue.Queue(maxsize=ahead)
        self.stop_ev = threading.Event()
        self.error: Optional[BaseException] = None
        self.start, self.end, self.step = int(start), int(end), max(1, int(step))
        self.base = self.start if base is None else int(base)

        def run():
            try:
                idx = self.start
                for fr in iter_frames(src, start=self.start, end=self.end, step=self.step):
                    if self.stop_ev.is_set():
                        break
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put(((idx - self.base) // self.step, fr), timeout=0.2)
                            break
                        except _queue.Full:
                            continue
                    idx += self.step
            except BaseException as exc:  # surfaced to the consumer
                self.error = exc
            finally:
                # the end marker must arrive: a slow consumer (RMBG-3.0 on video, ~6 s a frame) keeps the queue full
                # for longer than any fixed wait, and a dropped marker left the job waiting forever after its last
                # frame. Give up only when the consumer has stopped reading (stop()).
                while True:
                    try:
                        self.q.put(None, timeout=0.2)
                        break
                    except _queue.Full:
                        if self.stop_ev.is_set():
                            break

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        while True:
            item = self.q.get()
            if item is None:
                if self.error is not None:
                    raise self.error
                return
            yield item

    def stop(self):
        self.stop_ev.set()
        try:  # unblock the producer
            while True:
                self.q.get_nowait()
        except _queue.Empty:
            pass


# ------------------------------------------------------------------------------------------------ subject masks
def restrict_to_subject(alpha, mask, expand_px: int, device: str = "cuda"):
    """Matte limited to the tracked subject: alpha * soft(dilate(mask, expand_px)). Works on numpy or torch."""
    import torch
    import torch.nn.functional as F

    is_np = not torch.is_tensor(alpha)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    a = torch.from_numpy(np.ascontiguousarray(alpha, dtype=np.float32)).to(dev) if is_np else alpha
    m = mask if torch.is_tensor(mask) else torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
    m = m.to(a.device, non_blocking=True).float()[None, None]
    h, w = a.shape[-2:]
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    m = (m > 0.5).float()
    r = max(0, int(expand_px))
    if r > 0:
        # dilation by a square max-pool on a downscaled grid keeps this cheap at 4K
        f = max(1, r // 8)
        if f > 1:
            ms = F.max_pool2d(m, f, f, ceil_mode=True)
            ms = F.max_pool2d(ms, 2 * (r // f) + 1, 1, r // f)
            m = F.interpolate(ms, size=(h, w), mode="bilinear", align_corners=False)
        else:
            m = F.max_pool2d(m, 2 * r + 1, 1, r)
        k = max(1, r // 2) * 2 + 1  # soft falloff
        m = F.avg_pool2d(m, k, 1, k // 2, count_include_pad=False)
    out = a.float() * m[0, 0].clamp(0, 1)
    return out.cpu().numpy() if is_np else out


def union_mask(masks: dict, keep: Optional[List[int]] = None) -> Optional[np.ndarray]:
    sel = [m for oid, m in masks.items() if keep is None or int(oid) in keep]
    if not sel:
        return None
    u = np.asarray(sel[0], np.float32)
    for m in sel[1:]:
        u = np.maximum(u, np.asarray(m, np.float32))
    return u


def _is_cancel(exc: BaseException) -> bool:
    return type(exc).__name__ in ("Cancelled", "JobCancelled", "DownloadCancelled")


def subject_two_pass(engine: str, tier: int, w: int, h: int, family: Optional[str] = None) -> bool:
    """Track the subject with SAM 3.1 first (masks spooled to disk), then run the matting engine alone, when both
    would not fit together (tier table in dev_work/sam3/REPORT.md)."""
    big = max(int(w), int(h)) > 2560
    if engine == "corridorkey":
        return tier < 16 or (tier < 24 and big)
    if engine == "frame" and family == "rmbg3":
        return tier < 32
    return tier <= 10 and big


def sam_tracking_params(tier: int) -> dict:
    """Re-detection interval and object cap for "all instances" text tracking, by VRAM tier."""
    if tier <= 10:
        return {"detect_every": 10, "max_objects": 16}
    if tier <= 12:
        return {"detect_every": 5, "max_objects": 16}
    if tier <= 16:
        return {"detect_every": 5, "max_objects": 32}
    if tier <= 24:
        return {"detect_every": 2, "max_objects": 64}
    return {"detect_every": 1, "max_objects": 64}


def find_concepts(sam, rgb: np.ndarray, text: str, **kw) -> list:
    """Every SAM 3.1 match of each concept in ``text`` ("person, cup, milk jug": commas or semicolons separate them),
    numbered 1..N in concept order, so Find subject's numbers and the job's ticked numbers agree."""
    from ..processing.sam_fx import parse_concepts

    out = []
    for c in parse_concepts(text):
        out.extend(dict(d, label=c) for d in sam.segment_image(rgb, text=c, **kw))
    for i, d in enumerate(out):
        d["obj_id"] = i + 1
    return out


class MaskSpool:
    """Subject masks on disk between the SAM 3.1 pass and the matting pass: uint8, long side <= ``side``."""

    def __init__(self, side: int = 1024):
        import tempfile

        from ..config import TEMP_DIR

        root = Path(TEMP_DIR) / "video_masks"
        root.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="masks_", dir=str(root))
        self.dir = Path(self._tmp.name)
        self.side = int(side)

    def put(self, i: int, mask: np.ndarray):
        import cv2

        m = np.asarray(mask, np.float32)
        h, w = m.shape[:2]
        sc = self.side / max(h, w)
        if sc < 1:
            m = cv2.resize(m, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
        np.save(self.dir / f"{int(i):07d}.npy", (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8))

    def get(self, i: int) -> Optional[np.ndarray]:
        f = self.dir / f"{int(i):07d}.npy"
        return np.load(f).astype(np.float32) / 255.0 if f.is_file() else None

    def close(self):
        try:
            self._tmp.cleanup()
        except Exception:
            pass


def mam2_matter_size(setting: int, tier: int) -> Optional[int]:
    """MEMatte long side: the setting, else from the VRAM preset (None = full resolution)."""
    if setting and int(setting) > 0:
        return int(setting)
    return {8: 1024, 10: 1280, 12: 1536, 16: 2048, 24: 3072}.get(int(tier)) if tier < 32 else None


# ------------------------------------------------------------------------------------------------ the job
class VideoJob:
    def __init__(self, runner, job: dict):
        self.r = runner
        self.job = job
        self.jid = job["id"]
        self.s = AppSettings.from_dict(job.get("settings"))
        self.extra = job.get("extra") or {}
        self.src = job["inputs"][0]
        self._last_state = 0.0

    # --------------------------------------------------------------- helpers
    def frame_range(self, info: dict) -> Tuple[int, int]:
        fps = float(info.get("fps") or 25.0)
        n = int(info.get("frames") or 0)
        t0, t1 = float(self.extra.get("start_s") or 0), float(self.extra.get("end_s") or 0)
        a = max(0, min(n - 1, int(round(t0 * fps)))) if n else int(round(t0 * fps))
        b = n if not t1 else max(a + 1, min(n, int(round(t1 * fps))))
        return a, b

    def prompt_frame(self, start: int, end: int, step: int) -> Tuple[int, int]:
        """(source index, relative index) of the frame the subject was picked on, snapped into the range."""
        sub = self.extra.get("subject") or {}
        k = int(sub.get("frame_index", start) or start)
        k = max(start, min(end - 1, k))
        rel = (k - start) // step
        return start + rel * step, rel

    def read_frame(self, index: int) -> np.ndarray:
        from ..processing.video import iter_frames

        fr = next(iter(iter_frames(self.src, start=index, end=index + 1)), None)
        if fr is None:
            raise RuntimeError(f"Could not read frame {index} of {Path(self.src).name}")
        return fr

    def frames_fn(self, start: int, end: int, step: int) -> Callable:
        """Re-openable relative-index reader for trackers: fn(a=0, b=None) -> iter (rel, rgb)."""
        def fn(a: int = 0, b: Optional[int] = None):
            s0 = start + int(a) * step
            e0 = end if b is None else min(end, start + int(b) * step)
            pump = FramePump(self.src, s0, e0, step, base=start)
            try:
                yield from pump
            finally:
                pump.stop()
        return fn

    def progress(self, done: int, total: int, started: float, what: str = "Frame"):
        now = time.time()
        if now - self._last_state < 0.25 and done < total:
            return
        self._last_state = now
        g = min(1.0, done / max(1, total))
        el = now - started
        self.r.state(self.jid, "process", f"{what} {done}/{total}", g, el / g * (1 - g) if g > 0 else None,
                     total=total, done=done)

    def check_cancel(self):
        self.r.check_cancel()

    # --------------------------------------------------------------- SAM 3.1 prompts
    def sam_prompts(self, sam, frame_k: np.ndarray, k_rel: int) -> Tuple[list, str]:
        """Prompts for SAM 3.1 tracking and its mode. Text with numbers ticked on Find subject -> those masks only;
        text alone -> every match, including ones that appear later; clicks -> one object."""
        s = self.s
        sub = self.extra.get("subject") or {}
        if s.video_subject == "clicks":
            pts = sub.get("points") or []
            if not pts:
                raise RuntimeError("Click the subject on the picture in the Subject step first.")
            return [{"frame_index": k_rel, "obj_id": 1, "points": pts, "labels": sub.get("labels") or [1] * len(pts)}], \
                "selected"
        from ..processing.sam_fx import parse_concepts

        text = s.video_subject_text.strip()
        keep = sub.get("keep")
        if keep is None:
            # one text prompt per concept (as in SAM 3.1 Studio): "person, cup" keeps the person and the cup
            return [{"frame_index": k_rel, "obj_id": 1, "text": c} for c in parse_concepts(text)], "all_instances"
        found = [d for d in find_concepts(sam, frame_k, text) if int(d["obj_id"]) in set(int(x) for x in keep)]
        if not found:
            raise RuntimeError(f'SAM 3.1 found none of the ticked "{text}" matches on the picked frame. Press Find '
                               "subject again or pick another frame.")
        return [{"frame_index": k_rel, "obj_id": i + 1, "mask": d["mask"] > 0.5} for i, d in enumerate(found)], \
            "selected"

    def mam2_prompts(self, frame_k: np.ndarray, k_rel: int) -> list:
        """Matting Anything 2 prompts: clicks directly; text -> SAM 3.1 masks on the picked frame; automatic -> the
        main subject from a VRMBG-3.0 still matte."""
        r, s = self.r, self.s
        sub = self.extra.get("subject") or {}
        tier = vram.effective_tier(s.vram_preset)
        if s.video_subject == "clicks":
            pts = sub.get("points") or []
            if not pts:
                raise RuntimeError("Click the subject on the picture in the Subject step first.")
            return [{"frame_index": k_rel, "obj_id": 1, "points": pts, "labels": sub.get("labels") or [1] * len(pts)}]
        if s.video_subject == "text":
            r.free_for_video({"sam3", "mam2"}, s)
            sam = r.get_video_engine(self.jid, "sam3", s)
            found = find_concepts(sam, frame_k, s.video_subject_text)
            keep = sub.get("keep")
            if keep is not None:
                found = [d for d in found if int(d["obj_id"]) in set(int(x) for x in keep)]
            if tier < 24:
                r.drop_video("sam3")
            if not found:
                raise RuntimeError(f'SAM 3.1 found no "{s.video_subject_text.strip()}" on the picked frame. Try other '
                                   "words, another frame, or clicks.")
            return [{"frame_index": k_rel, "obj_id": i + 1, "mask": d["mask"] > 0.5} for i, d in enumerate(found)]
        r.free_for_video({"vrmbg3", "mam2"}, s)
        v = r.get_video_engine(self.jid, "vrmbg3", s)
        alpha = np.asarray(v.predict_image(frame_k, passes=2), np.float32)
        if tier < 24:
            r.drop_video("vrmbg3")
        mask = alpha > 0.5
        if mask.mean() < 0.002:
            raise RuntimeError("No main subject found on the picked frame. Pick the subject with text or clicks.")
        return [{"frame_index": k_rel, "obj_id": 1, "mask": mask}]

    def track_to_spool(self, sam, frame_k, k_rel: int, start: int, end: int, step: int, total: int,
                       tier: int) -> "MaskSpool":
        """First pass of the two-pass subject mode: SAM 3.1 masks for every frame, to disk."""
        prompts, mode = self.sam_prompts(sam, frame_k, k_rel)
        spool = MaskSpool()
        pump = FramePump(self.src, start, end, step)
        t0 = time.time()
        n = 0
        try:
            for i, masks in sam.track_video(pump, prompts, mode=mode, cancel=self.r.cancel, num_frames=total,
                                            **sam_tracking_params(tier)):
                self.check_cancel()
                u = union_mask(masks) if masks else None
                if u is not None:
                    spool.put(i, u)
                n += 1
                self.progress(n, total, t0, what="Tracking the subject: frame")
        except BaseException:
            pump.stop()
            spool.close()
            raise
        pump.stop()
        self._last_state = 0.0
        return spool

    def corridorkey_hint_source(self, engine: str, subject: str) -> Tuple[Optional[str], str]:
        """-> (auto | chroma | subject | ai | file, the hint file) for CorridorKey; (None, '') for other engines."""
        if engine != "corridorkey":
            return None, ""
        src = self.s.corridorkey_hint if self.s.corridorkey_hint in ("auto", "chroma", "subject", "ai", "file") else "auto"
        f = (self.s.ck_hint_file or "").strip().strip('"')
        if src == "subject" and subject == "all":
            self.r.log("[CorridorKey] the hint should come from the SAM 3.1 subject, but no subject is set: using the "
                       "colour key", self.jid)
            src = "chroma"
        if src == "file" and not (f and Path(f).is_file()):
            self.r.log(f"[CorridorKey] hint file not found ({f or 'none given'}): using the colour key", self.jid)
            src, f = "chroma", ""
        return src, f

    def ai_hints_to_spool(self, start: int, end: int, step: int, total: int) -> "MaskSpool":
        """CorridorKey hints from the image model of the first tab, every frame, on disk before the keyer loads."""
        from PIL import Image

        r, s = self.r, self.s
        model = catalog.resolve(s.model)
        precision = r.resolve_precision(s, model)
        r.free_for_video(set(), s)
        r.ensure_files(self.jid, model.id, precision, r.te_precision(s), offline=s.offline_mode)
        eng, opts = r.get_engine(self.jid, s, model, precision)
        r.log(f"[CorridorKey] hints from {model.label} first, then the keyer", self.jid)
        spool = MaskSpool(side=2048)
        started = time.time()
        bs = max(1, int(getattr(opts, "batch_size", 1))) if model.family in catalog.MATTE_FAMILIES else 1
        buf: list = []
        pump = FramePump(self.src, start, end, step)
        try:
            def flush():
                for (i, _rgb), m in zip(buf, r.predict(eng, opts, [Image.fromarray(b[1]) for b in buf])):
                    spool.put(i, m)
                n = buf[-1][0] + 1
                el = time.time() - started
                r.state(self.jid, "process", f"Hints {n}/{total} ({model.label})", n / total / 2,
                        eta=el / n * (total - n) * 2, total=total, done=0)
                buf.clear()

            for i, rgb in pump:
                self.check_cancel()
                buf.append((i, rgb))
                if len(buf) >= bs:
                    flush()
            if buf:
                flush()
        except BaseException:
            pump.stop()
            spool.close()
            raise
        pump.stop()
        return spool

    def corridorkey_screen(self, frame: np.ndarray) -> str:
        scr = self.s.corridorkey_screen
        if scr in ("green", "blue"):
            return scr
        from ..engines.corridorkey.engine import CorridorKeyEngine

        found = CorridorKeyEngine.auto_screen(frame)
        if found is None:
            self.r.log("[CorridorKey] no clear green or blue screen found on the first frame; keying as green screen. "
                       "Pick the screen colour on the Video tab if this is a blue screen.", self.jid)
            return "green"
        self.r.log(f"[CorridorKey] {found} screen detected", self.jid)
        return found

    # --------------------------------------------------------------- run
    def run(self) -> dict:
        from ..processing.postprocess import apply_matte_ops
        from ..processing.video import TemporalSmoother, VideoOutputs, probe
        from .runner import JobCancelled, _post_settings

        r, s = self.r, self.s
        # a job queued before the UI checked this (or restored from an older queue) fails here, before any model
        # loads or frame runs, with the cause and the fix instead of VideoOutputs' bare ValueError
        problem = video_outputs_problem(s.video_outputs, s.bg_image, BG_PICTURE_NEEDED_ANY_TAB)
        if problem:
            raise RuntimeError(problem)
        info = probe(self.src)
        start, end = self.frame_range(info)
        step = max(1, int(s.video_frame_step))
        total = max(1, (end - start + step - 1) // step)
        engine = s.video_engine if s.video_engine in catalog.VIDEO_ENGINES else "vrmbg3"
        subject = s.video_subject if s.video_subject in ("all", "text", "clicks") else "all"
        if subject == "text" and not s.video_subject_text.strip():
            subject = "all"
        ck_src, ck_file = self.corridorkey_hint_source(engine, subject)
        post = _post_settings(s)
        fr = info.get("fps_rational")
        fps = Fraction(str(fr)) if fr else Fraction(float(info["fps"])).limit_denominator(100000)
        fps_out = fps / step
        t0 = start / float(fps)
        dur = (end - start) / float(fps)
        name = Path(self.src).stem
        if self.extra.get("preview"):
            name += f"_try_{t0:.0f}s"
        elif start > 0 or end < int(info.get("frames") or end):
            name += f"_{t0:.1f}-{t0 + dur:.1f}s"
        out_dir = Path(self.job.get("output_dir") or s.output_dir) / "videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        k_src, k_rel = self.prompt_frame(start, end, step)
        tier = vram.effective_tier(s.vram_preset)

        # ---- models first (downloads + loads), so a missing file fails before any encoder starts
        frame_k = self.read_frame(k_src) if (subject != "all" or engine == "mam2") else None
        sam = mam2_prompts = spool = hint_spool = None
        image_model = None
        screen = "green"
        if engine == "mam2":
            mam2_prompts = self.mam2_prompts(frame_k, k_rel)
            r.free_for_video({"mam2"}, s)
            eng = r.get_video_engine(self.jid, "mam2", s)
        else:
            if engine == "corridorkey":
                screen = self.corridorkey_screen(self.read_frame(start))
            eng_key = "vrmbg3" if engine == "vrmbg3" else f"corridorkey_{screen}" if engine == "corridorkey" else None
            model = None
            if engine == "frame":
                model = catalog.resolve(self.job.get("model") if self.job.get("model") not in catalog.VIDEO_ENGINES
                                        else s.model)
            two_pass = subject != "all" and subject_two_pass(engine, tier, info["width"], info["height"],
                                                             model.family if model else None)
            if two_pass:
                # every download first, so a missing file fails before the long tracking pass
                if eng_key:
                    r.ensure_specs(self.jid, catalog.video_model_files(eng_key, r.video_precision(s, eng_key)),
                                   offline=s.offline_mode)
                else:
                    r.ensure_files(self.jid, model.id, r.resolve_precision(s, model), r.te_precision(s),
                                   offline=s.offline_mode)
                r.free_for_video({"sam3"}, s)
                sam = r.get_video_engine(self.jid, "sam3", s)
                r.log(f"[Subject] tracking with SAM 3.1 first, then {catalog.VIDEO_ENGINES[engine].label} "
                      f"(both together would not fit {tier} GB)", self.jid)
                spool = self.track_to_spool(sam, frame_k, k_rel, start, end, step, total, tier)
                r.drop_video("sam3")
                sam = None
            if ck_src == "ai":
                hint_spool = self.ai_hints_to_spool(start, end, step, total)
            keys = {eng_key} if eng_key else set()
            if subject != "all" and not two_pass:
                keys.add("sam3")
            r.free_for_video(keys, s)
            if engine == "frame":
                precision = r.resolve_precision(s, model)
                r.ensure_files(self.jid, model.id, precision, r.te_precision(s), offline=s.offline_mode)
                eng, opts = r.get_engine(self.jid, s, model, precision)
                image_model = (model, opts)
            else:
                eng = r.get_video_engine(self.jid, eng_key, s)
            if subject != "all" and not two_pass:
                sam = r.get_video_engine(self.jid, "sam3", s)

        outs = VideoOutputs(str(out_dir), name, fps_out, (info["width"], info["height"]),
                            list(s.video_outputs or ["webm_alpha"]), bg_color=s.video_bg_color,
                            audio_from=self.src if step == 1 else None, audio_start=t0, audio_duration=dur,
                            bg_image=s.bg_image or None,
                            refine_foreground=post.refine_foreground and engine != "corridorkey", device="auto",
                            encoding=Encoding.from_settings(s), log_fn=lambda m: r.log(m, self.jid))
        pumps: List[FramePump] = []
        started = time.time()
        done = 0
        seen = [0]  # frames where the subject mask holds something
        cuts: List[int] = []

        def pump() -> FramePump:
            p = FramePump(self.src, start, end, step)
            pumps.append(p)
            return p

        def write(rgb, alpha, mask=None, fg=None):
            nonlocal done
            a = alpha
            if mask is not None:
                a = restrict_to_subject(a, mask, s.subject_expand_px)
            a = apply_matte_ops(a, post, device="auto")
            outs.write(rgb, a, foreground=fg)
            done += 1
            self.progress(done, total, started)

        try:
            r.state(self.jid, "process", f"Frame 0/{total}", 0.0, total=total, done=0)
            if engine == "mam2":
                alphas = eng.track_video(self.frames_fn(start, end, step), mam2_prompts,
                                         matter_max_size=mam2_matter_size(s.mam2_max_size, tier), cancel=r.cancel,
                                         num_frames=total)
                for (i, objs), (j, rgb) in zip(alphas, pump()):
                    self.check_cancel()
                    if i != j:
                        raise RuntimeError(f"frame order mismatch ({i} != {j})")
                    a = union_mask(objs)
                    write(rgb, a if a is not None else np.zeros(rgb.shape[:2], np.float32))
            else:
                # (rel, rgb, subject mask or None) in frame order
                if spool is not None:
                    stream = ((i, rgb, _or_zeros(spool.get(i), rgb)) for i, rgb in pump())
                elif sam is not None:
                    prompts, mode = self.sam_prompts(sam, frame_k, k_rel)
                    tracked = sam.track_video(pump(), prompts, mode=mode, cancel=r.cancel, num_frames=total,
                                              **sam_tracking_params(tier))
                    stream = ((i, rgb, union_mask(m) if m else np.zeros(rgb.shape[:2], np.float32))
                              for (i, m), (j, rgb) in _lockstep(tracked, pump()))
                else:
                    stream = ((i, rgb, None) for i, rgb in pump())
                if subject != "all":
                    stream = _count_subject(stream, seen)

                if engine == "vrmbg3":
                    pending: "collections.deque" = collections.deque()

                    def frames():
                        for i, rgb, m in stream:
                            pending.append((rgb, m))
                            yield rgb

                    for alpha in eng.process(frames(), cancel=r.cancel, total=total,
                                             scene_cut="auto" if s.video_scene_reset else None):
                        rgb, m = pending.popleft()
                        write(rgb, alpha, m)
                    cuts = list(getattr(eng, "scene_cuts", []) or [])
                elif engine == "corridorkey":
                    from . import keyer_job as kj

                    dev = str(getattr(eng, "device", "cpu"))
                    hint_frames = static = None
                    if ck_src == "file":
                        if ck_file.lower().endswith(kj.VID_EXT):  # a matte video: same frames as the source
                            hp = FramePump(ck_file, start, end, step)
                            pumps.append(hp)
                            hint_frames = iter(hp)
                        else:
                            static = ck_file
                    for i, rgb, m in stream:
                        self.check_cancel()
                        raw, limit, used = None, None, ck_src
                        if ck_src in ("auto", "subject"):
                            raw, used = m, "subject"
                        else:
                            limit = m  # a subject set with another hint: keep only the subject (garbage matte)
                            if ck_src == "ai":
                                raw = hint_spool.get(i)
                            elif hint_frames is not None:
                                nxt = next(hint_frames, None)
                                raw = None if nxt is None else kj.read_matte_array(nxt[1], rgb.shape[:2])
                            elif static is not None:
                                raw = kj.read_matte(static, rgb.shape[:2])
                        if raw is None:
                            raw, used = kj.chroma(s, rgb, screen), "chroma"
                        fg, alpha = kj.key(eng, rgb, kj.shape(s, raw, dev, source=used), s, cancel=r.cancel)
                        write(rgb, alpha, limit, fg)
                else:  # the image model, frame by frame
                    from PIL import Image

                    model, opts = image_model
                    smoother = TemporalSmoother(strength=float(s.temporal_smoothing)) if s.temporal_smoothing > 0 else None
                    bs = max(1, int(getattr(opts, "batch_size", 1))) if model.family in catalog.MATTE_FAMILIES else 1
                    buf: list = []
                    # the cut detector tested with VRMBG-3.0 (0 false cuts in 2,998 frame pairs, 38/38 cuts found)
                    from ..engines.vrmbg3_engine import SceneCutDetector

                    detector = SceneCutDetector() if (smoother is not None and s.video_scene_reset) else None

                    def flush():
                        mattes = r.predict(eng, opts, [Image.fromarray(b[1]) for b in buf])
                        for (i, rgb, m), matte in zip(buf, mattes):
                            if detector is not None and detector(rgb):
                                smoother.reset()
                                cuts.append(i)
                            a = smoother(matte, rgb) if smoother is not None else matte
                            write(rgb, a, m)
                        buf.clear()

                    for item in stream:
                        self.check_cancel()
                        buf.append(item)
                        if len(buf) >= bs:
                            flush()
                    if buf:
                        flush()
            if subject != "all" and engine != "mam2" and done and not seen[0]:
                # never hand back an empty video as a finished result, not even as a partial file
                outs.discard()
                what = f'"{s.video_subject_text.strip()}"' if subject == "text" else "the clicked subject"
                raise RuntimeError(f"SAM 3.1 found {what} on no frame of this video. Try other words (several are "
                                   "fine, separated by commas: person, cup), another frame to pick on, or clicks.")
            paths = outs.close()
        except BaseException as exc:
            for p in pumps:
                p.stop()
            outs.abort()
            if _is_cancel(exc) and not isinstance(exc, JobCancelled):
                raise JobCancelled() from exc
            raise
        finally:
            for p in pumps:
                p.stop()
            if spool is not None:
                spool.close()
            if hint_spool is not None:
                hint_spool.close()
        el = time.time() - started
        label = catalog.resolve(image_model[0].id).label if image_model else catalog.VIDEO_ENGINES[engine].label
        for kind, pth in paths.items():
            self.r.emit({"t": "item", "job": self.jid, "index": 1, "total": 1, "input": self.src,
                         "outputs": {kind: pth}, "seconds": round(el, 2), "model": engine, "label": label})
        return {"frames": done, "outputs": paths, "fps_processing": round(done / max(1e-6, el), 2),
                "output_dir": str(out_dir), "engine": engine, "subject": subject, "scene_cuts": len(cuts),
                "range_s": [round(t0, 3), round(t0 + dur, 3)], "notes": list(outs.notes)}


def _or_zeros(mask, rgb):
    return mask if mask is not None else np.zeros(rgb.shape[:2], np.float32)


def _count_subject(stream, seen: list):
    """Pass (rel, rgb, mask) through; seen[0] counts the frames whose subject mask is not empty."""
    for i, rgb, m in stream:
        if m is not None and float(np.max(m)) > 0.5:
            seen[0] += 1
        yield i, rgb, m


def _lockstep(a, b):
    """Pair two (rel, ...) iterators that yield the same frames in the same order."""
    for x, y in zip(a, b):
        if x[0] != y[0]:
            raise RuntimeError(f"frame order mismatch ({x[0]} != {y[0]})")
        yield x, y
