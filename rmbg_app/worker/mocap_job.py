"""Motion Capture job (kind "mocap"): a video of people -> SOMA Native77 animation and its exports.

1. The clip [start, end) is read at the engines' working rate (30 fps; each output frame takes the nearest
   source frame, so 25 / 60 fps clips work too).
2. SAM 3.1 follows every match of the "Who to capture" text; the N largest (summed box area) are captured.
3. GEM-X or FlowHMR reconstructs each person's world motion (fixed camera); optional finger smoothing and resampling
   to the export frame rate (rmbg_app/mocap/smoothing.py).
4. Exports (rmbg_app/mocap): FBX, BVH, UE5 Manny / Quinn FBX, animated GLB (always made: it is the tab's 3D view),
   the motion data (.npz) and a preview video (skeleton and body over the source, optionally beside a 3D side view).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import TEMP_DIR
from ..settings import AppSettings

WORK_FPS = 30.0
# SAM 3.1 looks for people entering the shot every N frames (tracked ones are followed on every frame): on auk,
# 120 frames of 1080p took 160 s re-detecting every frame, 54.5 s every 10 and 42.7 s every 30
DETECT_EVERY = 10
MAX_FRAMES = 1800  # GEM-X limit per call (60 s at 30 fps)


def frame_map(src_fps: float, a: int, b: int, fps: float = WORK_FPS) -> np.ndarray:
    """Source frame index of every working-rate frame in [a, b): nearest source frame at k / fps seconds."""
    n = int(np.floor((b - a) / src_fps * fps + 1e-6))
    idx = a + np.round(np.arange(max(n, 0)) * src_fps / fps).astype(np.int64)
    return idx[idx < b]


def resampled_frames(src: str, idx: np.ndarray):
    """Yield the source frames idx (sorted, repeats allowed) as uint8 RGB, decoding [idx[0], idx[-1]] once."""
    from ..processing.video import iter_frames

    if len(idx) == 0:
        return
    k = 0
    for i, fr in enumerate(iter_frames(src, start=int(idx[0]), end=int(idx[-1]) + 1), start=int(idx[0])):
        while k < len(idx) and idx[k] == i:
            yield fr
            k += 1
        if k >= len(idx):
            break


class MocapJob:
    def __init__(self, runner, job: dict):
        self.r = runner
        self.job = job
        self.jid = job["id"]
        self.s = AppSettings.from_dict(job.get("settings"))
        self.extra = job.get("extra") or {}
        self.notes: List[str] = []

    def log(self, msg: str):
        self.r.log(msg, self.jid)

    def out_dir(self) -> Path:
        d = Path(self.job.get("output_dir") or self.s.output_dir) / "mocap"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage(self, msg: str, lo: float, hi: float):
        """Progress callback mapping an engine's 0-1 into [lo, hi] of the job bar."""
        def fn(m, f=None):
            if f is None:  # progress(frac) form
                m, f = msg, m
            self.r.state(self.jid, "process", f"{msg}: {m}" if m and m != msg else msg,
                         lo + (hi - lo) * max(0.0, min(1.0, float(f or 0))))
        return fn

    def faces(self, frames, people: List[np.ndarray], results, text: str, lead: int) -> List[Path]:
        """ARKit 52 face expressions of each person (MediaPipe Face Landmarker, CPU), cropped from that person's box;
        the other people's boxes keep a neighbour's face out. One Live Link CSV per person."""
        from ..mocap.face import available, capture_face, export_face

        if not available():
            self.notes.append("Face expressions were skipped: the mediapipe package is not installed "
                              "(run the latest installer from the newest zip)")
            return []
        from .. import catalog

        self.r.ensure_specs(self.jid, [catalog.face_model_file()], offline=self.s.offline_mode)
        from ..mocap.export import person_paths

        out, paths = [], person_paths(results, self.out_dir() / f"{self._stem}_face.csv")
        for i, boxes in enumerate(people):
            track = capture_face(frames, WORK_FPS, box=boxes, other_boxes=[b for k, b in enumerate(people) if k != i],
                                 progress=self.stage(f"Person {i + 1}: face", 0.9, 0.92), cancel=self.r.cancel)
            seen = float(np.mean(track.valid)) if track.frames else 0.0
            if seen < 0.5:
                self.notes.append(f"Person {i + 1}: face seen in {seen:.0%} of the frames"
                                  + (" (expressions stay neutral)" if seen == 0 else ""))
            out.append(export_face(track, paths[i], "livelink_csv", leading_frames=lead,
                                   name=f"Person {i + 1}", fps=results[i].fps, frames=results[i].frames))
        return out

    def engine(self):
        key = self.s.mc_engine if self.s.mc_engine in ("gemx", "flowhmr") else "gemx"
        self.r.free_for_video({key}, self.s)
        return self.r.get_video_engine(self.jid, key, self.s)

    def run(self) -> dict:
        import importlib.util

        if importlib.util.find_spec("scipy") is None:  # an app updated by git pull with an older installer
            raise RuntimeError("Motion Capture needs the scipy package. Run the latest Windows_Install_or_Update.bat "
                               "(or the Linux installer) from the newest zip, then start the app again.")
        from .. import mocap as _m  # noqa: F401  (package import check)
        from ..mocap import export as ex
        from ..mocap import scene
        from ..mocap import smoothing as sm
        from ..mocap.glb import export_glb
        from ..mocap.preview import render_preview
        from ..mocap.ue5 import export_ue5
        from ..processing import encoding as enc
        from ..processing import postprocess as pp
        from ..processing.video import VideoOutputs, probe
        from .runner import JobCancelled

        s, e, src = self.s, self.extra, self.job["inputs"][0]
        t_start = time.time()
        info = probe(src)
        fps = float(info.get("fps") or 25.0)
        n = int(info.get("frames") or 0)
        w, h = int(info["width"]), int(info["height"])
        t0s, t1s = float(e.get("start_s") or 0), float(e.get("end_s") or 0)
        if e.get("preview"):
            t1s = t0s + 3.0 if not t1s else min(t1s, t0s + 3.0)
        a = max(0, min(max(0, n - 1), int(round(t0s * fps))))
        b = n if not t1s else max(a + 1, min(n, int(round(t1s * fps))))
        idx = frame_map(fps, a, b)
        T = len(idx)
        if T > MAX_FRAMES:
            raise RuntimeError(f"Motion capture takes up to {MAX_FRAMES / WORK_FPS:g} s at a time; this range is "
                               f"{T / WORK_FPS:.1f} s. Set Start and End to a shorter part.")
        if T < 8:
            raise RuntimeError("The range is too short: pick at least one second of video.")
        frames = lambda: resampled_frames(src, idx)  # noqa: E731  (re-iterable for every pass)

        # ---- who: SAM 3.1 tracks
        self.r.free_for_video({"sam3"}, s)
        sam = self.r.get_video_engine(self.jid, "sam3", s)
        self.r.check_cancel()
        text = s.mc_people_text.strip() or "person"
        from ..engines.gemx.boxes import sam3_people_boxes

        people = sam3_people_boxes(sam, frames(), T, text, int(s.mc_max_people), DETECT_EVERY, cancel=self.r.cancel,
                                   progress=self.stage(f'Following "{text}" (SAM 3.1)', 0.0, 0.15))
        self.r.check_cancel()
        if not people:
            raise RuntimeError(f'SAM 3.1 found no "{text}" in this part of the clip. Describe the person '
                               "differently (for example: person, man, dancer).")
        self.log(f"[mocap] {len(people)} person track(s) over {T} frames at {WORK_FPS:g} fps (source {fps:.3g} fps)")

        # ---- motion
        eng = self.engine()
        need_vertices = bool(s.mc_mesh) or "glb" in s.mc_outputs or "preview" in s.mc_outputs
        results30 = []
        span = 0.65 / len(people)
        for i, boxes in enumerate(people):
            lo = 0.15 + i * span
            try:
                opts = ({"vertices": need_vertices, "low_memory": bool(getattr(eng, "app_low_memory", False))}
                        if getattr(eng, "NAME", "") == "flowhmr" else
                        {"smoothing": s.mc_smoothing, "floor": s.mc_floor, "vertices": need_vertices})
                res = eng.reconstruct(frames, fps=WORK_FPS, boxes=boxes, options=opts,
                                      progress=self.stage(f"Person {i + 1}/{len(people)}", lo, lo + span),
                                      cancel=self.r.cancel)
            except Exception as exc:
                if type(exc).__name__ == "Cancelled":
                    raise JobCancelled() from exc
                raise
            if getattr(eng, "NAME", "") == "flowhmr" and s.mc_smoothing in sm.LEVELS:
                res = sm.smooth_motion(res, s.mc_smoothing, reground=False)  # GEM-X smooths inside its engine
            res.frame_index = np.arange(res.frames, dtype=np.int64)
            res.person = {**(res.person or {}), "id": i + 1, "label": f"person{i + 1}", "text": text}
            results30.append(res)
        # one scene: everyone in person 1's world (shared camera), then optionally moved to the origin together
        results30 = scene.shared_world(results30, reground=s.mc_floor == "auto")
        if s.mc_origin:
            results30 = scene.to_origin(results30)
        cleanup = bool(s.mc_foot_lock or s.mc_hand_lock)
        for i, res in enumerate(results30):  # order as verified against RGB MoCap: contact cleanup, then fingers
            if cleanup:
                from ..mocap.correction import correct

                lo = 0.8 + 0.08 * i / len(results30)
                res = correct(res, foot=bool(s.mc_foot_lock), hand=bool(s.mc_hand_lock),
                              flat_ground=bool(s.mc_flat_ground),
                              stay_in_place=bool(s.mc_stay_in_place and s.mc_foot_lock),
                              preset=s.mc_lock_strength or "normal",
                              pelvis_offset=min(max(float(s.mc_hip_cm or 0) / 100, -0.25), 0.25),
                              progress=self.stage(f"Person {i + 1}: contact cleanup", lo,
                                                  lo + 0.08 / len(results30)))
            if s.mc_finger_smoothing:
                res = sm.smooth_fingers(res)
            results30[i] = res
        self.r.check_cancel()
        out_fps = float(s.mc_fps or WORK_FPS)
        results = results30 if abs(out_fps - WORK_FPS) < 1e-3 else [sm.resample(r, out_fps) for r in results30]

        # ---- exports
        self.r.state(self.jid, "process", "Writing the animation files", 0.9)
        out = self.out_dir()
        stem = pp.safe_component(Path(src).stem, "motion") + ("_try3s" if e.get("preview") else "")
        stem = self._stem = f"{stem}_{time.strftime('%H%M%S')}"
        files: Dict[str, str] = {}
        org, rest = False, bool(s.mc_rest_frame)  # origin placement was done for the whole scene above

        def put(key, paths):
            for k, p in enumerate(paths):
                files[key if len(paths) == 1 else f"{key}_{k + 1}"] = str(p)

        if "fbx" in s.mc_outputs:
            put("fbx", ex.export_fbx(results, out / f"{stem}.fbx", rest_pose=s.mc_rest_pose, place_at_origin=org,
                                     leading_rest_frame=rest, include_mesh=bool(s.mc_mesh)))
        if "bvh" in s.mc_outputs:
            put("bvh", ex.export_bvh(results, out / f"{stem}.bvh", place_at_origin=org, leading_rest_frame=rest))
        for target in ("manny", "quinn"):
            if f"ue5_{target}" in s.mc_outputs:
                put(f"ue5_{target}", export_ue5(results, out / f"{stem}_ue5_{target}.fbx", target=target))
        glb_dir = out if "glb" in s.mc_outputs else Path(TEMP_DIR) / "mocap"
        glb_dir.mkdir(parents=True, exist_ok=True)
        put("glb", export_glb(results, glb_dir / f"{stem}.glb", mesh=bool(s.mc_mesh), place_at_origin=org))
        if "face_csv" in s.mc_outputs:
            put("face_csv", self.faces(frames, people, results, text, lead=1 if rest else 0))
        if "npz" in s.mc_outputs:
            put("npz", [r.save(p) for r, p in zip(results, ex.person_paths(results, out / f"{stem}.npz"))])

        # ---- preview video
        if "preview" in s.mc_outputs:
            self.r.state(self.jid, "process", "Rendering the preview video", 0.92)
            size = 960 if max(w, h) > 960 else None
            writer = None
            done = 0
            try:
                for frame in render_preview(frames(), results30, mode=s.mc_preview_mode, size=size,
                                            mesh=bool(s.mc_mesh), start=0):
                    self.r.check_cancel()
                    if writer is None:
                        fh, fw = frame.shape[:2]
                        writer = VideoOutputs(out, f"{stem}_preview", WORK_FPS, (fw, fh), ["rgb_mp4"],
                                              encoding=enc.Encoding.from_settings(s), log_fn=self.log)
                    writer.write(frame, None)
                    done += 1
                    if done % 15 == 0:
                        self.r.state(self.jid, "process", f"Rendering the preview video {done}/{T}",
                                     0.92 + 0.08 * done / max(1, T))
            except BaseException:
                if writer is not None:
                    writer.abort()
                raise
            if writer is not None:
                files["preview"] = writer.close()["rgb_mp4"]
        self.r.emit({"t": "item", "job": self.jid, "index": 1, "total": 1, "input": src, "outputs": files,
                     "model": s.mc_engine})
        return {"people": [{"person": k + 1, "frames": int(r.frames)} for k, r in enumerate(results)],
                "fps": out_fps, "output_dir": str(out), "notes": self.notes,
                "view": list(scene.view_camera(results30)),
                "range_s": [round(a / fps, 3), round(b / fps, 3)], "seconds_total": round(time.time() - t_start, 1)}
