"""SAM 3.1 Studio jobs: find objects on a picture / video frame ("sam_find") and render effects plus exports for a
picture, a folder of pictures or a video ("sam_run").

extra (from ui/studio.py):
  media: "image" | "video" | "folder"
  concepts: ["person", "dog"]          every instance of each concept, labelled with it
  objects: [{"points": [[x, y]], "labels": [1], "box": [x0, y0, x1, y1] | None}]   one object each (clicks / box)
  exemplar: [x0, y0, x1, y1] | None     example box: find more objects like it (with each concept, or alone)
  frame_index: video frame the prompts were made on
  keep: [object numbers] | None        the numbers ticked after Find (None = all)
  start_s / end_s / preview            video range
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..processing import sam_fx as fx
from ..settings import AppSettings

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif"}
PREVIEW_SECONDS = 3.0


def _area_ok(mask, min_area_pct: float) -> bool:
    if min_area_pct <= 0:
        return True
    m = np.asarray(mask)
    return float((m > 0.5).mean()) * 100.0 >= min_area_pct


def _drop_cross_concept_duplicates(dets: List[dict], iou_max: float = 0.6) -> List[dict]:
    """One object found under two concepts (a shield also matched as "treasure chest") keeps only its best-scoring
    label. Only concept matches with different labels are compared; nested objects (a person and their hat) overlap
    little by IoU and both stay. Order is kept."""
    idx = [i for i, d in enumerate(dets) if d.get("concept")]
    if len({dets[i]["label"] for i in idx}) < 2:
        return dets
    small = {}
    for i in idx:
        m = np.asarray(dets[i]["mask"])
        k = max(1, max(m.shape[:2]) // 256)
        small[i] = m[::k, ::k] > 0.5
    drop = set()
    for i in sorted(idx, key=lambda i: -float(dets[i]["score"])):
        if i in drop:
            continue
        for j in idx:
            if j == i or j in drop or dets[j]["label"] == dets[i]["label"] or small[i].shape != small[j].shape:
                continue
            inter = np.logical_and(small[i], small[j]).sum()
            union = np.logical_or(small[i], small[j]).sum()
            if union and inter / union > iou_max and float(dets[j]["score"]) <= float(dets[i]["score"]):
                drop.add(j)
    return [d for k, d in enumerate(dets) if k not in drop]


def detect(sam, rgb: np.ndarray, s: AppSettings, extra: dict, log=None) -> List[dict]:
    """Everything the prompts select on one picture, numbered 1..N:
    [{"id", "label", "score", "mask" (float HxW numpy), "box"}]."""
    concepts = [c for c in (extra.get("concepts") or []) if str(c).strip()]
    objects = [o for o in (extra.get("objects") or []) if o.get("points") or o.get("box")]
    exemplar = extra.get("exemplar")
    out: List[dict] = []
    kw = dict(score_threshold=float(s.sam_score), max_objects=int(s.sam_max_objects))
    for c in concepts:
        for d in sam.segment_image(rgb, text=c, box=exemplar, **kw):
            out.append({"label": c, "score": float(d["score"]), "mask": d["mask"], "box": d["box"], "concept": True})
    before = len(out)
    out = _drop_cross_concept_duplicates(out)
    if log and before != len(out):
        log(f"[SAM 3.1] {before - len(out)} objects matched two concepts: each keeps its best label")
    if exemplar is not None and not concepts:
        for d in sam.segment_image(rgb, text="visual", box=exemplar, **kw):
            out.append({"label": "similar", "score": float(d["score"]), "mask": d["mask"], "box": d["box"]})
    for k, o in enumerate(objects):
        pts = o.get("points") or None
        found = sam.segment_image(rgb, points=pts, point_labels=o.get("labels") or None, box=o.get("box"))[:1]
        for d in found:
            out.append({"label": o.get("name") or f"object {k + 1}", "score": float(d["score"]), "mask": d["mask"],
                        "box": d["box"]})
    before = len(out)
    out = [d for d in out if _area_ok(d["mask"], float(s.sam_min_area))]
    if log and before != len(out):
        log(f"[SAM 3.1] dropped {before - len(out)} objects smaller than {s.sam_min_area:g} % of the picture")
    out = out[: max(1, int(s.sam_max_objects))]
    for i, d in enumerate(out):
        d["id"] = i + 1
    return out


def fx_options(s: AppSettings, size_wh=None) -> fx.FxOptions:
    from ..processing import postprocess as pp

    bg = None
    if s.sam_effect == "replace_bg" and s.sam_bg_image and Path(s.sam_bg_image).is_file() and size_wh:
        img = pp.load_image(s.sam_bg_image)[0]
        bg = pp._cover_resize(pp.as_rgb_uint8(img), int(size_wh[0]), int(size_wh[1]))
    return fx.FxOptions(effect=s.sam_effect, strength=int(s.sam_strength), color=pp.parse_color(s.sam_color, (0, 255, 0)),
                        bg_image=bg, grow_px=int(s.sam_grow_px), feather_px=int(s.sam_feather_px),
                        hl_opacity=float(s.sam_hl_opacity), hl_items=list(s.sam_hl_items or []))


class StudioJob:
    def __init__(self, runner, job: dict):
        self.r = runner
        self.job = job
        self.jid = job["id"]
        self.s = AppSettings.from_dict(job.get("settings"))
        self.extra = job.get("extra") or {}
        self._last = 0.0

    # --------------------------------------------------------------- helpers
    def log(self, msg: str):
        self.r.log(msg, self.jid)

    def out_dir(self) -> Path:
        d = Path(self.job.get("output_dir") or self.s.output_dir) / "sam3"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def sam(self):
        self.r.free_for_video({"sam3", "mam2"} if self.s.sam_matte == "mam2" else {"sam3"}, self.s)
        return self.r.get_video_engine(self.jid, "sam3", self.s)

    def mam2(self):
        """Matting Anything 2 for soft edges; below 24 GB SAM 3.1 leaves the GPU first (its masks are already made)."""
        from .. import vram

        if vram.effective_tier(self.s.vram_preset) < 24:
            self.r.drop_video("sam3")
        return self.r.get_video_engine(self.jid, "mam2", self.s)

    def matter_size(self):
        from .. import vram
        from .video_job import mam2_matter_size

        return mam2_matter_size(self.s.mam2_max_size, vram.effective_tier(self.s.vram_preset))

    def soften(self, rgb: np.ndarray, masks: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """Each object's SAM mask -> its Matting Anything 2 alpha (same ids)."""
        if not masks:
            return masks
        self.r.state(self.jid, "process", "Matting Anything 2: soft edges", 0.6)
        mam = self.mam2()
        out = mam.matte_image(rgb, [{"obj_id": int(k), "mask": np.asarray(m) > 0.5} for k, m in masks.items()],
                              matter_max_size=self.matter_size())
        if not isinstance(out, dict):
            out = {next(iter(masks)): out}
        # each soft matte stays around its own object: MAM2 also gives faint alpha to the other objects in the
        # picture, which showed as their outlines in every cut-out
        from .video_job import restrict_to_subject

        grow = max(8, round(0.015 * min(rgb.shape[:2])))
        res = {}
        for k, v in out.items():
            a = np.asarray(v, np.float32)
            own = masks.get(int(k))
            if own is not None:
                a = restrict_to_subject(a, np.asarray(own, np.float32), grow, device="cpu")
                a = a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a, np.float32)
            res[int(k)] = a
        return res

    def progress(self, done: int, total: int, started: float, what: str):
        now = time.time()
        if now - self._last < 0.25 and done < total:
            return
        self._last = now
        g = min(1.0, done / max(1, total))
        el = now - started
        self.r.state(self.jid, "process", f"{what} {done}/{total}", g, el / g * (1 - g) if g > 0 else None,
                     total=total, done=done)

    def load_picture(self, path: str) -> np.ndarray:
        from ..processing import postprocess as pp

        return pp.as_rgb_uint8(pp.load_image(path)[0])

    def read_frame(self, src: str, index: int) -> np.ndarray:
        from ..processing.video import iter_frames

        fr = next(iter(iter_frames(src, start=index, end=index + 1)), None)
        if fr is None:
            raise RuntimeError(f"Could not read frame {index} of {Path(src).name}")
        return fr

    def _need_prompts(self):
        e = self.extra
        if not ([c for c in (e.get("concepts") or []) if str(c).strip()] or e.get("exemplar")
                or [o for o in (e.get("objects") or []) if o.get("points") or o.get("box")]):
            raise RuntimeError("Type one or more concepts (for example: person, dog) or click / box an object first.")

    # --------------------------------------------------------------- find
    def find(self) -> dict:
        from PIL import Image

        from ..ui import subject as subj

        self._need_prompts()
        e, src = self.extra, self.job["inputs"][0]
        media = e.get("media", "image")
        idx = max(0, int(e.get("frame_index") or 0))
        rgb = self.read_frame(src, idx) if media == "video" else self.load_picture(src)
        sam = self.sam()
        self.r.check_cancel()
        self.r.state(self.jid, "process", "Finding objects with SAM 3.1", 0.5)
        t0 = time.time()
        dets = detect(sam, rgb, self.s, e, self.log)
        h, w = rgb.shape[:2]
        sc = min(1.0, subj.DISPLAY_SIDE / max(h, w))
        disp = rgb if sc >= 1.0 else np.asarray(Image.fromarray(rgb).resize((round(w * sc), round(h * sc)),
                                                                            Image.BILINEAR))
        opts = fx.FxOptions(effect="highlight", hl_opacity=0.5, hl_items=("numbers", "labels", "scores", "outline"))
        frame, _a = fx.render(disp, [d["mask"] for d in dets], [d["id"] for d in dets],
                              {d["id"]: d["label"] for d in dets}, opts, {d["id"]: d["score"] for d in dets})
        pts, labs = [], []
        for o in e.get("objects") or []:
            pts += o.get("points") or []
            labs += o.get("labels") or []
        img = subj.draw_points(frame, pts, labs, to_display=sc) if pts else Image.fromarray(frame)
        for box in [o.get("box") for o in e.get("objects") or [] if o.get("box")] + ([e["exemplar"]] if e.get("exemplar") else []):
            img = draw_box(img, box, sc, dashed=box is e.get("exemplar"))
        path = subj.save_pick(img, "studio")
        cands = [{"obj_id": d["id"], "label": d["label"], "score": round(d["score"], 4),
                  "box": [round(v, 1) for v in d["box"]]} for d in dets]
        self.r.emit({"t": "item", "job": self.jid, "index": 1, "total": 1, "input": src, "outputs": {"overlay": path},
                     "candidates": cands, "seconds": round(time.time() - t0, 2), "model": "sam3"})
        return {"found": len(dets), "frame_index": idx}

    # --------------------------------------------------------------- pictures
    def picture(self, sam, src: str, exporter: Optional[fx.Exporter], out_dir: Path, keep=None, index: int = 0,
                total: int = 1) -> Dict[str, object]:
        from PIL import Image

        s = self.s
        rgb = self.load_picture(src)
        h, w = rgb.shape[:2]
        dets = detect(sam, rgb, s, self.extra, self.log)
        if keep is not None:
            ks = {int(k) for k in keep}
            dets = [d for d in dets if d["id"] in ks]
        masks = {d["id"]: np.asarray(d["mask"], np.float32) for d in dets}
        if s.sam_matte == "mam2":
            masks = self.soften(rgb, masks)
        else:
            masks = {k: fx.harden(m) for k, m in masks.items()}
        labels = {d["id"]: d["label"] for d in dets}
        scores = {d["id"]: d["score"] for d in dets}
        stem = Path(src).stem
        outs: Dict[str, object] = {}
        ex = set(s.sam_exports or [])
        if "effect" in ex:
            frame, alpha = fx.render(rgb, list(masks.values()), list(masks.keys()), labels, fx_options(s, (w, h)),
                                     scores)
            p = out_dir / f"{stem}_{s.sam_effect}.png"
            if alpha is not None:
                Image.fromarray(np.dstack([frame, (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)]), "RGBA").save(p)
            else:
                Image.fromarray(frame).save(p)
            outs["effect"] = str(p)
        if "object_masks" in ex and masks:
            outs["object_masks"] = fx.save_object_masks(out_dir, stem, masks, labels)
        if "cutouts" in ex and masks:
            outs["cutouts"] = fx.save_cutouts(out_dir, stem, rgb, masks, labels)
        if exporter is not None:
            exporter.add(index, masks, labels, scores, file_name=Path(src).name, size=(h, w))
        outs["found"] = len(dets)
        outs["labels"] = sorted({d["label"] for d in dets})
        return outs

    def run_pictures(self) -> dict:
        from .runner import image_files

        s, e = self.s, self.extra
        media = e.get("media", "image")
        if media == "folder":
            folder = self.job.get("input_dir") or (self.job.get("inputs") or [""])[0]
            paths = [str(p) for p in image_files(folder, bool(e.get("recursive")))]
            if not paths:
                raise RuntimeError(f"No pictures in {folder}")
            if not [c for c in (e.get("concepts") or []) if str(c).strip()]:
                raise RuntimeError("A folder needs concepts (for example: person, car): clicks belong to one picture.")
            e = dict(e, objects=[], exemplar=None)
            self.extra = e
            stem = fx.safe_name(Path(folder).name, "folder")
            out_dir = self.out_dir() / stem
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._need_prompts()
            paths = [self.job["inputs"][0]]
            stem = Path(paths[0]).stem
            out_dir = self.out_dir()
        kinds = [k for k in (s.sam_exports or []) if k in ("json", "coco", "yolo", "csv", "id_map")]
        exporter = fx.Exporter(out_dir, stem, kinds, is_video=False, source=paths[0] if len(paths) == 1 else
                               str(Path(paths[0]).parent)) if kinds else None
        sam = self.sam()
        t0 = time.time()
        found = 0
        keep = e.get("keep") if media != "folder" else None
        for i, p in enumerate(paths):
            self.r.check_cancel()
            outs = self.picture(sam, p, exporter, out_dir, keep=keep, index=i, total=len(paths))
            found += int(outs.get("found", 0))
            files = {k: v for k, v in outs.items() if k not in ("found", "labels")}
            self.r.emit({"t": "item", "job": self.jid, "index": i + 1, "total": len(paths), "input": p,
                         "outputs": _flat(files), "found": outs.get("found", 0), "model": "sam3"})
            self.progress(i + 1, len(paths), t0, "Picture")
        paths_out = exporter.close() if exporter else {}
        if paths_out:
            self.r.emit({"t": "item", "job": self.jid, "index": len(paths), "total": len(paths), "input": "",
                         "outputs": paths_out, "model": "sam3", "exports": True})
        return {"pictures": len(paths), "objects": found, "output_dir": str(out_dir),
                "per_image_s": round((time.time() - t0) / max(1, len(paths)), 3)}

    # --------------------------------------------------------------- video
    def scene_cuts(self, src: str, a: int, b: int, min_gap: int = 1) -> List[int]:
        """Source frames in (a, b) that start a new shot (VRMBG-3.0's tested hard-cut detector, CPU). Cuts less
        than ``min_gap`` frames apart form one burst (flashes, strobe edits) and only its last cut is kept: the
        steady shot starts after the burst, and shots of a frame or two would only restart the tracker."""
        from ..engines.vrmbg3_engine import SceneCutDetector
        from .video_job import FramePump

        det, cuts, last = SceneCutDetector(), [], 0
        self.r.state(self.jid, "process", "Looking for scene cuts", 0.0)
        pump = FramePump(src, a, b, 1)
        try:
            for i, rgb in pump:
                self.r.check_cancel()
                if det(rgb):
                    if cuts and a + i - last < min_gap:
                        cuts[-1] = a + i  # same burst: the later cut starts the steady shot
                    else:
                        cuts.append(a + i)
                    last = a + i
        finally:
            pump.stop()
        return cuts

    def track_shots(self, sam, src: str, a: int, b: int, k: int, cuts: List[int], prompts: list, mode: str,
                    concepts: List[str], labels: Dict[int, str]):
        """SAM 3.1 tracking of frames [a, b) one shot at a time. A tracker carried over a hard cut pastes the last
        shot's objects onto the new one (speckled masks, many duplicate labels), so every shot starts fresh: the
        picked shot with the prompts, the others with the concepts as text prompts (clicked objects end with their
        shot). Yields (frame - a, {object id: mask}); numbers stay unique over the shots; ``labels`` is filled in
        place as objects appear. Without cuts this is the plain single tracking run."""
        from .video_job import FramePump

        s = self.s
        base = dict(labels)
        labels.clear()
        bounds = [a] + [c for c in cuts if a < c < b] + [b]
        offset = 0
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            n = s1 - s0
            picked = s0 <= k < s1
            if picked:
                pr, md = [dict(p, frame_index=k - s0) for p in prompts], mode
            elif concepts and not self.extra.get("exemplar"):
                pr, md = [{"frame_index": 0, "obj_id": 1, "text": c} for c in concepts], "all_instances"
            else:
                pr, md = None, mode
            if not pr:
                for i in range(n):
                    yield s0 - a + i, {}
                continue
            gen = sam.track_video(FramePump(src, s0, s1, 1), pr, mode=md, cancel=self.r.cancel, num_frames=n,
                                  score_threshold=float(s.sam_score), new_object_threshold=float(s.sam_new_threshold),
                                  detect_every=max(1, int(s.sam_detect_every) or 1),
                                  max_objects=int(s.sam_max_objects), non_overlap=bool(s.sam_non_overlap),
                                  return_torch=True)
            st = _gen_self(gen)
            top = 0
            for i, masks in gen:
                for oid in masks:
                    if oid + offset not in labels:
                        info = (getattr(st, "obj_info", None) or {}).get(oid) or {}
                        name = (base.get(oid) if picked else None) or info.get("text")
                        if name:
                            labels[oid + offset] = name
                if masks:
                    top = max(top, max(int(o) for o in masks))
                yield s0 - a + i, {int(o) + offset: m for o, m in masks.items()}
            offset += top

    def run_video(self) -> dict:
        from ..processing import encoding as enc
        from ..processing.video import VideoOutputs, probe
        from .video_job import FramePump, _lockstep

        self._need_prompts()
        s, e, src = self.s, self.extra, self.job["inputs"][0]
        info = probe(src)
        fps = float(info.get("fps") or 25.0)
        n = int(info.get("frames") or 0)
        w, h = int(info["width"]), int(info["height"])
        t0s, t1s = float(e.get("start_s") or 0), float(e.get("end_s") or 0)
        if e.get("preview"):
            t1s = t0s + PREVIEW_SECONDS if not t1s else min(t1s, t0s + PREVIEW_SECONDS)
        a = max(0, min(max(0, n - 1), int(round(t0s * fps))))
        b = n if not t1s else max(a + 1, min(n, int(round(t1s * fps))))
        total = max(1, b - a)
        k = max(a, min(b - 1, int(e.get("frame_index") or a)))
        frame_k = self.read_frame(src, k)
        sam = self.sam()
        self.r.check_cancel()
        self.r.state(self.jid, "process", "SAM 3.1: finding the objects", 0.0)
        dets = detect(sam, frame_k, s, e, self.log)
        keep = e.get("keep")
        labels: Dict[int, str] = {}
        objects = [o for o in (e.get("objects") or []) if o.get("points") or o.get("box")]
        concepts = [c for c in (e.get("concepts") or []) if str(c).strip()]
        soft = s.sam_matte == "mam2"
        want_new = int(s.sam_detect_every) > 0 and bool(concepts) and not e.get("exemplar")
        if want_new and soft:
            self.log("[Studio] Matting Anything 2 follows the objects found on the picked frame; objects that appear "
                     "later are not added (set Edges to SAM 3.1 masks for that)")
            want_new = False
        all_kept = keep is None or {int(x) for x in keep} >= {d["id"] for d in dets}
        if want_new and all_kept:
            # concepts as text prompts: every match now and new ones later; click objects keep their own ids
            prompts = []
            for j, o in enumerate(objects):
                prompts.append({"frame_index": k - a, "obj_id": j + 1, "points": o.get("points") or None,
                                "labels": o.get("labels") or None, "box": o.get("box")})
                labels[j + 1] = o.get("name") or f"object {j + 1}"
            for c in concepts:
                prompts.append({"frame_index": k - a, "obj_id": len(objects) + 1, "text": c})
            mode = "all_instances"
        else:
            if keep is not None:
                ks = {int(x) for x in keep}
                dets = [d for d in dets if d["id"] in ks]
            if not dets:
                raise RuntimeError("SAM 3.1 found nothing to follow on the picked frame. Try other concepts, a lower "
                                   "confidence, another frame, or clicks.")
            prompts = [{"frame_index": k - a, "obj_id": d["id"], "mask": np.asarray(d["mask"]) > 0.5} for d in dets]
            labels.update({d["id"]: d["label"] for d in dets})
            mode = "selected"
        ex = set(s.sam_exports or [])
        out_dir = self.out_dir()
        stem = Path(src).stem + (f"_try_{t0s:g}s" if e.get("preview") else (f"_{t0s:g}-{t1s:g}s" if (t0s or t1s) else ""))
        encoding = enc.Encoding.from_settings(s)
        common = dict(audio_from=src, audio_start=a / fps, audio_duration=total / fps, encoding=encoding,
                      log_fn=self.log)
        writer = None
        eff = s.sam_effect
        if "effect" in ex:
            kind = "webm_alpha" if eff in fx.ALPHA_EFFECTS else "mask_mp4" if eff == "mask" else "rgb_mp4"
            writer = VideoOutputs(out_dir, f"{stem}_{eff}", fps, (w, h), [kind], **common)
        kinds = [x for x in ex if x in ("json", "coco", "yolo", "csv", "id_map")]
        exporter = fx.Exporter(out_dir, stem, kinds, is_video=True, fps=fps, size=(w, h), source=src) if kinds else None
        obj_writers: Dict[int, VideoOutputs] = {}
        opts = fx_options(s, (w, h))
        if soft:
            # Matting Anything 2 follows the picked objects itself (SAM 3.1 masks as its prompts) and gives each one
            # a soft matte (hair, fur, motion blur) instead of a hard mask
            mam = self.mam2()
            self.r.state(self.jid, "process", "Matting Anything 2: following the objects", 0.0)
            tracked = mam.track_video(_reader(src, a, b), prompts, matter_max_size=self.matter_size(),
                                      cancel=self.r.cancel, num_frames=total, output="torch")
        else:
            cuts = self.scene_cuts(src, a, b, max(6, round(fps * 0.4))) if (s.video_scene_reset and total > 1) else []
            if cuts:
                self.log(f"[Studio] {len(cuts)} scene cut(s): each shot is followed on its own"
                         + (" (the concepts are found again in every shot)" if concepts and not e.get("exemplar")
                            else " (the picked objects end with their shot)"))
            tracked = self.track_shots(sam, src, a, b, k, cuts, prompts, mode, concepts, labels)
        run_state = _gen_self(tracked) if soft else None  # the SAM 3.1 shots name their objects in track_shots
        pump = FramePump(src, a, b, 1)
        started, done, seen = time.time(), 0, set()
        zero = np.zeros((h, w), np.uint8)
        try:
            for (i, masks), (_j, rgb) in _lockstep(tracked, pump):
                self.r.check_cancel()
                if not soft:
                    masks = {o: fx.harden(m) for o, m in masks.items()}
                if run_state is not None:
                    for oid, inf in getattr(run_state, "obj_info", {}).items():
                        if oid not in labels and inf.get("text"):
                            labels[oid] = inf["text"]
                ids = sorted(masks)
                seen.update(ids)
                if writer is not None:
                    frame, alpha = fx.render(rgb, [masks[o] for o in ids], ids, labels, opts)
                    if eff in fx.ALPHA_EFFECTS:
                        writer.write(rgb, alpha)
                    elif eff == "mask":
                        writer.write(rgb, frame)
                    else:
                        writer.write(frame, frame[..., 0])
                if exporter is not None:  # torch masks: statistics on the GPU, file writes on a thread
                    exporter.add(a + i, {o: masks[o] for o in ids}, labels, size=(h, w))
                if "object_masks" in ex:
                    for o in ids:
                        if o not in obj_writers and len(obj_writers) < fx.MAX_OBJECT_VIDEOS:
                            ow = VideoOutputs(out_dir, f"{stem}_obj{o:02d}_{fx.safe_name(labels.get(o, 'object'))}", fps,
                                              (w, h), ["mask_mp4"], encoding=encoding, log_fn=self.log)
                            for _ in range(done):  # frames before the object appeared
                                ow.write(rgb, zero)
                            obj_writers[o] = ow
                    for o, ow in obj_writers.items():
                        ow.write(rgb, masks[o] if o in masks else zero)
                done += 1
                self.progress(done, total, started, "Frame")
        except BaseException:
            pump.stop()
            for wr in [writer, *obj_writers.values()]:
                if wr is not None:
                    wr.abort()
            raise
        pump.stop()
        files: Dict[str, object] = {}
        if writer is not None:
            files.update({f"effect_{k2}": v for k2, v in writer.close().items()})
        if obj_writers:
            files["object_masks"] = [ow.close()["mask_mp4"] for ow in obj_writers.values()]
            if len(seen) > len(obj_writers):
                self.log(f"[SAM 3.1] mask videos were written for the first {fx.MAX_OBJECT_VIDEOS} objects; the ID map "
                         "export holds all of them")
        if exporter is not None:
            files.update(exporter.close())
        self.r.emit({"t": "item", "job": self.jid, "index": 1, "total": 1, "input": src, "outputs": _flat(files),
                     "model": "sam3"})
        el = time.time() - started
        return {"frames": done, "objects": len(seen), "labels": sorted(set(labels.values())), "output_dir": str(out_dir),
                "fps_processing": round(done / el, 2) if el > 0 else 0, "range_s": [round(a / fps, 3), round(b / fps, 3)],
                "notes": list(writer.notes) if writer is not None else []}

    def run(self) -> dict:
        if self.job["kind"] == "sam_find":
            return self.find()
        if self.extra.get("media") == "video":
            return self.run_video()
        return self.run_pictures()


def _flat(files: Dict[str, object]) -> Dict[str, str]:
    """{kind: path | [paths]} -> {kind or kind_N: path} (the UI lists every file)."""
    out = {}
    for k, v in files.items():
        if isinstance(v, (list, tuple)):
            for i, p in enumerate(v):
                out[f"{k}_{i + 1}"] = str(p)
        elif v:
            out[k] = str(v)
    return out


def _reader(src: str, start: int, end: int):
    """Re-openable reader for Matting Anything 2: fn(a=0, b=None) -> iter (rel, rgb) of source frames [start, end)."""
    from .video_job import FramePump

    def fn(a: int = 0, b: Optional[int] = None):
        pump = FramePump(src, start + int(a), end if b is None else min(end, start + int(b)), 1, base=start)
        try:
            yield from pump
        finally:
            pump.stop()
    return fn


def _gen_self(gen):
    """The tracker run object behind SAM3Engine.track_video's generator (its obj_info labels objects found later)."""
    try:
        return gen.gi_frame.f_locals.get("self")
    except Exception:
        return None


def draw_box(img, box, scale: float, dashed: bool = False):
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = [float(v) * scale for v in box]
    col = (241, 196, 15) if dashed else (46, 204, 113)
    wd = max(2, round(max(img.size) / 300))
    if not dashed:
        d.rectangle([x0, y0, x1, y1], outline=col, width=wd)
        return img
    step = max(6, wd * 4)
    for x in np.arange(x0, x1, step * 2):
        d.line([x, y0, min(x + step, x1), y0], fill=col, width=wd)
        d.line([x, y1, min(x + step, x1), y1], fill=col, width=wd)
    for y in np.arange(y0, y1, step * 2):
        d.line([x0, y, x0, min(y + step, y1)], fill=col, width=wd)
        d.line([x1, y, x1, min(y + step, y1)], fill=col, width=wd)
    return img
