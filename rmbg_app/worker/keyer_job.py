"""Green Screen Keyer (CorridorKey) jobs: a one-frame preview and pictures / folders.

kind "ck_preview": one picture or one video frame -> a 2x2 sheet (source, hint, alpha, result over a checkerboard).
kind "ck_run":     a picture or a folder of pictures -> the outputs ticked in the tab (cut-out, premultiplied,
                   16-bit alpha, foreground colour, composite, hint).
Videos run as "video" jobs with the CorridorKey engine (worker/video_job.py), which uses the same hint and keyer
settings through ``hint_for`` / ``key``.

The hint (coarse alpha, white = subject) comes from: a colour key, SAM 3.1 (text), the image model of the first
tab, or the user's own matte. Hints are computed for every input first and the keyer runs second, so the two
models never need to be in VRAM together.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from .. import catalog
from ..processing import sam_fx as fx
from ..settings import AppSettings

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
VID_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


# ------------------------------------------------------------------------------------------------ shared helpers
def hint_params(s: AppSettings, h: int, w: int, source: str = "") -> dict:
    """The preset's hint shaping, with the erode / dilate / blur sliders replacing its values when set.
    Automatic: Coarse for SAM 3.1 masks (hard masks, as the keyer was trained on eroded, blurred hints), Soft for
    AI mattes, colour keys and the user's own mattes."""
    from ..engines.corridorkey import hints

    preset = s.ck_hint_preset
    if preset not in hints.HINT_PRESETS:
        preset = "coarse" if source == "subject" else "soft"
    p = hints.default_hint_params(h, w, preset)
    if int(s.ck_erode_px) > 0:
        p["erode_px"] = int(s.ck_erode_px)
    if int(s.ck_dilate_px) > 0:
        p["dilate_px"] = int(s.ck_dilate_px)
    if float(s.ck_blur_px) > 0:
        p["blur_px"] = float(s.ck_blur_px)
    return p


def shape(s: AppSettings, hint, device: str = "cpu", source: str = "") -> np.ndarray:
    """Hint (float [0, 1], uint8 or bool) -> float32 [0, 1] shaped by the preset and sliders (as is for 'soft').
    SAM 3.1 masks are probabilities: they become hard masks at SAM's own 0.5 boundary first."""
    from ..engines.corridorkey import hints

    a = np.asarray(hint)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    else:
        a = a.astype(np.float32, copy=False)
    if source == "subject":
        a = (a > 0.5).astype(np.float32)
    p = hint_params(s, *a.shape[:2], source=source)
    if p["threshold"] is None and not p["erode_px"] and not p["dilate_px"] and not p["blur_px"]:
        return np.clip(a, 0.0, 1.0)
    return hints.shape_hint(a, device=device, **p)


def chroma(s: AppSettings, rgb: np.ndarray, screen: str) -> np.ndarray:
    from ..engines.corridorkey import hints

    lo = float(min(max(s.ck_tolerance, 0.02), 0.4))
    return hints.chroma_hint(rgb, screen, tol=(lo, lo + 0.12))


def key(eng, rgb: np.ndarray, hint: np.ndarray, s: AppSettings, cancel=None):
    """-> (fg uint8 HxWx3 straight sRGB, alpha float32 HxW) with the tab's keyer settings."""
    return eng.key(rgb, hint, despill=float(s.ck_despill), despeckle=bool(s.ck_despeckle),
                   despeckle_size=int(s.ck_despeckle_size), refiner_scale=float(s.ck_refiner),
                   solid_source=float(s.ck_solid), cancel=cancel)


def read_matte(path: str, size_hw) -> np.ndarray:
    """A user's hint picture: alpha channel when it has one, else grey; float32 [0, 1] at size_hw."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "PA") and im.getchannel("A").getextrema() != (255, 255):
            m = im.getchannel("A")
        else:
            m = im.convert("L")
        if m.size != (size_hw[1], size_hw[0]):
            m = m.resize((size_hw[1], size_hw[0]), Image.BILINEAR)
        return np.asarray(m, np.float32) / 255.0


def read_matte_array(frame: np.ndarray, size_hw) -> np.ndarray:
    """A frame of the user's matte video (RGB, white = subject) -> float32 [0, 1] at size_hw."""
    a = np.asarray(frame)
    m = a[..., 3] if (a.ndim == 3 and a.shape[-1] == 4) else (a.max(-1) if a.ndim == 3 else a)
    if m.shape[:2] != tuple(size_hw):
        m = np.asarray(Image.fromarray(m).resize((size_hw[1], size_hw[0]), Image.BILINEAR))
    return m.astype(np.float32) / (255.0 if m.dtype == np.uint8 else 1.0)


def hint_file_for(s: AppSettings, src: str, index: int = 0) -> Optional[str]:
    """The user's hint for one input: a picture, a folder with the same file names (any picture extension), or a
    frame of a hint video (handled by the caller)."""
    f = (s.ck_hint_file or "").strip().strip('"')
    if not f:
        return None
    if os.path.isdir(f):
        stem = Path(src).stem
        for ext in IMG_EXT:
            for cand in (Path(f) / f"{stem}{ext}", Path(f) / f"{stem}{ext.upper()}"):
                if cand.is_file():
                    return str(cand)
        return None
    return f if os.path.isfile(f) else None


def bg_for(s: AppSettings, h: int, w: int) -> np.ndarray:
    """Composite background, float sRGB 0..1 HxWx3: the picture (cover-fitted) or the colour."""
    if s.ck_bg_image and os.path.isfile(s.ck_bg_image):
        with Image.open(s.ck_bg_image) as im:
            im = im.convert("RGB")
            sc = max(w / im.width, h / im.height)
            im = im.resize((max(w, round(im.width * sc)), max(h, round(im.height * sc))), Image.LANCZOS)
            x0, y0 = (im.width - w) // 2, (im.height - h) // 2
            return np.asarray(im.crop((x0, y0, x0 + w, y0 + h)), np.float32) / 255.0
    c = (s.ck_bg_color or "#1F2937").lstrip("#")
    rgb = tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) if len(c) >= 6 else (31, 41, 55)
    return np.broadcast_to(np.asarray(rgb, np.float32) / 255.0, (h, w, 3)).copy()


def save_outputs(s: AppSettings, out_dir: Path, stem: str, rgb: np.ndarray, fg: np.ndarray, alpha: np.ndarray,
                 hint: Optional[np.ndarray]) -> Dict[str, str]:
    from ..engines.corridorkey import color

    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = list(s.ck_outputs or ["rgba"])
    a8 = (np.clip(alpha, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    paths: Dict[str, str] = {}

    def name(suffix: str, ext: str) -> Path:
        p = out_dir / f"{stem}{suffix}{ext}"
        if p.exists() and not s.overwrite:
            i = 2
            while (out_dir / f"{stem}{suffix}_{i}{ext}").exists():
                i += 1
            p = out_dir / f"{stem}{suffix}_{i}{ext}"
        return p

    if "rgba" in kinds:
        p = name("_keyed", ".png")
        Image.fromarray(np.dstack([fg, a8])).save(p)
        paths["rgba"] = str(p)
    if "premult" in kinds:
        pm = (fg.astype(np.float32) * alpha[..., None] + 0.5).clip(0, 255).astype(np.uint8)
        p = name("_premultiplied", ".png")
        Image.fromarray(np.dstack([pm, a8])).save(p)
        paths["premult"] = str(p)
    if "alpha" in kinds:
        p = name("_alpha", ".png")
        a16 = (np.clip(alpha, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
        fx._save_png16(a16, p)
        paths["alpha"] = str(p)
    if "fg" in kinds:
        p = name("_foreground", ".png")
        Image.fromarray(fg).save(p)
        paths["fg"] = str(p)
    if "comp" in kinds:
        h, w = alpha.shape[:2]
        p = name("_composite", ".jpg")
        Image.fromarray(color.composite(fg, alpha, bg_for(s, h, w))).save(p, quality=95)
        paths["comp"] = str(p)
    if "hint" in kinds and hint is not None:
        p = name("_hint", ".png")
        Image.fromarray((np.clip(hint, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(p)
        paths["hint"] = str(p)
    return paths


def preview_sheet(rgb: np.ndarray, hint: np.ndarray, fg: np.ndarray, alpha: np.ndarray, labels: List[str],
                  side: int = 900) -> Image.Image:
    """2x2 sheet: source | hint / alpha | result over a checkerboard, each tile at most ``side`` px."""
    from ..engines.corridorkey import color

    h, w = alpha.shape[:2]
    sc = min(1.0, side / max(h, w))
    tw, th = max(1, round(w * sc)), max(1, round(h * sc))

    def tile(a: np.ndarray) -> Image.Image:
        im = Image.fromarray(a)
        return im.convert("RGB").resize((tw, th), Image.BILINEAR) if im.size != (tw, th) else im.convert("RGB")

    small_fg = np.asarray(Image.fromarray(fg).resize((tw, th), Image.BILINEAR))
    small_a = np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(
        (tw, th), Image.BILINEAR), np.float32) / 255.0
    comp = color.composite(small_fg, small_a, color.checkerboard(th, tw, max(8, tw // 40)))
    tiles = [tile(rgb), tile((np.clip(hint, 0, 1) * 255 + 0.5).astype(np.uint8)),
             tile((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)), Image.fromarray(comp)]
    gap = 6
    sheet = Image.new("RGB", (2 * tw + gap, 2 * th + gap), (24, 24, 27))
    d = ImageDraw.Draw(sheet)
    f = fx._font(max(14, round(max(tw, th) / 34)))
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        x, y = (k % 2) * (tw + gap), (k // 2) * (th + gap)
        sheet.paste(t, (x, y))
        tb = d.textbbox((0, 0), lab, font=f)
        pad = 5
        d.rounded_rectangle([x + 8, y + 8, x + 8 + tb[2] - tb[0] + 2 * pad, y + 8 + tb[3] - tb[1] + 2 * pad],
                            radius=pad, fill=(17, 24, 39))
        d.text((x + 8 + pad - tb[0], y + 8 + pad - tb[1]), lab, fill=(255, 255, 255), font=f)
    return sheet


# ------------------------------------------------------------------------------------------------ the job
class KeyerJob:
    def __init__(self, runner, job: dict):
        self.r = runner
        self.job = job
        self.jid = job["id"]
        self.s = AppSettings.from_dict(job.get("settings"))
        self.extra = job.get("extra") or {}
        self.kind = job["kind"]

    def log(self, msg: str):
        self.r.log(msg, self.jid)

    # ---- inputs
    def inputs(self) -> List[str]:
        if self.job.get("input_dir"):
            root = Path(self.job["input_dir"])
            it = root.rglob("*") if self.extra.get("recursive") else root.glob("*")
            paths = sorted(str(p) for p in it if p.is_file() and p.suffix.lower() in IMG_EXT)
            if not paths:
                raise RuntimeError(f"No pictures found in {root}")
            return paths
        return list(self.job.get("inputs") or [])

    def read(self, src: str):
        """-> (rgb uint8 HxWx3, label). Videos: the frame at extra['time_s']."""
        if src.lower().endswith(VID_EXT):
            from ..processing.video import iter_frames, probe

            info = probe(src)
            fps = float(info.get("fps") or 25.0)
            idx = max(0, min(int(info.get("frames") or 1) - 1, round(float(self.extra.get("time_s") or 0) * fps)))
            fr = next(iter(iter_frames(src, start=idx, end=idx + 1)), None)
            if fr is None:
                raise RuntimeError(f"Could not read frame {idx} of {Path(src).name}")
            return np.ascontiguousarray(fr[1] if isinstance(fr, tuple) else fr), f"frame {idx}"
        with Image.open(src) as im:
            return np.asarray(im.convert("RGB")), ""

    # ---- hints
    def source_kind(self) -> str:
        k = self.s.corridorkey_hint
        return "chroma" if k == "auto" else k

    def hints_for(self, srcs: List[str], rgb_of) -> "HintStore":
        """Pass 1: every hint, before the keyer loads. rgb_of(i) -> rgb of input i."""
        kind = self.source_kind()
        store = HintStore(len(srcs) > 1)
        if kind in ("chroma", "file"):
            return store  # computed on the fly in pass 2 (no model)
        n = len(srcs)
        if kind == "subject":
            concepts = fx.parse_concepts(self.s.ck_subject_text) or ["person"]
            self.r.free_for_video({"sam3"}, self.s)
            sam = self.r.get_video_engine(self.jid, "sam3", self.s)
            for i in range(n):
                self.r.check_cancel()
                rgb = rgb_of(i)
                m = None
                for c in concepts:
                    for d in sam.segment_image(rgb, text=c, score_threshold=float(self.s.sam_score)):
                        m = d["mask"] if m is None else np.maximum(m, d["mask"])
                if m is None:
                    self.log(f'[Keyer] SAM 3.1 found no "{", ".join(concepts)}" in {Path(srcs[i]).name}; '
                             "using the colour key there")
                store.put(i, m)
                self.r.state(self.jid, "process", f"Hints {i + 1}/{n} (SAM 3.1)", (i + 1) / n / 2)
        elif kind == "ai":
            model = catalog.resolve(self.s.model)
            precision = self.r.resolve_precision(self.s, model)
            self.r.free_for_video(set(), self.s)
            self.r.ensure_files(self.jid, model.id, precision, self.r.te_precision(self.s), offline=self.s.offline_mode)
            eng, opts = self.r.get_engine(self.jid, self.s, model, precision)
            for i in range(n):
                self.r.check_cancel()
                m = self.r.predict(eng, opts, [Image.fromarray(rgb_of(i))])[0]
                store.put(i, np.asarray(m, np.float32))
                self.r.state(self.jid, "process", f"Hints {i + 1}/{n} ({model.label})", (i + 1) / n / 2)
        return store

    def hint_of(self, store: "HintStore", i: int, src: str, rgb: np.ndarray, screen: str) -> np.ndarray:
        """The shaped hint for input i (the colour key wherever the chosen source has none)."""
        kind = self.source_kind()
        h, w = rgb.shape[:2]
        if kind == "file":
            f = self.extra.get("hint_frame") or hint_file_for(self.s, src, i)
            if f and str(f).lower().endswith(VID_EXT):
                f = None  # a hint video only fits video jobs
            if f:
                return shape(self.s, read_matte(f, (h, w)), source="file")
            self.log(f"[Keyer] no hint picture for {Path(src).name}; using the colour key")
        got = store.get(i)
        if got is not None:
            if got.shape[:2] != (h, w):
                got = np.asarray(Image.fromarray((np.clip(got, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(
                    (w, h), Image.BILINEAR), np.float32) / 255.0
            return shape(self.s, got, source=kind)
        return shape(self.s, chroma(self.s, rgb, screen), source="chroma")

    # ---- keyer
    def screen_for(self, rgb: np.ndarray) -> str:
        scr = self.s.corridorkey_screen
        if scr in ("green", "blue"):
            return scr
        from ..engines.corridorkey.engine import CorridorKeyEngine

        found = CorridorKeyEngine.auto_screen(rgb)
        if found is None:
            self.log("[Keyer] no clear green or blue screen found; keying as a green screen. Pick the screen colour "
                     "in the Keyer tab if this is a blue screen.")
            return "green"
        return found

    def keyer(self, screen: str):
        key_name = f"corridorkey_{screen}"
        self.r.free_for_video({key_name}, self.s)
        return self.r.get_video_engine(self.jid, key_name, self.s)

    # ---- runs
    def run(self) -> dict:
        srcs = self.inputs()
        if not srcs:
            raise RuntimeError("Add a picture, a video or a folder first.")
        if self.kind == "ck_preview":
            return self.preview(srcs[0])
        return self.pictures(srcs)

    def preview(self, src: str) -> dict:
        t0 = time.time()
        rgb, where = self.read(src)
        screen = self.screen_for(rgb)
        store = self.hints_for([src], lambda i: rgb)
        hint = self.hint_of(store, 0, src, rgb, screen)
        eng = self.keyer(screen)
        self.r.state(self.jid, "process", "Keying the frame", 0.8)
        fg, alpha = key(eng, rgb, hint, self.s, cancel=self.r.cancel)
        from ..config import TEMP_DIR

        out = Path(TEMP_DIR) / "keyer_previews"
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"preview_{self.jid}.webp"
        src_label = {"chroma": "colour key", "subject": "SAM 3.1", "ai": "AI matte", "file": "your hint"}.get(
            self.source_kind(), "hint")
        preview_sheet(rgb, hint, fg, alpha, [f"Source {where}".strip(), f"Hint ({src_label})", "Alpha",
                                             f"Result ({screen} screen removed)"]).save(p, "WEBP", quality=92,
                                                                                       method=0)
        cov = float((alpha > 0.5).mean())
        self.r.emit({"t": "item", "job": self.jid, "index": 1, "total": 1, "input": src,
                     "outputs": {"preview": str(p)}, "model": "corridorkey", "screen": screen,
                     "coverage": round(cov, 4), "seconds": round(time.time() - t0, 2)})
        return {"preview": str(p), "screen": screen, "coverage": round(cov, 4)}

    def pictures(self, srcs: List[str]) -> dict:
        s = self.s
        root = self.job.get("input_dir")
        out_root = Path(self.job.get("output_dir") or s.output_dir) / "keyer"
        if root:
            out_root = out_root / Path(root).name
        n = len(srcs)
        cache: Dict[int, np.ndarray] = {}

        def rgb_of(i: int) -> np.ndarray:
            if i in cache:
                return cache[i]
            rgb, _ = self.read(srcs[i])
            if n == 1:
                cache[i] = rgb
            return rgb

        store = self.hints_for(srcs, rgb_of)
        started, done, failed = time.time(), 0, []
        eng, eng_screen = None, None
        try:
            for i, src in enumerate(srcs):
                self.r.check_cancel()
                try:
                    rgb = rgb_of(i)
                    screen = self.screen_for(rgb)
                    if eng is None or screen != eng_screen:
                        eng, eng_screen = self.keyer(screen), screen
                    hint = self.hint_of(store, i, src, rgb, screen)
                    fg, alpha = key(eng, rgb, hint, s, cancel=self.r.cancel)
                    rel = Path(src).parent.relative_to(root) if root and s.mirror_structure else Path(".")
                    outs = save_outputs(s, out_root / rel, Path(src).stem, rgb, fg, alpha, hint)
                    done += 1
                    self.r.emit({"t": "item", "job": self.jid, "index": i + 1, "total": n, "input": src,
                                 "outputs": outs, "model": "corridorkey", "screen": screen})
                except Exception as exc:
                    if type(exc).__name__ in ("JobCancelled", "Cancelled") or n == 1:
                        raise
                    failed.append(f"{Path(src).name}: {exc}")
                    self.log(f"[Keyer] {Path(src).name} failed: {exc}")
                el = time.time() - started
                self.r.state(self.jid, "process", f"Keyed {i + 1}/{n}", 0.5 + (i + 1) / n / 2,
                             eta=el / (i + 1) * (n - i - 1), total=n, done=i + 1)
        finally:
            store.close()
        return {"pictures": done, "failed": len(failed), "errors": failed[:20], "output_dir": str(out_root),
                "screen": eng_screen}


class HintStore:
    """Hints between pass 1 and pass 2: in memory for one picture, on disk for a folder (video_job.MaskSpool,
    long side <= 2048: the keyer works at <= 2048 px)."""

    def __init__(self, on_disk: bool):
        from .video_job import MaskSpool

        self.spool = MaskSpool(side=2048) if on_disk else None
        self.mem: Dict[int, np.ndarray] = {}

    def put(self, i: int, m: Optional[np.ndarray]):
        if m is None:
            return
        m = np.clip(np.asarray(m, np.float32), 0, 1)
        if self.spool is None:
            self.mem[i] = m
        else:
            self.spool.put(i, m)

    def get(self, i: int) -> Optional[np.ndarray]:
        return self.mem.get(i) if self.spool is None else self.spool.get(i)

    def close(self):
        self.mem.clear()
        if self.spool is not None:
            self.spool.close()
            self.spool = None
