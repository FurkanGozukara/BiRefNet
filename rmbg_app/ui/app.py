"""Gradio UI of SECourses Cutout Studio."""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import gradio as gr
import numpy as np
from PIL import Image

from .. import catalog, presets, vram
from ..config import OUTPUTS_DIR, TEMP_DIR
from ..settings import (AppSettings, BACKGROUNDS, OUTPUT_FORMATS, PRECISIONS, RESOLUTION_MODES,
                        RMBG3_RESIDENCY, VIDEO_ENGINES, VIDEO_OUTPUTS, VIDEO_SUBJECTS, VRAM_PRESETS,
                        video_outputs_problem)
from ..processing import encoding as enc
from . import live
from . import changelog, keyer, mocap, studio
from . import subject as subj
from .pickers import folder_field, frame_folders_note, job_folder, open_folder

PREVIEW_DIR = Path(os.environ.get("GRADIO_TEMP_DIR") or (Path(TEMP_DIR) / "gradio")) / "previews"  # no cache copy
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
QUICK_BG = ["Transparent", "White", "Black", "Green screen", "Custom colour", "Image", "Blur"]
VIEW_MODES = ["Cutout", "Mask", "Overlay", "Side by side"]
COMPARE_DEFAULT = ["rmbg_3_0", "birefnet_hr_matting", "rmbg_2_0", "birefnet_dynamic"]
MODEL_CHOICES = [(f"{m.label}", m.id) for m in catalog.all_models()]


def model_choices():
    """Built-in models plus the custom checkpoints in pretrained_models/custom (rescanned)."""
    return [(f"{m.label}", m.id) for m in catalog.all_models()]
PREC_CHOICES = list(PRECISIONS.items())
RES_CHOICES = list(RMBG3_RESIDENCY.items())
VID_CHOICES = list(VIDEO_OUTPUTS.items())
VID_ENGINE_CHOICES = list(VIDEO_ENGINES.items())
VID_SUBJECT_CHOICES = list(VIDEO_SUBJECTS.items())
CODEC_CHOICES = [(c.label, k) for k, c in enc.CODECS.items()]
VRMBG3_SIZES = [("768 (faster, nearly the same)", 768), ("1024 (trained size, recommended)", 1024),
                ("1280 (expert: may include background objects)", 1280),
                ("1536 (expert: may include background objects)", 1536)]
PRESET_CHOICES = [("ultrafast (biggest file)", "ultrafast"), ("superfast", "superfast"), ("veryfast", "veryfast"),
                  ("faster", "faster"), ("fast", "fast"), ("medium", "medium"), ("slow", "slow"),
                  ("slower", "slower"), ("veryslow (smallest file)", "veryslow")]
AUDIO_CHOICES = [(v, k) for k, v in enc.AUDIO_CHOICES.items()]
AUDIO_BITRATES = ["96k", "128k", "160k", "192k", "256k", "320k"]
WEBM_SPEED_CHOICES = [("Fast", "fast"), ("Balanced", "balanced"), ("Best (slow)", "best")]
PRORES_CHOICES = [("ProRes 4444", "4444"), ("ProRes 4444 XQ (highest)", "4444xq")]


def pix_choices(codec: str):
    return [(enc.PIXEL_FORMATS[p], p) for p in enc.CODECS[enc.codec_key(codec)].pix_formats]


def quality_info(codec: str) -> str:
    c = enc.CODECS[enc.codec_key(codec)]
    kind = "CQ" if codec in enc.NVENC_CPU_FALLBACK else "CRF"
    return f"{c.encoder} {kind} {c.q_range[0]}-{c.q_range[1]}, default {c.q_default} · lower = better, bigger file"


def codec_note_html(codec: str, pix: str = "yuv420p") -> str:
    key = enc.codec_key(codec)
    note = f"<b>{enc.CODECS[key].label}</b>: {enc.CODECS[key].note}"
    if key in enc.NVENC_CPU_FALLBACK:
        try:
            note += "<br>" + enc.nvenc_status(key, pix)
        except Exception as e:  # never break the page on a probe error
            note += f"<br>⚠ NVENC check failed: {e}"
    return f'<div class="rm-info">{note}</div>'
PREVIEW_SECONDS = 3.0


# ----------------------------------------------------------------------------- helpers
def step(n: str, title: str, hint: str = "") -> gr.HTML:
    return gr.HTML(f'<div class="rm-step"><b>{n}</b>{title}<span>{hint}</span></div>', padding=False,
                   apply_default_css=False)


def model_line(model_id: str) -> str:
    m = catalog.resolve(model_id)
    return (f'<div class="rm-result-meta"><span>Model: <b>{m.label}</b></span>'
            f'<span>change it on the 🖼 Pictures tab or with a preset</span></div>')


def quick_from_settings(s: AppSettings) -> str:
    if s.background == "transparent":
        return "Transparent"
    if s.background == "image":
        return "Image"
    if s.background == "blur":
        return "Blur"
    c = (s.bg_color or "").upper()
    return {"#FFFFFF": "White", "#000000": "Black", "#00B140": "Green screen"}.get(c, "Custom colour")


def background_from_quick(quick: str, color: str):
    return {"Transparent": ("transparent", color), "White": ("color", "#FFFFFF"), "Black": ("color", "#000000"),
            "Green screen": ("color", "#00B140"), "Custom colour": ("color", color or "#FFFFFF"),
            "Image": ("image", color), "Blur": ("blur", color)}.get(quick, ("transparent", color))


@lru_cache(maxsize=8)
def _load_rgb(path: str, mtime: float):
    from ..processing.postprocess import load_image

    rgb, src_alpha, _info = load_image(path)
    return rgb, src_alpha


@lru_cache(maxsize=8)
def _load_matte(path: str, mtime: float) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _fit(arr: np.ndarray, max_side: int):
    h, w = arr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return arr, 1.0
    img = Image.fromarray(arr if arr.dtype == np.uint8 else (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    out = np.asarray(img)
    return (out if arr.dtype == np.uint8 else out.astype(np.float32) / 255.0), s


@lru_cache(maxsize=4)
def _preview_arrays(src: str, src_mtime: float, matte: str, matte_mtime: float, max_side: int):
    """Source, source alpha and matte downscaled once per result for live previews."""
    rgb, src_alpha = _load_rgb(src, src_mtime)
    m = _load_matte(matte, matte_mtime)
    if m.shape != rgb.shape[:2]:
        m = np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((rgb.shape[1], rgb.shape[0]),
                                                                         Image.BILINEAR), dtype=np.float32) / 255.0
    rgb_s, scale = _fit(rgb, max_side)
    m_s, _ = _fit(m, max_side)
    a_s = _fit(src_alpha, max_side)[0] if src_alpha is not None else None
    return rgb_s, a_s, m_s, scale


def _preview_path(tag: str, ext: str = "webp") -> str:
    return str(PREVIEW_DIR / f"{tag}_{int(time.time() * 1000)}.{ext}")


def save_preview(img: Image.Image, tag: str, max_side: int = 1400) -> str:
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.BILINEAR)
    p = _preview_path(tag)
    img.save(p, "WEBP", quality=86, method=0)
    return p


def view_layers(view_mode: str, rgb: np.ndarray, alpha: np.ndarray, post: Any,
                before: Optional[str] = None) -> tuple:
    """(before, after) preview paths of the result slider for one view.

    The slider sizes its box from the before layer and draws the after layer over it. "Side by side" already
    shows the original next to the cutout and is about twice as wide, so with the original as the before layer
    the wide picture filled only the top band of the box and the original showed through below it. In that
    view both layers get the side-by-side picture, so the box shows it alone."""
    from ..processing.postprocess import compose, make_preview

    if view_mode == "Mask":
        out = make_preview(rgb, alpha, "mask")
    elif view_mode == "Overlay":
        out = make_preview(rgb, alpha, "overlay")
    elif view_mode == "Side by side":
        out = make_preview(rgb, alpha, "side_by_side", cutout=compose(rgb, alpha, post, device="cpu"))
    else:
        out = compose(rgb, alpha, post, device="cpu")
    after = save_preview(out if isinstance(out, Image.Image) else Image.fromarray(out), "after")
    if view_mode == "Side by side":
        return after, after
    return before or save_preview(Image.fromarray(rgb), "before"), after


def thumb_of(path: str, max_side: int = 512) -> str:
    key = hashlib.md5(f"{path}:{os.path.getmtime(path) if os.path.exists(path) else 0}".encode()).hexdigest()[:16]
    p = PREVIEW_DIR / f"t_{key}.webp"
    if not p.exists():
        with Image.open(path) as im:
            im = im.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(p, "WEBP", quality=85, method=2)
    return str(p)


# ----------------------------------------------------------------------------- UI
def build_ui(qm) -> gr.Blocks:
    s0 = presets.initial_settings()
    S: Dict[str, Any] = {}  # settings field -> component

    # ---------------------------------------------------------------- server functions (direct POSTs)
    def rm_snapshot(_arg):
        snap = qm.snapshot()
        info = vram.gpu_info(max_age=2.0)
        g = qm.gpu or {}
        if info:
            used = info["used_gb"]
            snap["gpu_line"] = f"GPU {used:.1f}/{info['total_gb']:.0f} GB · {info['util']}%"
            snap["gpu_chip"] = f"{info['name']} · {info['total_gb']:.0f} GB · {used:.1f} GB used"
        elif g:
            snap["gpu_line"] = f"GPU {g.get('used_gb', 0):.1f}/{g.get('total_gb', 0):.0f} GB"
        snap["items_version"] = sum(len(j.get("items", [])) for j in qm.jobs.values()) * 7 + sum(
            1 for j in qm.jobs.values() if j["status"] in ("done", "error", "cancelled"))
        return snap

    def rm_control(arg):
        act = (arg or {}).get("action")
        if act == "cancel":
            qm.cancel_running()
        elif act == "force":
            qm.force_stop()
        elif act == "pause":
            qm.set_paused(True)
        elif act == "resume":
            qm.set_paused(False)
        elif act == "clear":
            qm.clear_finished()
        return {"ok": True}

    def rm_queue_action(arg):
        a, jid = (arg or {}).get("action"), (arg or {}).get("id")
        if a == "cancel":
            qm.cancel(jid)
        elif a == "remove":
            qm.remove(jid)
        elif a == "up":
            qm.move(jid, -1)
        elif a == "down":
            qm.move(jid, 1)
        elif a == "retry":
            qm.retry(jid)
        return {"ok": True}

    def rm_models(_arg):
        from ..downloader import is_file_ready

        rows = []
        last = presets.load_last_used()
        te_auto = vram.rmbg3_text_encoder(last.rmbg3_te_precision, last.vram_preset)
        for m in catalog.ALL_MODELS:
            def stat(prec, te=te_auto):
                fs = catalog.files_for(m.id, prec, te)
                return {"ready": all(is_file_ready(f) for f in fs), "size": sum(f.size for f in fs)}

            full_key = "bf16" if m.family == "rmbg3" else ("fp16" if "fp16" in m.precisions else m.default_precision)
            rows.append({"id": m.id, "label": m.label, "group": m.group, "best_for": m.best_for,
                         "int8": stat("int8") if "int8" in m.precisions else None,  # BEN3 / V2: one half-precision file
                         "full": stat(full_key, "bf16" if m.family == "rmbg3" else "int8"), "full_key": full_key})
        for key, label, best in catalog.VIDEO_MODEL_ROWS:
            def vstat(prec, key=key):
                fs = catalog.video_model_files(key, prec)
                return {"ready": bool(fs) and all(is_file_ready(f) for f in fs), "size": sum(f.size for f in fs)}

            if not catalog.video_model_files(key, "fp16"):
                continue  # not hosted yet
            has_int8 = bool(catalog.VIDEO_FILES.get(key, {}).get("int8"))
            rows.append({"id": key, "label": label, "group": "Video", "best_for": best,
                         "int8": vstat("int8") if has_int8 else vstat("fp16"), "full": vstat("fp16"),
                         "full_key": "fp16"})
        for m in catalog.custom_models():
            p = catalog.custom_path(m.id)
            rows.append({"id": m.id, "label": m.label, "group": m.group, "custom": True, "path": p,
                         "size": os.path.getsize(p) if os.path.isfile(p) else 0})
        rows.append({"custom_dir": catalog.custom_dir()})
        return rows

    def rm_model_download(arg):
        mid, prec = (arg or {}).get("id"), (arg or {}).get("precision", "int8")
        st = presets.load_last_used().to_dict()
        if mid in catalog.VIDEO_FILES:
            label = next((r[1] for r in catalog.VIDEO_MODEL_ROWS if r[0] == mid), mid)
            qm.add("download", st, title=f"Download {label} ({prec.upper()})", models=[mid], precisions=[prec],
                   model=mid)
            return {"ok": True}
        m = catalog.resolve(mid)
        if m.family == "rmbg3":  # the files the app will use with the current VRAM preset (BF16 = max precision)
            st["rmbg3_te_precision"] = "bf16" if prec == "bf16" else vram.rmbg3_text_encoder(
                st.get("rmbg3_te_precision", "auto"), st.get("vram_preset", "Auto"))
        qm.add("download", st, title=f"Download {m.label} ({prec.upper()})", models=[m.id], precisions=[prec], model=m.id)
        return {"ok": True}

    with gr.Blocks(title="SECourses Cutout Studio: AI Background Remover for Pictures & Video", fill_width=True) as demo:
        st_single_job = gr.State("")
        st_single = gr.State(None)
        st_batch_job = gr.State("")
        st_video_job = gr.State("")
        st_compare_job = gr.State("")
        st_subject_job = gr.State("")
        st_sam_find_job = gr.State("")
        st_sam_job = gr.State("")
        st_ck_prev_job = gr.State("")
        st_ck_job = gr.State("")
        st_mc_job = gr.State("")
        st_pick = gr.State({"frame": 0, "points": [], "labels": [], "scale": 1.0, "keep": None})
        st_seen = gr.State({})

        live.hero()
        live_html = live.live_strip(rm_snapshot, rm_control)

        with gr.Tabs(elem_classes="rm-tabs", elem_id="rm-tabs", overflow_behavior="wrap") as tabs:
            # ======================================================== single image
            with gr.Tab("🖼 Pictures", id="single"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Image", "drop, paste (Ctrl+V), webcam or URL")
                            inp = gr.Image(type="filepath", sources=["upload", "clipboard", "webcam"], height=400,
                                           label="Input image", show_label=False, elem_classes="rm-checker",
                                           placeholder="Drop a picture here\nor click to browse · paste with Ctrl+V · webcam · URL below")
                            with gr.Row():
                                url = gr.Textbox(label="Image URL", placeholder="…or paste an image URL (https://…)", show_label=False,
                                                 scale=5, container=False)
                                url_btn = gr.Button("Load URL", scale=1, elem_classes="rm-small", min_width=90)
                        with gr.Group(elem_classes="rm-card"):
                            step("2", "Model", "RMBG-3.0 gives the best mattes; BiRefNet models are fastest")
                            S["model"] = gr.Dropdown(MODEL_CHOICES, value=catalog.resolve(s0.model).id, label="Model",
                                                     show_label=False, container=False)
                            model_card = gr.HTML(live.model_card_html(s0.model), padding=False)
                            with gr.Row():
                                S["precision"] = gr.Dropdown(PREC_CHOICES, value=s0.precision, label="Precision",
                                                             info="Auto: INT8 ConvRot where the model has it, else half precision")
                                S["resolution_mode"] = gr.Radio(RESOLUTION_MODES, value=s0.resolution_mode,
                                                                label="Working size",
                                                                info="Model default = the size it was trained at (RMBG-3.0 picks its own)")
                            with gr.Row(visible=s0.resolution_mode == "Custom") as custom_row:
                                S["custom_width"] = gr.Number(value=s0.custom_width, label="Width", precision=0, step=32)
                                S["custom_height"] = gr.Number(value=s0.custom_height, label="Height", precision=0, step=32)
                            S["image_subject_text"] = gr.Textbox(value=s0.image_subject_text,
                                                                 label="Keep only (optional, SAM 3.1)",
                                                                 placeholder="e.g. the dog · the man on the left · "
                                                                             "person, guitar — empty keeps everything",
                                                                 info="Removes everything else, even other subjects")
                        with gr.Row():
                            run_btn = gr.Button("✂ Remove Background", variant="primary", elem_classes="rm-go", scale=3)
                            add_btn = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
                    with gr.Column(scale=6, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("3", "Result", "drag the slider · switch views and backgrounds instantly")
                            slider = gr.ImageSlider(label="Before / after", show_label=False, height=560, max_height=560,
                                                    elem_classes="rm-checker", type="filepath", interactive=False)
                            meta = gr.HTML('<div class="rm-result-meta">Run a model to see the cutout here.</div>',
                                           padding=False)
                            view = gr.Radio(VIEW_MODES, value="Cutout", label="Result view", show_label=False, elem_classes="rm-seg")
                            bg_quick = gr.Radio(QUICK_BG, value=quick_from_settings(s0), label="Background",
                                                elem_classes="rm-swatches")
                            with gr.Row():
                                q0 = quick_from_settings(s0)
                                S["bg_color"] = gr.ColorPicker(value=s0.bg_color, label="Custom colour", scale=1,
                                                               visible=q0 == "Custom colour")
                                S["bg_image"] = gr.Image(value=s0.bg_image or None, type="filepath", height=110,
                                                         label="Background image", sources=["upload", "clipboard"], scale=2,
                                                         visible=q0 == "Image")
                                S["bg_blur"] = gr.Slider(4, 120, value=s0.bg_blur, step=1, label="Blur strength", scale=2,
                                                         visible=q0 == "Blur")
                            with gr.Row():
                                save_btn = gr.Button("💾 Save this version", elem_classes="rm-small")
                                open_btn = gr.Button("📂 Open output folder", elem_classes="rm-small")
                            files_out = gr.File(label="Saved files", file_count="multiple", interactive=False,
                                                visible=False)
                        with gr.Accordion("🪄 Refine edges and matte (live preview, also used for new runs)", open=False):
                            with gr.Row():
                                S["sensitivity"] = gr.Slider(0, 1, value=s0.sensitivity, step=0.01, label="Sensitivity",
                                                             info=">0.5 keeps more of uncertain areas")
                                S["threshold"] = gr.Slider(0, 0.95, value=s0.threshold, step=0.01, label="Hard threshold",
                                                           info="0 keeps the soft alpha matte")
                            with gr.Row():
                                S["offset_px"] = gr.Slider(-40, 40, value=s0.offset_px, step=1, label="Expand / shrink (px)")
                                S["feather_px"] = gr.Slider(0, 30, value=s0.feather_px, step=0.5, label="Feather edges (px)")
                            with gr.Row():
                                S["remove_specks"] = gr.Slider(0, 20, value=s0.remove_specks, step=1,
                                                               label="Remove small islands (%)")
                                S["refine_radius"] = gr.Slider(10, 200, value=s0.refine_radius, step=5,
                                                               label="Colour cleanup radius")
                            with gr.Row():
                                S["refine_foreground"] = gr.Checkbox(value=s0.refine_foreground,
                                                                     label="Clean edge colours (remove background colour spill)")
                                S["fill_holes"] = gr.Checkbox(value=s0.fill_holes, label="Fill holes inside the subject")
                                S["invert"] = gr.Checkbox(value=s0.invert, label="Invert (keep the background)")
                                S["keep_source_alpha"] = gr.Checkbox(value=s0.keep_source_alpha,
                                                                     label="Respect existing transparency")
                        with gr.Accordion("📦 Output options", open=False):
                            with gr.Row():
                                S["output_format"] = gr.Dropdown(OUTPUT_FORMATS, value=s0.output_format, label="Format",
                                                                 info="PNG/WebP/TIFF keep transparency")
                                S["jpg_quality"] = gr.Slider(60, 100, value=s0.jpg_quality, step=1, label="JPG quality")
                            with gr.Row():
                                S["save_cutout"] = gr.Checkbox(value=s0.save_cutout, label="Save cutout")
                                S["save_mask"] = gr.Checkbox(value=s0.save_mask, label="Save mask (black & white)")
                                S["save_overlay"] = gr.Checkbox(value=s0.save_overlay, label="Save overlay preview")
                            with gr.Row():
                                S["crop_to_subject"] = gr.Checkbox(value=s0.crop_to_subject, label="Crop to subject")
                                S["crop_padding_pct"] = gr.Slider(0, 40, value=s0.crop_padding_pct, step=1,
                                                                  label="Crop padding (%)")
                                S["square_canvas"] = gr.Checkbox(value=s0.square_canvas, label="Square canvas (marketplaces)")
                            with gr.Row():
                                S["shadow"] = gr.Checkbox(value=s0.shadow, label="Soft drop shadow")
                                S["shadow_opacity"] = gr.Slider(0.05, 0.9, value=s0.shadow_opacity, step=0.05,
                                                                label="Shadow opacity")
                            with gr.Row():
                                S["output_dir"] = folder_field("Output folder", s0.output_dir, scale=3)
                                S["naming"] = gr.Textbox(value=s0.naming, label="File name", scale=1,
                                                         info="{name} = input name; e.g. {name}_cutout")
                            with gr.Row():
                                S["organize_by_model"] = gr.Checkbox(value=s0.organize_by_model,
                                                                     label="Organize in model/resolution subfolders")
                                S["overwrite"] = gr.Checkbox(value=s0.overwrite, label="Overwrite (else name_0001…)")

            # ======================================================== batch
            with gr.Tab("🗂 Batch", id="batch"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Images", "upload many files, or point at a folder")
                            batch_files = gr.File(file_count="multiple", file_types=["image"], label="Upload images",
                                                  height=150)
                            batch_count = gr.HTML('<div class="rm-info">Drop images here: each upload adds to the list; '
                                                  '✕ clears it.</div>', padding=False)
                            S["batch_input"] = folder_field("…or input folder", s0.batch_input,
                                                            placeholder=r"D:\photos\products")
                            with gr.Row():
                                S["recursive"] = gr.Checkbox(value=s0.recursive, label="Include subfolders")
                                S["mirror_structure"] = gr.Checkbox(value=s0.mirror_structure, label="Mirror folder tree")
                                S["skip_existing"] = gr.Checkbox(value=s0.skip_existing, label="Skip already processed")
                            S["batch_output"] = folder_field("Output folder", s0.batch_output,
                                                             placeholder="empty = <input folder>_rmbg (folders) or the default outputs folder")
                            S["display_images"] = gr.Checkbox(value=s0.display_images, label="Show results while processing")
                        batch_model = gr.HTML(model_line(s0.model), padding=False)
                        gr.HTML('<div class="rm-info">The model, precision, background, matte and output options are '
                                'shared with the first tab and the presets.</div>', padding=False)
                        with gr.Row():
                            batch_run = gr.Button("🚀 Start Batch", variant="primary", elem_classes="rm-go", scale=3)
                            batch_add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
                    with gr.Column(scale=6, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("2", "Results", "newest first")
                            batch_info = gr.HTML('<div class="rm-result-meta">No batch run yet.</div>', padding=False)
                            batch_gallery = gr.Gallery(label="Batch results", columns=4, height=560, show_label=False, object_fit="contain",
                                                       elem_classes="rm-gallery-checker", preview=False, buttons=["fullscreen"])
                            batch_open = gr.Button("📂 Open batch output folder", elem_classes="rm-small")

            # ======================================================== video
            with gr.Tab("🎬 Video", id="video"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Video", "MP4, MOV, MKV, WebM…")
                            video_in = gr.Video(sources=["upload"], label="Input video", height=300)
                            video_meta = gr.HTML('<div class="rm-info">Upload a clip: its length, size and frame rate '
                                                 'show here.</div>', padding=False)
                            with gr.Row():
                                video_start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0, step=0.5)
                                video_end = gr.Number(value=0, label="End (s, 0 = to the end)", precision=2, minimum=0,
                                                      step=0.5)
                        with gr.Group(elem_classes="rm-card"):
                            step("2", "Engine", "how the background is removed")
                            S["video_engine"] = gr.Radio(VID_ENGINE_CHOICES, value=s0.video_engine, label="Video engine",
                                                         show_label=False, elem_classes="rm-stack")
                            engine_card = gr.HTML(live.video_engine_card_html(s0.video_engine, s0.model), padding=False)
                            with gr.Row(visible=s0.video_engine == "vrmbg3") as row_vrmbg3:
                                S["vrmbg3_size"] = gr.Dropdown(VRMBG3_SIZES, value=s0.vrmbg3_size if s0.vrmbg3_size in
                                                               [v for _l, v in VRMBG3_SIZES] else 1024,
                                                               label="VRMBG-3.0 working size",
                                                               info="1024 = trained size, best edges and stability")
                            with gr.Row(visible=s0.video_engine == "frame") as row_frame:
                                S["temporal_smoothing"] = gr.Slider(0, 0.9, value=s0.temporal_smoothing, step=0.05,
                                                                    label="Flicker reduction",
                                                                    info="Smooths the matte between frames, never on motion")
                            with gr.Row(visible=s0.video_engine == "mam2") as row_mam2:
                                S["mam2_max_size"] = gr.Slider(0, 3840, value=s0.mam2_max_size, step=64,
                                                               label="Edge detail size (long side)",
                                                               info="0 = from the VRAM preset; larger = finer hair, more VRAM")
                            with gr.Row(visible=s0.video_engine == "corridorkey") as row_ck:
                                gr.HTML('<div class="rm-info">CorridorKey uses the screen colour, hint and keyer '
                                        'settings of the <b>🟩 Green Screen Keyer</b> tab (preview a frame there). '
                                        'A Subject set below is the hint in Automatic mode, or keeps only that '
                                        'subject with the other hints.</div>', padding=False)
                        with gr.Group(elem_classes="rm-card"):
                            step("3", "Subject", "SAM 3.1 picks and follows what you want to keep")
                            S["video_subject"] = gr.Radio(VID_SUBJECT_CHOICES, value=s0.video_subject, label="Keep",
                                                          show_label=False, elem_classes="rm-seg")
                            S["video_subject_text"] = gr.Textbox(value=s0.video_subject_text, label="What to keep",
                                                                 placeholder="person · the dog · several: person, cup, milk jug",
                                                                 visible=s0.video_subject == "text")
                            with gr.Group(visible=s0.video_subject != "all") as subject_box:
                                pick_time = gr.Slider(0, 1, value=0, step=0.04, label="Frame to pick on (s)")
                                pick_img = gr.Image(label="Click the subject (green) · switch to Background to "
                                                    "remove a part (red)", type="filepath", interactive=False,
                                                    height=330, elem_classes="rm-pick")
                                with gr.Row():
                                    pick_label = gr.Radio(["✚ Subject", "✖ Background"], value="✚ Subject",
                                                          show_label=False, elem_classes="rm-seg", scale=2)
                                    pick_find = gr.Button("🔍 Find subject", elem_classes="rm-small", scale=1, min_width=120)
                                    pick_clear = gr.Button("✕ Clear clicks", elem_classes="rm-small", scale=1, min_width=110)
                                pick_keep = gr.CheckboxGroup([], value=[], label="Keep these (numbers on the picture)",
                                                             visible=False)
                                pick_info = gr.HTML(padding=False)
                            S["subject_expand_px"] = gr.Slider(0, 96, value=s0.subject_expand_px, step=2,
                                                               label="Edge room around the subject (px)",
                                                               visible=s0.video_subject != "all",
                                                               info="Lets hair and soft edges reach a little past the "
                                                                    "tracked shape")
                        with gr.Group(elem_classes="rm-card"):
                            step("4", "Output")
                            S["video_outputs"] = gr.CheckboxGroup(VID_CHOICES, value=s0.video_outputs,
                                                                  label="Outputs")
                            with gr.Row():
                                S["video_bg_color"] = gr.ColorPicker(value=s0.video_bg_color, label="Screen colour")
                                S["video_frame_step"] = gr.Slider(1, 10, value=s0.video_frame_step, step=1,
                                                                  label="Every Nth frame")
                                S["video_scene_reset"] = gr.Checkbox(value=s0.video_scene_reset,
                                                                     label="Restart at scene cuts")
                            with gr.Accordion("🎞 Encoding (codec, quality, audio)", open=False):
                                gr.HTML('<div class="rm-info">The codec settings apply to the colour MP4 outputs (green '
                                        'screen, on background image, mask). Transparent WebM and ProRes keep their '
                                        'own options below.</div>', padding=False)
                                with gr.Row():
                                    S["video_codec"] = gr.Dropdown(CODEC_CHOICES, value=enc.codec_key(s0.video_codec),
                                                                   label="Video codec")
                                    S["video_preset"] = gr.Dropdown(PRESET_CHOICES, value=s0.video_preset,
                                                                    label="Encoding preset",
                                                                    info="Slower = smaller file at the same quality")
                                S["video_quality"] = gr.Slider(0, 63, value=s0.video_quality, step=1,
                                                               label="Video quality (CRF / NVENC CQ)",
                                                               info=quality_info(s0.video_codec))
                                with gr.Row():
                                    S["video_pix_fmt"] = gr.Dropdown(
                                        pix_choices(s0.video_codec),
                                        value=enc.pixel_format_for(s0.video_codec, s0.video_pix_fmt),
                                        label="Pixel format")
                                    S["h265_tune"] = gr.Dropdown(enc.H265_TUNES, value=s0.h265_tune, label="H.265 tune",
                                                                 visible=enc.codec_key(s0.video_codec) == "h265")
                                    S["av1_film_grain"] = gr.Slider(0, 50, value=s0.av1_film_grain, step=1,
                                                                    label="AV1 film grain",
                                                                    info="0 = off; 4-12 keeps a filmic texture",
                                                                    visible=enc.codec_key(s0.video_codec) == "av1")
                                codec_note = gr.HTML(f'<div class="rm-info"><b>{enc.CODECS[enc.codec_key(s0.video_codec)].label}'
                                                     f'</b>: {enc.CODECS[enc.codec_key(s0.video_codec)].note}</div>',
                                                     padding=False)
                                with gr.Row():
                                    S["webm_quality"] = gr.Slider(0, 63, value=s0.webm_quality, step=1,
                                                                  label="Transparent WebM quality (CRF)",
                                                                  info="Lower = better; 28 default")
                                    S["webm_speed"] = gr.Radio(WEBM_SPEED_CHOICES, value=s0.webm_speed,
                                                               label="WebM encoding speed")
                                S["prores_profile"] = gr.Radio(PRORES_CHOICES, value=s0.prores_profile,
                                                               label="ProRes profile")
                                with gr.Row():
                                    S["audio_codec"] = gr.Dropdown(AUDIO_CHOICES, value=s0.audio_codec, label="Audio")
                                    S["audio_bitrate"] = gr.Dropdown(AUDIO_BITRATES, value=s0.audio_bitrate,
                                                                     label="Audio bitrate (AAC / Opus)",
                                                                     allow_custom_value=True)
                                S["video_custom_args"] = gr.Textbox(
                                    value=s0.video_custom_args, label="Custom FFmpeg video arguments (advanced)",
                                    placeholder="-c:v libx265 -crf 14 -preset slow -pix_fmt yuv444p10le",
                                    info="Replaces the codec settings for the green-screen and on-background videos. "
                                         "Video options only: no file names, -i, -map, -ss, -t or audio options. "
                                         "ProRes / DNxHD write .mov, FFV1 writes .mkv.")
                                with gr.Row():
                                    custom_check = gr.Button("✔ Check arguments", elem_classes="rm-small", scale=1,
                                                             min_width=140)
                                    custom_status = gr.HTML(padding=False)
                        with gr.Row():
                            video_run = gr.Button("🎬 Process Video", variant="primary", elem_classes="rm-go", scale=3)
                            video_preview = gr.Button("⏱ Try 3 s", elem_classes="rm-sec", scale=1, min_width=110)
                            video_add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
                    with gr.Column(scale=6, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("5", "Result")
                            video_out = gr.Video(label="Preview", height=420, interactive=False, autoplay=True, loop=True)
                            video_files = gr.File(label="All outputs", file_count="multiple", interactive=False)
                            video_info = gr.HTML(padding=False)
                            video_open = gr.Button("📂 Open output folder", elem_classes="rm-small",
                                                   elem_id="rm-video-open")

            # ======================================================== SAM 3.1 studio
            with gr.Tab("🎯 Object Studio", id="studio"):
                sc = studio.build(S, s0, step)

            # ======================================================== green screen keyer
            with gr.Tab("🟩 Green Screen Keyer", id="keyer"):
                kc = keyer.build(S, s0, step)

            # ======================================================== motion capture
            with gr.Tab("🕺 Motion Capture", id="mocap"):
                mc = mocap.build(S, s0, step)

            # ======================================================== compare
            with gr.Tab("⚖ Compare", id="compare"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=360):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Image")
                            cmp_in = gr.Image(type="filepath", sources=["upload", "clipboard"], height=330,
                                              show_label=False, placeholder="Drop a picture here\nor click to browse · paste with Ctrl+V")
                            step("2", "Models", "each runs on the same image")
                            cmp_models = gr.CheckboxGroup(MODEL_CHOICES, value=COMPARE_DEFAULT, label="Models to compare", show_label=False)
                        cmp_run = gr.Button("⚖ Compare", variant="primary", elem_classes="rm-go")
                    with gr.Column(scale=7, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("3", "Side by side", "click a result to enlarge")
                            cmp_gallery = gr.Gallery(label="Comparison", columns=2, height="auto", show_label=False,
                                                     object_fit="contain", elem_classes="rm-gallery-checker", buttons=["fullscreen"])
                            cmp_info = gr.HTML(padding=False)

            # ======================================================== queue
            with gr.Tab("📋 Queue", id="queue"):
                with gr.Group(elem_classes="rm-card"):
                    step("", "Jobs", "run one after another · survive restarts")
                    live.queue_table(rm_queue_action)
                    with gr.Row():
                        clear_btn = gr.Button("🧹 Clear finished", elem_classes="rm-small")
                        unload_btn = gr.Button("♻ Unload models from GPU", elem_classes="rm-small")
                with gr.Accordion("📜 Worker log", open=False):
                    log_box = gr.Textbox(label="Job log", lines=14, max_lines=30, show_label=False, autoscroll=True)
                    log_btn = gr.Button("Refresh log", elem_classes="rm-small")

            # ======================================================== models
            with gr.Tab("📦 Models", id="models"):
                with gr.Group(elem_classes="rm-card"):
                    step("", "Models", "downloaded automatically on first use · SHA-256 verified · resumable")
                    with gr.Row():
                        dl_rmbg3 = gr.Button("⬇ RMBG-3.0 INT8 (recommended)", variant="primary", elem_classes="rm-small")
                        dl_birefnet = gr.Button("⬇ All BiRefNet-family models (INT8)", elem_classes="rm-small")
                        rescan_custom = gr.Button("🧩 Rescan custom models", elem_classes="rm-small")
                    live.models_table(rm_models, rm_model_download)

            # ======================================================== settings
            with gr.Tab("⚙ Settings & Presets", id="settings"):
                with gr.Row(equal_height=False):
                    with gr.Column():
                        with gr.Group(elem_classes="rm-card"):
                            step("", "Presets", "every setting of every tab")
                            with gr.Row():
                                preset_dd = gr.Dropdown(presets.list_presets(), value=presets.load_last_selected() or None,
                                                        label="Preset", scale=3, allow_custom_value=False)
                                preset_load = gr.Button("📥 Load", elem_classes="rm-small", scale=1, min_width=80)
                            with gr.Row():
                                preset_name = gr.Textbox(label="Save as", placeholder="My product photos", scale=3)
                                preset_save = gr.Button("💾 Save", variant="primary", elem_classes="rm-small", scale=1,
                                                        min_width=80)
                            with gr.Row():
                                preset_del = gr.Button("🗑 Delete selected", elem_classes="rm-small")
                                preset_refresh = gr.Button("🔄 Refresh list", elem_classes="rm-small")
                            preset_status = gr.HTML(padding=False)
                        with gr.Group(elem_classes="rm-card"):
                            step("", "GPU memory", "presets for 8 to 32 GB cards")
                            S["vram_preset"] = gr.Radio(VRAM_PRESETS, value=s0.vram_preset, label="VRAM preset", show_label=False,
                                                        elem_classes="rm-seg")
                            vram_desc = gr.HTML(f'<div class="rm-info">{vram.describe(s0.vram_preset)}</div>', padding=False)
                    with gr.Column():
                        with gr.Group(elem_classes="rm-card"):
                            step("", "RMBG-3.0")
                            with gr.Row():
                                S["rmbg3_megapixels"] = gr.Slider(0.5, 2.0, value=s0.rmbg3_megapixels, step=0.05,
                                                                  label="Working size (megapixels)",
                                                                  info="Trained around 1.0 MP; more is slower")
                                S["rmbg3_steps"] = gr.Slider(2, 8, value=s0.rmbg3_steps, step=1, label="Steps",
                                                             info="Distilled for 4")
                            with gr.Row():
                                S["rmbg3_seed"] = gr.Number(value=s0.rmbg3_seed, precision=0, label="Seed")
                                S["rmbg3_te_precision"] = gr.Dropdown([("Auto (BF16 on 24 GB+, else INT8)", "auto"),
                                                                       ("INT8 ConvRot", "int8"), ("BF16", "bf16")],
                                                                      value=s0.rmbg3_te_precision, label="Text encoder")
                            with gr.Row():
                                S["rmbg3_residency"] = gr.Dropdown(RES_CHOICES, value=s0.rmbg3_residency,
                                                                   label="Memory strategy")
                                S["rmbg3_blocks_on_gpu"] = gr.Slider(-1, 44, value=s0.rmbg3_blocks_on_gpu, step=1,
                                                                     label="DiT blocks on GPU (-1 = auto)")
                        with gr.Group(elem_classes="rm-card"):
                            step("", "BiRefNet family")
                            with gr.Row():
                                S["batch_size"] = gr.Slider(0, 16, value=s0.batch_size, step=1, label="Batch size",
                                                            info="0 = automatic from the VRAM preset")
                                S["max_side"] = gr.Slider(512, 6144, value=s0.max_side, step=32,
                                                          label="Max side for 'Original size'")
                            with gr.Row():
                                S["cuda_graphs"] = gr.Checkbox(value=s0.cuda_graphs, label="CUDA graphs (faster fixed sizes)")
                                S["torch_compile"] = gr.Checkbox(value=s0.torch_compile,
                                                                 label="torch.compile (fastest, first run ~2 min)")
                        with gr.Group(elem_classes="rm-card"):
                            step("", "App")
                            with gr.Row():
                                S["attention"] = gr.Dropdown([("Auto (Sage when available)", "auto"), ("Sage", "sage"),
                                                              ("PyTorch cuDNN", "cudnn"), ("PyTorch SDPA", "native")],
                                                             value=s0.attention, label="Attention backend")
                                S["offline_mode"] = gr.Checkbox(value=s0.offline_mode, label="Offline mode (never download)")
                            restart_btn = gr.Button("⏹ Restart GPU worker (frees VRAM)", variant="stop",
                                                    elem_classes="rm-small")

            # ======================================================== guide
            with gr.Tab("❓ Guide", id="guide"):
                gr.Markdown(GUIDE_MD, elem_classes="rm-card")

            # ======================================================== version history
            with gr.Tab("📜 Version History", id="history"):
                changelog.version_history_tab()

        # ---------------------------------------------------------------- settings plumbing
        FIELDS = list(S.keys())
        # picture-path settings: an empty path must reach Gradio as None (else it opens the app folder: Errno 13)
        IMAGE_FIELDS = {"bg_image", "ck_bg_image", "sam_bg_image"}
        COMP = [S[f] for f in FIELDS]

        def collect(vals, quick: Optional[str] = None) -> AppSettings:
            d = dict(zip(FIELDS, vals))
            if d.get("custom_width") in (None, ""):
                d["custom_width"] = 2048
            if d.get("custom_height") in (None, ""):
                d["custom_height"] = 2048
            if quick is not None:
                d["background"], d["bg_color"] = background_from_quick(quick, d.get("bg_color") or "#FFFFFF")
                if quick == "Custom colour":
                    d["bg_color"] = dict(zip(FIELDS, vals)).get("bg_color") or "#FFFFFF"
            for f in IMAGE_FIELDS:
                if f in d:
                    d[f] = d.get(f) or ""
            return AppSettings.from_dict(d)

        def settings_updates(s: AppSettings):
            out = []
            for f in FIELDS:
                v = getattr(s, f)
                if f == "model":
                    m = catalog.resolve(v)
                    if catalog.is_custom(m.id) and not os.path.isfile(catalog.custom_path(m.id)):
                        gr.Warning(f"{m.label} is no longer in {catalog.custom_dir()}; using RMBG-3.0")
                        m = catalog.RMBG3
                    out.append(gr.update(value=m.id, choices=model_choices()))
                    continue
                elif f in IMAGE_FIELDS and (not v or not os.path.isfile(str(v))):
                    v = None  # an empty path would make Gradio open the app folder as an image
                out.append(gr.update(value=v))
            return out

        # ---------------------------------------------------------------- single image
        def submit_single(front: bool, img, quick, *vals):
            if not img:
                raise gr.Error("Add an image first: drop a file, paste with Ctrl+V or load a URL.")
            s = collect(vals, quick)
            if s.background == "image" and not s.bg_image:
                raise gr.Error("Pick a background image below first, or choose another background.")
            presets.save_last_used(s)
            m = catalog.resolve(s.model)
            starts_now = front and not qm.running_id  # read before add(): add() may start the job at once
            jid = qm.add("images", s.to_dict(), title=f"{m.label}: {Path(img).name}", inputs=[img], front=front,
                         model=m.id)
            msg = ("Started" if starts_now else "Queued") + f" · {m.label}"
            return jid, f'<div class="rm-result-meta"><b>⏳ {msg}</b> — the result appears here when it is ready.</div>'

        run_btn.click(lambda *a: submit_single(True, *a), inputs=[inp, bg_quick, *COMP],
                      outputs=[st_single_job, meta], show_progress="hidden", concurrency_limit=None)

        def submit_single_queue(img, quick, *vals):
            jid, _m = submit_single(False, img, quick, *vals)
            gr.Info("Added to the queue")
            return gr.skip()

        add_btn.click(submit_single_queue, inputs=[inp, bg_quick, *COMP], outputs=[meta], show_progress="hidden")

        def load_url(u):
            from ..processing.postprocess import load_image

            u = (u or "").strip()
            if not u.lower().startswith(("http://", "https://")):
                raise gr.Error("Paste a full image address starting with http:// or https://")
            rgb, alpha, info = load_image(u)
            p = Path(TEMP_DIR) / "uploads"
            p.mkdir(parents=True, exist_ok=True)
            name = (Path(u.split("?")[0]).stem or "url_image")[:60]
            out = p / f"{name}_{int(time.time())}.png"
            img = Image.fromarray(rgb)
            if alpha is not None:
                img = img.convert("RGBA")
                img.putalpha(Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)))
            img.save(out)
            return str(out)

        url_btn.click(load_url, inputs=[url], outputs=[inp])
        url.submit(load_url, inputs=[url], outputs=[inp])

        S["model"].change(lambda m, e, sj: (live.model_card_html(m), model_line(m), live.video_engine_card_html(e, m, sj)),
                          inputs=[S["model"], S["video_engine"], S["video_subject"]],
                          outputs=[model_card, batch_model, engine_card], show_progress="hidden", queue=False)
        S["resolution_mode"].change(lambda r: gr.update(visible=r == "Custom"), inputs=[S["resolution_mode"]],
                                    outputs=[custom_row], show_progress="hidden", queue=False)

        PREVIEW_FIELDS = ["sensitivity", "threshold", "offset_px", "feather_px", "remove_specks", "refine_radius",
                          "refine_foreground", "fill_holes", "invert", "keep_source_alpha", "bg_color", "bg_image",
                          "bg_blur", "shadow", "shadow_opacity", "crop_to_subject", "crop_padding_pct", "square_canvas"]

        def recompose(single, view_mode, quick, *vals, full: bool = False):
            """Re-apply matte ops + background on the cached matte (no model run)."""
            from ..processing.postprocess import PostSettings, apply_matte_ops

            if not single or not single.get("matte") or not os.path.exists(single["matte"]):
                return gr.skip(), gr.skip()
            d = dict(zip(PREVIEW_FIELDS, vals))
            bgk, color = background_from_quick(quick, d.get("bg_color") or "#FFFFFF")
            if bgk == "image" and not d.get("bg_image"):
                bgk = "transparent"  # "Image" chosen, picture not picked yet: keep the cutout until one is
            if quick == "Custom colour":
                color = d.get("bg_color") or "#FFFFFF"
            src = single["input"]
            if full:
                rgb, src_alpha = _load_rgb(src, os.path.getmtime(src))
                matte = _load_matte(single["matte"], os.path.getmtime(single["matte"]))
                if matte.shape != rgb.shape[:2]:
                    matte = np.asarray(Image.fromarray((np.clip(matte, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
                scale = 1.0
            else:
                rgb, src_alpha, matte, scale = _preview_arrays(src, os.path.getmtime(src), single["matte"],
                                                               os.path.getmtime(single["matte"]), 1400)
            post = PostSettings.from_dict({
                "sensitivity": d["sensitivity"], "threshold": d["threshold"],
                "offset_px": int(round(d["offset_px"] * scale)), "feather_px": d["feather_px"] * scale,
                "remove_specks": d["remove_specks"], "refine_radius": max(3, int(d["refine_radius"] * scale)),
                "refine_foreground": d["refine_foreground"], "fill_holes": d["fill_holes"], "invert": d["invert"],
                "keep_source_alpha": d["keep_source_alpha"], "background": bgk, "bg_color": color,
                "bg_image": d.get("bg_image") or None, "bg_blur": d["bg_blur"], "shadow": d["shadow"],
                "shadow_opacity": d["shadow_opacity"], "crop_to_subject": d["crop_to_subject"],
                "crop_padding_pct": d["crop_padding_pct"], "square_canvas": d["square_canvas"]})
            alpha = apply_matte_ops(matte, post, device="cpu", source_alpha=src_alpha if d["keep_source_alpha"] else None)
            if full:
                return rgb, alpha, post
            return view_layers(view_mode, rgb, alpha, post, single.get("before")), gr.skip()

        pv_inputs = [st_single, view, bg_quick] + [S[f] for f in PREVIEW_FIELDS]
        def bg_controls(q):
            return (gr.update(visible=q == "Custom colour"), gr.update(visible=q == "Image"),
                    gr.update(visible=q == "Blur"))

        bg_quick.change(bg_controls, inputs=[bg_quick], outputs=[S["bg_color"], S["bg_image"], S["bg_blur"]],
                        show_progress="hidden", queue=False)
        for c in [view, bg_quick, S["bg_color"], S["bg_image"], S["refine_foreground"], S["fill_holes"], S["invert"],
                  S["keep_source_alpha"], S["shadow"], S["crop_to_subject"], S["square_canvas"]]:
            c.change(recompose, inputs=pv_inputs, outputs=[slider, meta], show_progress="hidden",
                     trigger_mode="always_last", concurrency_id="recompose", concurrency_limit=1)
        for c in [S["sensitivity"], S["threshold"], S["offset_px"], S["feather_px"], S["remove_specks"],
                  S["refine_radius"], S["bg_blur"], S["shadow_opacity"], S["crop_padding_pct"]]:
            c.release(recompose, inputs=pv_inputs, outputs=[slider, meta], show_progress="hidden",
                      trigger_mode="always_last", concurrency_id="recompose", concurrency_limit=1)

        def save_version(single, view_mode, quick, *vals):
            from ..processing.postprocess import compose, save_outputs

            if not single:
                raise gr.Error("Run a model first.")
            all_vals = vals[len(PREVIEW_FIELDS):]
            pv_vals = vals[:len(PREVIEW_FIELDS)]
            rgb, alpha, post = recompose(single, view_mode, quick, *pv_vals, full=True)
            s = collect(all_vals, quick)
            post.output_format, post.jpg_quality = s.output_format, s.jpg_quality
            post.save_mask, post.save_overlay = s.save_mask, s.save_overlay
            img = compose(rgb, alpha, post, device="auto")
            res = save_outputs({"cutout": img, "alpha": alpha, "rgb": rgb}, Path(single["input"]).name,
                               s.output_dir, post, single.get("model", "edit"), "edit", s.organize_by_model,
                               s.naming, s.overwrite)
            gr.Info("Saved: " + ", ".join(Path(p).name for p in res.values()))
            return gr.update(value=list(res.values()), visible=True)

        save_btn.click(save_version, inputs=pv_inputs + COMP, outputs=[files_out])
        # a new result replaces the picture: the "Saved files" list of the previous one goes away with it
        st_single.change(lambda _s: gr.update(value=None, visible=False), inputs=[st_single], outputs=[files_out],
                         show_progress="hidden", queue=False)
        open_btn.click(lambda d: open_folder(d), inputs=[S["output_dir"]], outputs=None)

        # ---------------------------------------------------------------- batch
        def submit_batch(front: bool, files, quick, *vals):
            s = collect(vals, quick)
            presets.save_last_used(s)
            m = catalog.resolve(s.model)
            if files:
                paths = [f if isinstance(f, str) else f.name for f in files]
                jid = qm.add("images", s.to_dict(), title=f"{m.label}: {len(paths)} images", inputs=paths, front=front,
                             output_dir=s.batch_output or s.output_dir, model=m.id)
            elif s.batch_input:
                if not os.path.isdir(s.batch_input):
                    raise gr.Error(f"Folder not found: {s.batch_input}")
                jid = qm.add("folder", s.to_dict(), title=f"{m.label}: {Path(s.batch_input).name}/", front=front,
                             input_dir=s.batch_input, output_dir=s.batch_output, model=m.id)
            else:
                raise gr.Error("Upload images or enter an input folder.")
            return jid, '<div class="rm-result-meta"><b>⏳ Batch queued</b> — progress shows in the bar above.</div>'

        batch_run.click(lambda *a: submit_batch(True, *a), inputs=[batch_files, bg_quick, *COMP],
                        outputs=[st_batch_job, batch_info], show_progress="hidden")

        def submit_batch_queue(files, quick, *vals):
            jid, html_ = submit_batch(False, files, quick, *vals)
            gr.Info("Batch added to the queue")
            return jid, html_

        batch_add.click(submit_batch_queue, inputs=[batch_files, bg_quick, *COMP], outputs=[st_batch_job, batch_info],
                        show_progress="hidden")

        def open_batch(jid, out, inp_dir):
            j = qm.get(jid) if jid else None
            path = (j or {}).get("summary", {}).get("output_dir") or out or (inp_dir + "_rmbg" if inp_dir else OUTPUTS_DIR)
            return open_folder(path)

        batch_open.click(open_batch, inputs=[st_batch_job, S["batch_output"], S["batch_input"]], outputs=None)

        # ---------------------------------------------------------------- video
        EMPTY_PICK = {"frame": 0, "points": [], "labels": [], "scale": 1.0, "keep": None}

        def _vinfo(vid):
            return subj.video_info(vid, os.path.getmtime(vid))

        def video_loaded(vid, subject):
            if not vid:
                return ('<div class="rm-info">Upload a clip: its length, size and frame rate show here.</div>',
                        gr.update(maximum=1, value=0), gr.update(value=0), gr.update(value=0), None, dict(EMPTY_PICK),
                        gr.update(choices=[], value=[], visible=False), "")
            try:
                info = _vinfo(vid)
            except Exception as exc:
                raise gr.Error(f"Could not read the video: {exc}")
            dur = float(info.get("duration") or 0)
            meta_html = (f'<div class="rm-result-meta"><span>⏱ <b>{dur:.1f} s</b></span><span><b>{info["width"]}×'
                         f'{info["height"]}</b></span><span><b>{float(info.get("fps") or 0):.2f}</b> fps</span>'
                         f'<span><b>{info.get("frames", 0)}</b> frames</span>'
                         f'<span>audio <b>{"yes" if info.get("has_audio") else "no"}</b></span></div>')
            pick = dict(EMPTY_PICK)
            img = None
            if subject != "all":
                img, pick = _pick_frame(vid, 0.0, pick)
            return (meta_html, gr.update(maximum=max(0.04, round(dur, 2)), value=0), gr.update(value=0),
                    gr.update(value=0), img, pick, gr.update(choices=[], value=[], visible=False), "")

        def _pick_frame(vid, t, pick):
            info = _vinfo(vid)
            idx = subj.frame_index(info, t)
            frame, scale = subj.display_frame(vid, idx)
            pick = {"frame": idx, "points": [], "labels": [], "scale": scale, "keep": None}
            return subj.save_pick(Image.fromarray(frame), "frame"), pick

        video_in.change(video_loaded, inputs=[video_in, S["video_subject"]],
                        outputs=[video_meta, pick_time, video_start, video_end, pick_img, st_pick, pick_keep, pick_info],
                        show_progress="hidden")

        def pick_time_changed(vid, t):
            if not vid:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            img, pick = _pick_frame(vid, t, {})
            return img, pick, gr.update(choices=[], value=[], visible=False), ""

        pick_time.release(pick_time_changed, inputs=[video_in, pick_time],
                          outputs=[pick_img, st_pick, pick_keep, pick_info], show_progress="hidden",
                          trigger_mode="always_last")

        def engine_changed(e, m, sj):
            return (live.video_engine_card_html(e, m, sj), gr.update(visible=e == "vrmbg3"),
                    gr.update(visible=e == "frame"), gr.update(visible=e == "mam2"),
                    gr.update(visible=e == "corridorkey"))

        S["video_engine"].change(engine_changed, inputs=[S["video_engine"], S["model"], S["video_subject"]],
                                 outputs=[engine_card, row_vrmbg3, row_frame, row_mam2, row_ck],
                                 show_progress="hidden", queue=False)

        def codec_changed(codec, pix):
            key = enc.codec_key(codec)
            p = enc.pixel_format_for(key, pix)
            return (gr.update(choices=pix_choices(key), value=p), gr.update(visible=key == "h265"),
                    gr.update(visible=key == "av1"), gr.update(info=quality_info(key)), codec_note_html(key, p))

        S["video_codec"].change(codec_changed, inputs=[S["video_codec"], S["video_pix_fmt"]],
                                outputs=[S["video_pix_fmt"], S["h265_tune"], S["av1_film_grain"], S["video_quality"],
                                         codec_note], show_progress="minimal")
        # a codec picked by hand starts at its own default quality (a preset keeps its saved value)
        S["video_codec"].input(lambda c: enc.CODECS[enc.codec_key(c)].q_default, inputs=[S["video_codec"]],
                               outputs=[S["video_quality"]], show_progress="hidden", queue=False)

        def check_custom(text, codec):
            args, suffix, err = enc.parse_custom_args(text, codec)
            if err:
                return f'<div class="rm-info">⚠ {err}</div>'
            if not args:
                return '<div class="rm-info">Empty: the codec settings above are used.</div>'
            err = enc.check_custom_args(args, suffix)
            if err:
                return f'<div class="rm-info">⚠ FFmpeg refused these arguments: {err}</div>'
            return (f'<div class="rm-info">✅ FFmpeg accepts them; the videos are written as <b>{suffix}</b> '
                    f'(<code>{" ".join(args)}</code>).</div>')

        custom_check.click(check_custom, inputs=[S["video_custom_args"], S["video_codec"]], outputs=[custom_status],
                           show_progress="minimal")

        def subject_changed(sj, vid, e, m, pick):
            img = gr.skip()
            if sj != "all" and vid and not (pick or {}).get("points"):
                try:
                    img, pick = _pick_frame(vid, 0.0, pick)
                except Exception:
                    pass
            return (gr.update(visible=sj == "text"), gr.update(visible=sj != "all"), gr.update(visible=sj != "all"),
                    live.video_engine_card_html(e, m, sj), img, pick)

        S["video_subject"].change(subject_changed, inputs=[S["video_subject"], video_in, S["video_engine"], S["model"],
                                                           st_pick],
                                  outputs=[S["video_subject_text"], subject_box, S["subject_expand_px"], engine_card,
                                           pick_img, st_pick], show_progress="hidden")

        def _redraw(vid, pick):
            frame, _scale = subj.display_frame(vid, pick["frame"])
            img = subj.draw_points(frame, pick["points"], pick["labels"], to_display=1.0 / pick["scale"])
            return subj.save_pick(img, "clicks")

        def pick_clicked(vid, pick, lab, evt: gr.SelectData):
            if not vid or not pick:
                return gr.skip(), gr.skip()
            x, y = evt.index[0], evt.index[1]
            pick = dict(pick)
            pick["points"] = list(pick["points"]) + [[round(x * pick["scale"], 1), round(y * pick["scale"], 1)]]
            pick["labels"] = list(pick["labels"]) + [1 if lab.startswith("✚") else 0]
            pick["keep"] = None
            return _redraw(vid, pick), pick

        pick_img.select(pick_clicked, inputs=[video_in, st_pick, pick_label], outputs=[pick_img, st_pick],
                        show_progress="hidden", trigger_mode="multiple", concurrency_id="video_click",
                        concurrency_limit=1)

        def pick_cleared(vid, pick):
            if not vid:
                return gr.skip(), dict(EMPTY_PICK), gr.update(choices=[], value=[], visible=False), ""
            pick = dict(pick or EMPTY_PICK, points=[], labels=[], keep=None)
            return _redraw(vid, pick), pick, gr.update(choices=[], value=[], visible=False), ""

        pick_clear.click(pick_cleared, inputs=[video_in, st_pick], outputs=[pick_img, st_pick, pick_keep, pick_info],
                         show_progress="hidden")

        def find_subject(vid, sj, text, pick, quick, *vals):
            if not vid:
                raise gr.Error("Upload a video first.")
            if sj == "text" and not (text or "").strip():
                raise gr.Error("Type what to keep, for example: person, the dog, red car.")
            if sj == "clicks" and not (pick or {}).get("points"):
                raise gr.Error("Click the subject on the picture first.")
            s = collect(vals, quick)
            pick = pick or dict(EMPTY_PICK)
            jid = qm.add("subject", s.to_dict(), title=f"Find subject: {Path(vid).name}", inputs=[vid], front=True,
                         model="sam3", extra={"frame_index": pick["frame"], "text": (text or "").strip() if sj == "text" else "",
                                              "points": pick["points"] if sj == "clicks" else [],
                                              "labels": pick["labels"] if sj == "clicks" else []})
            return jid, '<div class="rm-info">🔍 Finding the subject with SAM 3.1… (the first time it loads the model)</div>'

        pick_find.click(find_subject, inputs=[video_in, S["video_subject"], S["video_subject_text"], st_pick, bg_quick,
                                              *COMP],
                        outputs=[st_subject_job, pick_info], show_progress="hidden")

        def keep_changed(keep, pick):
            pick = dict(pick or EMPTY_PICK)
            pick["keep"] = [int(k) for k in (keep or [])]
            return pick

        pick_keep.change(keep_changed, inputs=[pick_keep, st_pick], outputs=[st_pick], show_progress="hidden",
                         queue=False)

        def submit_video(front: bool, preview: bool, vid, t0, t1, pick, quick, *vals):
            if not vid:
                raise gr.Error("Upload a video first.")
            s = collect(vals, quick)
            if not s.video_outputs:
                raise gr.Error("Pick at least one output format.")
            problem = video_outputs_problem(s.video_outputs, s.bg_image)  # the picture is the Pictures tab's
            if problem:
                raise gr.Error(problem)
            if s.video_subject == "text" and not s.video_subject_text.strip():
                raise gr.Error("Type what to keep (Subject step), or choose Everything in front.")
            pick = pick or dict(EMPTY_PICK)
            if s.video_subject == "clicks" and not pick.get("points"):
                raise gr.Error("Click the subject on the picture in the Subject step first.")
            t0, t1 = float(t0 or 0), float(t1 or 0)
            if t1 and t1 <= t0:
                raise gr.Error("The end time must be after the start time (0 = to the end).")
            _a, _s, err = enc.parse_custom_args(s.video_custom_args, s.video_codec)
            if err:
                raise gr.Error(f"Custom FFmpeg video arguments (Encoding): {err}")
            if preview:
                t1 = t0 + PREVIEW_SECONDS if not t1 else min(t1, t0 + PREVIEW_SECONDS)
            presets.save_last_used(s)
            e = catalog.VIDEO_ENGINES.get(s.video_engine) or catalog.VIDEO_ENGINES["vrmbg3"]
            what = catalog.resolve(s.model).label if e.id == "frame" else e.label
            extra = {"start_s": t0, "end_s": t1, "preview": preview,
                     "subject": {"mode": s.video_subject, "text": s.video_subject_text.strip(),
                                 "frame_index": pick.get("frame", 0), "points": pick.get("points") or [],
                                 "labels": pick.get("labels") or [], "keep": pick.get("keep")}}
            title = f"{'Try 3 s' if preview else 'Video'} · {what}: {Path(vid).name}"
            jid = qm.add("video", s.to_dict(), title=title, inputs=[vid], front=front,
                         model=s.model if e.id == "frame" else e.id, extra=extra)
            if not front:
                gr.Info("Video added to the queue")
            return jid, '<div class="rm-result-meta"><b>⏳ Video queued</b> — progress shows in the bar above.</div>'

        VID_INPUTS = [video_in, video_start, video_end, st_pick, bg_quick, *COMP]
        video_run.click(lambda *a: submit_video(True, False, *a), inputs=VID_INPUTS,
                        outputs=[st_video_job, video_info], show_progress="hidden")
        video_preview.click(lambda *a: submit_video(True, True, *a), inputs=VID_INPUTS,
                            outputs=[st_video_job, video_info], show_progress="hidden")
        video_add.click(lambda *a: submit_video(False, False, *a), inputs=VID_INPUTS,
                        outputs=[st_video_job, video_info], show_progress="hidden")

        video_open.click(lambda jid, d: open_folder(job_folder(qm, jid, d, "videos")),
                         inputs=[st_video_job, S["output_dir"]], outputs=None)
        studio.wire(sc, S, qm, collect, COMP, st_sam_find_job, st_sam_job, _vinfo)
        keyer.wire(kc, S, qm, collect, COMP, st_ck_prev_job, st_ck_job, _vinfo)
        mocap.wire(mc, S, qm, collect, COMP, st_mc_job, _vinfo)

        # ---------------------------------------------------------------- compare
        def submit_compare(img, models_sel, quick, *vals):
            if not img:
                raise gr.Error("Add an image to compare.")
            if not models_sel:
                raise gr.Error("Tick at least one model.")
            s = collect(vals, quick)
            jid = qm.add("compare", s.to_dict(), title=f"Compare {len(models_sel)} models: {Path(img).name}",
                         inputs=[img], models=list(models_sel), front=True)
            n = len(models_sel)
            cols = 1 if n == 1 else 2 if n in (2, 4) else 3  # every result visible at once, no inner scrolling
            return (jid, '<div class="rm-result-meta"><b>⏳ Comparing…</b> results appear one by one.</div>',
                    gr.update(value=[], columns=cols))

        cmp_run.click(submit_compare, inputs=[cmp_in, cmp_models, bg_quick, *COMP],
                      outputs=[st_compare_job, cmp_info, cmp_gallery], show_progress="hidden")

        def batch_count_html(files):
            n = len(files or [])
            if not n:
                return '<div class="rm-info">Drop images here: each upload adds to the list; ✕ clears it.</div>'
            return (f'<div class="rm-info"><b>{n}</b> image{"s" if n != 1 else ""} in the list · a new upload adds to '
                    'it · ✕ clears it · the list stays after a run, so you can rerun it with other settings.</div>')

        batch_files.change(batch_count_html, inputs=[batch_files], outputs=[batch_count], show_progress="hidden",
                           queue=False)

        # ---------------------------------------------------------------- results refresh (fired by the poller)
        def refresh(single_jid, batch_jid, video_jid, cmp_jid, subject_jid, sam_find_jid, sam_jid, ck_prev_jid, ck_jid, mc_jid,
                    seen, display_images, current_model):
            seen = dict(seen or {})
            # slider, meta, st_single, batch_gallery, batch_info, video_out, video_files, video_info, cmp_gallery,
            # cmp_info, model_card, pick_img, pick_keep, pick_info, studio: pick, keep, info, out_img, out_vid, files,
            # result, keyer: out_img, out_vid, files, result (the preview fills out_img and result)
            outs = [gr.skip()] * 29
            finished = False

            def changed(jid):
                j = qm.get(jid) if jid else None
                if not j:
                    return None
                nonlocal finished
                sig = (len(j.get("items", [])), j["status"])
                if seen.get(jid) == sig:
                    return None
                seen[jid] = sig
                if j["status"] in ("done", "error"):
                    finished = True  # files may have been downloaded: refresh the model card
                return j

            j = changed(single_jid)
            if j:
                if j["status"] == "error":
                    outs[1] = f'<div class="rm-result-meta" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
                elif j["status"] == "cancelled":
                    outs[1] = '<div class="rm-result-meta"><b>Cancelled.</b></div>'
                elif j.get("items"):
                    it = j["items"][-1]
                    o = it.get("outputs") or {}
                    cut = o.get("cutout")
                    src = it.get("input")
                    single = {"input": src, "matte": it.get("matte"), "outputs": o, "model": it.get("model")}
                    try:
                        before = save_preview(Image.open(src).convert("RGB"), "before")
                        after = save_preview(Image.open(cut), "after") if cut else before
                        single["before"] = before
                        outs[0] = (before, after)
                    except Exception:
                        pass
                    summ = j.get("summary") or {}
                    m = catalog.resolve(it.get("model") or j.get("model") or "rmbg_3_0")
                    w = h = "?"
                    try:
                        with Image.open(src) as im:
                            w, h = im.size
                    except Exception:
                        pass
                    t = it.get("seconds")
                    outs[1] = (f'<div class="rm-result-meta"><span>✅ <b>{m.label}</b></span>'
                               f'<span>Precision <b>{str(summ.get("precision", "")).upper() or "…"}</b></span>'
                               f'<span>Model time <b>{t:.2f} s</b></span>' if t is not None else '') + (
                        f'<span>Size <b>{w}×{h}</b></span><span>Saved <b>{Path(cut).name if cut else "-"}</b></span></div>')
                    outs[2] = single
                    try:  # pre-build the preview cache so the first background / view switch is instant
                        if single.get("matte") and os.path.exists(single["matte"]):
                            threading.Thread(target=_preview_arrays, daemon=True, args=(
                                src, os.path.getmtime(src), single["matte"], os.path.getmtime(single["matte"]), 1400)).start()
                    except Exception:
                        pass
            j = changed(batch_jid)
            if j:
                items = j.get("items", [])
                if display_images:
                    pics = []
                    for it in reversed(items[-24:]):
                        c = (it.get("outputs") or {}).get("cutout")
                        if c and os.path.exists(c):
                            try:
                                pics.append((thumb_of(c), Path(it["input"]).name))
                            except Exception:
                                pass
                    outs[3] = pics
                summ = j.get("summary") or {}
                if j["status"] == "done":
                    outs[4] = (f'<div class="rm-result-meta"><span>✅ <b>{summ.get("processed", 0)}</b> images</span>'
                               f'<span>skipped <b>{summ.get("skipped", 0)}</b></span>'
                               f'<span><b>{summ.get("per_image_s", 0):.2f} s</b> per image</span>'
                               f'<span>Output <b>{summ.get("output_dir", "")}</b></span></div>')
                elif j["status"] == "error":
                    outs[4] = f'<div class="rm-result-meta" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
                else:
                    outs[4] = f'<div class="rm-result-meta"><b>{len(items)}</b> done · {j["msg"]}</div>'
            j = changed(video_jid)
            if j:
                vids = [(it.get("outputs") or {}) for it in j.get("items", [])]
                paths = [p for d in vids for p in d.values() if p and os.path.isfile(p)]
                play = next((p for p in paths if p.endswith((".mp4", ".webm"))), None)
                outs[5] = play if play else gr.skip()
                outs[6] = paths or gr.skip()
                summ = j.get("summary") or {}
                if j["status"] == "done":
                    outs[7] = (f'<div class="rm-result-meta">✅ <b>{summ.get("frames", 0)}</b> frames at '
                               f'<b>{summ.get("fps_processing", 0)}</b> frames/s · {summ.get("output_dir", "")}'
                               f'{frame_folders_note(j.get("items"))}</div>')
                elif j["status"] == "error":
                    outs[7] = f'<div class="rm-result-meta" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
            j = changed(cmp_jid)
            if j:
                pics = [(thumb_of(it["outputs"]["cutout"], 1600),
                         f'{it.get("label")} · {it.get("precision", "").upper()} · {it.get("seconds", 0):.2f} s')
                        for it in j.get("items", []) if it.get("outputs", {}).get("cutout")]
                outs[8] = pics
                if j["status"] == "error":
                    outs[9] = f'<div class="rm-result-meta" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
                elif j["status"] == "done":
                    outs[9] = '<div class="rm-result-meta">✅ Done. Times are warm model times on this GPU.</div>'
            j = changed(subject_jid)
            if j:
                if j["status"] == "error":
                    outs[13] = f'<div class="rm-info" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
                elif j["status"] == "cancelled":
                    outs[13] = '<div class="rm-info">Cancelled.</div>'
                elif j.get("items"):
                    it = j["items"][-1]
                    ov = (it.get("outputs") or {}).get("overlay")
                    cands = it.get("candidates") or []
                    if ov and os.path.exists(ov):
                        outs[11] = ov
                    ids = [str(c["obj_id"]) for c in cands]
                    if len(ids) > 1:
                        outs[12] = gr.update(choices=[(f'{c["obj_id"]} · {100 * c.get("score", 0):.0f} %', str(c["obj_id"]))
                                                      for c in cands], value=ids, visible=True)
                    else:
                        outs[12] = gr.update(choices=[], value=[], visible=False)
                    outs[13] = ('<div class="rm-info">✅ Found <b>{}</b> · untick numbers you do not want. Then '
                                'process the video.</div>'.format(f"{len(ids)} matches" if len(ids) != 1 else "the subject")
                                if ids else '<div class="rm-info" style="color:#dc2626">Nothing found on this frame: '
                                'try another word, another frame or clicks.</div>')
            j = changed(sam_find_jid)
            if j:
                outs[14:17] = studio.refresh_find(j)
            j = changed(sam_jid)
            if j:
                outs[17:21] = studio.refresh_run(j)
            j = changed(ck_prev_jid)
            if j:
                outs[21], outs[24] = keyer.refresh_preview(j)
            j = changed(ck_jid)
            if j:
                outs[21:25] = keyer.refresh_run(j)
            j = changed(mc_jid)
            if j:
                outs[25:29] = mocap.refresh_run(j)
            if finished and current_model:
                try:
                    outs[10] = live.model_card_html(current_model)
                except Exception:
                    pass
            return (*outs, seen)

        live_html.click(refresh, inputs=[st_single_job, st_batch_job, st_video_job, st_compare_job, st_subject_job,
                                         st_sam_find_job, st_sam_job, st_ck_prev_job, st_ck_job, st_mc_job, st_seen,
                                         S["display_images"], S["model"]],
                        outputs=[slider, meta, st_single, batch_gallery, batch_info, video_out, video_files, video_info,
                                 cmp_gallery, cmp_info, model_card, pick_img, pick_keep, pick_info, sc.pick, sc.keep,
                                 sc.info, sc.out_img, sc.out_vid, sc.files, sc.result, kc.out_img, kc.out_vid,
                                 kc.files, kc.result, mc.model3d, mc.out_vid, mc.files, mc.result, st_seen],
                        show_progress="hidden", concurrency_id="refresh", concurrency_limit=1,
                        trigger_mode="always_last")

        # ---------------------------------------------------------------- queue / models / settings
        clear_btn.click(lambda: qm.clear_finished(), outputs=None, queue=False)
        unload_btn.click(lambda: (qm.add("unload", {}, title="Unload models from GPU"), gr.Info("Unload queued"))[1],
                         outputs=None, queue=False)
        log_btn.click(lambda: qm.log_tail(300), outputs=[log_box], queue=False)

        def dl_group(which):
            st = presets.load_last_used().to_dict()
            if which == "rmbg3":
                qm.add("download", st, title="Download RMBG-3.0 INT8", models=["rmbg_3_0"], precisions=["int8"],
                       model="rmbg_3_0")
            else:
                qm.add("download", st, title="Download all BiRefNet-family models (INT8)",
                       models=[m.id for m in catalog.BIREFNET_MODELS], precisions=["int8"])
            gr.Info("Download queued (see the progress bar at the top)")

        dl_rmbg3.click(lambda: dl_group("rmbg3"), outputs=None, queue=False)
        dl_birefnet.click(lambda: dl_group("birefnet"), outputs=None, queue=False)

        def rescan_custom_models(current_model, current_cmp):
            choices = model_choices()
            ids = {c[1] for c in choices}
            n = len(catalog.custom_models())
            gr.Info(f"{n} custom model(s) in {catalog.custom_dir()}" if n else
                    f"No custom models yet: put .safetensors or .pth files in {catalog.custom_dir()}")
            return (gr.update(choices=choices, value=current_model if current_model in ids else choices[0][1]),
                    gr.update(choices=choices, value=[c for c in (current_cmp or []) if c in ids]))

        rescan_custom.click(rescan_custom_models, inputs=[S["model"], cmp_models], outputs=[S["model"], cmp_models],
                            queue=False, show_progress="hidden")
        restart_btn.click(lambda: (qm.force_stop(), gr.Info("GPU worker stopped; it restarts with the next job"))[1],
                          outputs=None, queue=False)
        def vram_changed(p):
            last = presets.load_last_used()  # remembered at once: model sizes and downloads follow the card
            last.vram_preset = p
            presets.save_last_used(last)
            return f'<div class="rm-info">{vram.describe(p)}</div>'

        S["vram_preset"].change(vram_changed, inputs=[S["vram_preset"]],
                                outputs=[vram_desc], show_progress="hidden", queue=False)

        def do_load_preset(name):
            if not name:
                raise gr.Error("Pick a preset first.")
            s = presets.load_preset(name)
            if s is None:
                raise gr.Error(f"Could not read preset {name}.")
            presets.save_last_selected(name)
            return [gr.update(value=quick_from_settings(s)), *settings_updates(s),
                    f'<div class="rm-info">✅ Loaded <b>{name}</b></div>']

        # The outputs are applied in order and each changed field's change event recomposes the preview with the
        # values of that moment: with the background radio last, a field's recompose went out with the old background
        # and could finish last (E-commerce preset: White selected, transparent preview). So the radio comes first,
        # and one recompose after the load, with every new value in place, is the last word.
        preset_load.click(do_load_preset, inputs=[preset_dd], outputs=[bg_quick, *COMP, preset_status],
                          show_progress="hidden").then(
            recompose, inputs=pv_inputs, outputs=[slider, meta], show_progress="hidden",
            concurrency_id="recompose", concurrency_limit=1)

        def do_save_preset(name, selected, quick, *vals):
            target = (name or "").strip() or (selected if selected and not selected.startswith(presets.BUILTIN_PREFIX) else "")
            if not target:
                raise gr.Error("Type a preset name (or select one of your presets to overwrite it).")
            s = collect(vals, quick)
            try:
                saved = presets.save_preset(target, s)
            except ValueError as exc:
                raise gr.Error(str(exc))
            presets.save_last_selected(saved)
            return gr.update(choices=presets.list_presets(), value=saved), f'<div class="rm-info">✅ Saved <b>{saved}</b></div>'

        preset_save.click(do_save_preset, inputs=[preset_name, preset_dd, bg_quick, *COMP],
                          outputs=[preset_dd, preset_status], show_progress="hidden")

        def do_delete_preset(name):
            if not name:
                raise gr.Error("Pick a preset first.")
            try:
                presets.delete_preset(name)
            except ValueError as exc:
                raise gr.Error(str(exc))
            return gr.update(choices=presets.list_presets(), value=None), f'<div class="rm-info">🗑 Deleted <b>{name}</b> (kept in presets/deleted)</div>'

        preset_del.click(do_delete_preset, inputs=[preset_dd], outputs=[preset_dd, preset_status], show_progress="hidden")
        preset_refresh.click(lambda: gr.update(choices=presets.list_presets()), outputs=[preset_dd], queue=False)

    from .perf import front_state_components, trim_progress_tracking

    front_state_components(demo)
    trim_progress_tracking(demo)
    return demo


GUIDE_MD = """
## Quick start
1. **Drop an image** on the first tab (or paste it with Ctrl+V, use the webcam, or load a URL).
2. **Pick a model.** *RMBG-3.0* gives the best mattes on hard images (hair, fur, motion blur, groups, holes, glass, product text). The *BiRefNet* models are much faster and great for big batches and video.
3. Press **Remove Background**. Switch the **view** (cutout, mask, overlay, side by side) and the **background** (transparent, white, black, green screen, any colour, an image, or a blur of the original) instantly: no new model run.
4. Fine-tune the edges in **Refine edges and matte**, then **Save this version**.

## Which model?
- **RMBG-3.0 (8B, INT8 ConvRot)**: best quality. About 2 s per image on a fast GPU; runs on 8 GB cards by streaming model blocks.
- **RMBG-2.0**: Bria's fast, reliable 1024 model.
- **BEN3**: hair, beards, fur and sheer veils (the veil stays see-through); fast and steady on video frames.
- **BiRefNet HR / HR Matting**: large photos; Matting keeps soft, semi-transparent edges.
- **BiRefNet Dynamic**: works at each image's own size and aspect ratio.
- **BiRefNet Lite / Lite 2K**: the fastest, ideal for video and thousands of images.
- **Lucida**: glass, camouflage, text and logos, illustrations. **ToonOut**: anime and cartoons.
- **BiRefNet-V2** specialists: **DIS5K** (and Lite) for thin stems, wires and lattices, **COD** for camouflaged
  subjects, **HRSOD** for the single most eye-catching object. Far steadier than the v1 versions.
- Compare any of them on your own image in the **⚖ Compare** tab.

## Speed and memory
- **INT8 ConvRot** halves model memory and runs on INT8 tensor cores; quality stays practically identical to BF16.
- Choose your card in **Settings → GPU memory** (8 to 32 GB) or leave it on *Auto*.
- Jobs run in a separate GPU worker: **Cancel** stops after the current step, **Force stop** frees all VRAM at once.
- Everything you start goes through the **Queue**: add as many jobs as you like; they survive an app restart.

## Batch
- Batch processes uploaded files or a whole folder tree (mirrored output folders, skip already processed).

## Video
1. **Upload a clip**, optionally set a **start and end time**, and press **Try 3 s** to check the result on a short piece first.
2. **Pick the engine:**
   - **VRMBG-3.0**: Bria's video model. It looks at the previous frame and its matte, so edges stay steady without any clicks. The default.
   - **Image model, frame by frame**: any image model of the first tab on every frame (anime, glass, matting…), with flicker reduction.
   - **Matting Anything 2**: you pick the subject and it follows it with the finest soft edges: hair, fur, motion blur, any object.
   - **CorridorKey**: for green-screen and blue-screen footage. It keys the screen with soft edges and gives the subject its true colours back, without green spill.
3. **Pick the subject (optional):** *Everything in front*, or let **SAM 3.1** follow what you describe (*person*, *the dog*, *red car*) or what you click on a frame (green = keep, red = remove). **Find subject** shows what it found, numbered; untick what you do not want.
4. Outputs: transparent WebM, ProRes 4444 (alpha), green-screen MP4, mask MP4, cutout on an image, or PNG frames, all with the original audio. Temporal memory restarts by itself at scene cuts.
5. **Encoding** (Output step): the codec of the green-screen, on-image and mask videos (H.264, H.265 with 10-bit, AV1, or the same on an NVIDIA GPU with NVENC, which falls back to the CPU codec by itself when the card or driver cannot), the quality (CRF / CQ, lower = better), preset, pixel format, H.265 tune and AV1 film grain; the transparent WebM quality and speed; ProRes 4444 or 4444 XQ; the audio (automatic, copy the original, AAC, Opus or none, with bitrate). Advanced users can type their own FFmpeg video arguments and test them with **Check arguments**.

## Object Studio (SAM 3.1)
Find, follow and use any objects in a picture, a folder of pictures or a video, not only for background removal.
1. **What to find:** type **concepts** separated by commas (*person, dog, red car, helmet, license plate*): each one is its own class and every match is found. Or **click** an object (*Include* / *Exclude* parts of it), draw a **Box** around it (two clicks), and press **Next object** to add more objects. An **Example box** around one object finds every object that looks like it (with the concepts, or alone).
2. **Find** shows everything numbered with its concept and confidence; untick the numbers you do not want. In a video, the objects are followed through the whole clip; *Detection settings → look for new objects every N frames* also adds matching objects that appear later.
3. **Effect:** highlight with colours, numbers, names, scores, boxes and outlines; cut the objects out or cut them away (transparent); black & white mask; **blur or pixelate them** (faces, license plates, people: privacy); blur the background (portrait look); colour splash; spotlight; solid silhouettes; a new background colour or picture. *Grow / shrink* and *Soft edges* shape every mask. *Edges: Matting Anything 2* turns every object into a soft matte (hair, fur, motion blur) in pictures and videos; in a video it follows the objects found on the picked frame.
4. **Save:** the effect picture or video, a mask of each object (PNG, or an MP4 per object in a video), cut-outs of each object, a 16-bit object ID map, JSON with boxes, scores and areas per frame, **COCO** and **YOLO** segmentation labels (a folder of pictures becomes one labelled dataset) and a CSV with the object count per frame. Videos use the Video tab's encoding settings and keep the audio.

## Green Screen Keyer
CorridorKey for green-screen and blue-screen footage: a picture, a folder of pictures or a video. The Video tab's CorridorKey engine uses the same settings.
1. **Screen and hint:** the screen colour (or *Detect automatically*) and where the rough matte comes from: a **colour key** (raise *tolerance* for uneven lighting), **SAM 3.1** (type what to keep: *person, guitar*), the **AI matte** of the model on the first tab, or **your own matte**: a picture (also a garbage matte used on every frame), a video with one matte per frame, or a folder with one matte per picture (same file names). White = keep.
2. **Hint shaping:** *Soft* uses the matte as it is (best for AI mattes); *Coarse* erodes and blurs it (best for hard masks and glass); *Shrink*, *Grow* and *Blur* fine-tune it.
3. **Keyer:** working size (2048 = trained size), how much screen spill to remove from hair and edges, the edge refiner strength, speck removal, and *Keep source texture* (original pixels inside the subject, clean keyed colour on the edges).
4. **Preview frame** keys one picture or video frame and shows source, hint, alpha and result side by side: tune, preview again, then press **Key**.
5. **Save:** cut-out PNG, premultiplied PNG, 16-bit alpha, the foreground colour, a composite on your colour or picture, and the hint; videos: transparent WebM, ProRes 4444, MP4 on a colour or picture, alpha matte MP4 and PNG sequences, with the Video tab's encoding settings and audio.

## Motion Capture
Turns a video of people into a skeleton animation (77 joints: body and fingers) for Blender, Maya, Unity and Unreal Engine. A fixed camera works best; up to 60 s per run (set Start and End for longer clips).
1. **Video:** upload a clip; Start and End pick the part to capture.
2. **Who:** describe the person (*person*, *the man on the left*, *the dancer*). SAM 3.1 finds and follows every match; **People** keeps the largest N, one animation each.
3. **Motion:** the **Engine** reconstructs the motion in 3D: **GEM-X** or **FlowHMR**, two different models (when a pose comes out wrong, try the other). *Smoothing* removes jitter (Strong also softens fast moves); *Smooth fingers*; *Feet on the floor* puts the lowest point of the body on the ground; *Start at the origin* moves the first position to the centre; the export frame rate (captured at 30 fps). **Contact cleanup:** *Foot lock* keeps planted feet still (no sliding or floating), *Palm lock* does the same for hands on the floor, *No drift* removes sideways creep during contacts, *Flat floor* off suits stairs and steps, *Hip height* moves the hips up or down while a foot is planted.
4. **Save:** FBX for Blender / Maya / Unity (rest pose: SOMA bind, T-pose or A-pose; optional rest pose as frame 0 for retargeters), BVH, **Unreal Engine 5 Manny / Quinn** FBX (already retargeted to the stock mannequin skeleton), an animated GLB, **face expressions** (ARKit 52 blendshapes as a Live Link Face CSV, one per person), a preview video (skeleton and body over the source, beside a 3D side view) and the raw motion data (.npz).
5. **Result:** the animated GLB plays in the 3D view (drag to orbit, scroll to zoom) next to the preview video. **Try 3 s** captures 3 seconds first to check the person and the settings.
- Blender: import FBX with *Automatic Bone Orientation* off, or BVH with Scale 1, Forward -Z, Up Y.

## Your own models
- Put your own BiRefNet checkpoints (`.safetensors`, `.pth`, `.pt`, `.bin`, for example a fine-tune) in `pretrained_models/custom`, then click **Models → Rescan custom models**.
- They appear in every model list as *Custom: name*. The backbone (Swin-L or Swin-T) is read from the weights; *Auto* precision runs them in FP16, and INT8 ConvRot is made on load.
"""
