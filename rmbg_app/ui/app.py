"""Gradio UI of SECourses RMBG Pro."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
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
from ..settings import (AppSettings, BACKGROUNDS, OUTPUT_FORMATS, PRECISIONS, RESOLUTION_MODES, RMBG3_RESIDENCY,
                        VIDEO_OUTPUTS, VRAM_PRESETS)
from . import live
from .pickers import folder_field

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


# ----------------------------------------------------------------------------- helpers
def step(n: str, title: str, hint: str = "") -> gr.HTML:
    return gr.HTML(f'<div class="rm-step"><b>{n}</b>{title}<span>{hint}</span></div>', padding=False,
                   apply_default_css=False)


def open_folder(path: str):
    path = os.path.abspath(path or OUTPUTS_DIR)
    os.makedirs(path, exist_ok=True)
    try:
        if platform.system() == "Windows":
            os.startfile(path)  # noqa: S606
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return gr.Info(f"Opened {path}")
    except Exception as exc:
        return gr.Warning(f"Could not open the folder ({exc}). Path: {path}")


def model_line(model_id: str) -> str:
    m = catalog.resolve(model_id)
    return (f'<div class="rm-result-meta"><span>Model: <b>{m.label}</b></span>'
            f'<span>change it on the ✂ Remove Background tab or with a preset</span></div>')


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
    img = Image.fromarray(arr if arr.dtype == np.uint8 else (arr * 255).astype(np.uint8))
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    out = np.asarray(img)
    return (out if arr.dtype == np.uint8 else out.astype(np.float32) / 255.0), s


@lru_cache(maxsize=4)
def _preview_arrays(src: str, src_mtime: float, matte: str, matte_mtime: float, max_side: int):
    """Source, source alpha and matte downscaled once per result for live previews."""
    rgb, src_alpha = _load_rgb(src, src_mtime)
    m = _load_matte(matte, matte_mtime)
    if m.shape != rgb.shape[:2]:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((rgb.shape[1], rgb.shape[0]),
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

            full_key = "bf16" if m.family == "rmbg3" else "fp16"
            rows.append({"id": m.id, "label": m.label, "group": m.group, "best_for": m.best_for,
                         "int8": stat("int8"), "full": stat(full_key, "bf16" if m.family == "rmbg3" else "int8"),
                         "full_key": full_key})
        for m in catalog.custom_models():
            p = catalog.custom_path(m.id)
            rows.append({"id": m.id, "label": m.label, "group": m.group, "custom": True, "path": p,
                         "size": os.path.getsize(p) if os.path.isfile(p) else 0})
        rows.append({"custom_dir": catalog.custom_dir()})
        return rows

    def rm_model_download(arg):
        mid, prec = (arg or {}).get("id"), (arg or {}).get("precision", "int8")
        m = catalog.resolve(mid)
        st = presets.load_last_used().to_dict()
        if m.family == "rmbg3":  # the files the app will use with the current VRAM preset (BF16 = max precision)
            st["rmbg3_te_precision"] = "bf16" if prec == "bf16" else vram.rmbg3_text_encoder(
                st.get("rmbg3_te_precision", "auto"), st.get("vram_preset", "Auto"))
        qm.add("download", st, title=f"Download {m.label} ({prec.upper()})", models=[m.id], precisions=[prec], model=m.id)
        return {"ok": True}

    with gr.Blocks(title="SECourses RMBG Pro", fill_width=True) as demo:
        st_single_job = gr.State("")
        st_single = gr.State(None)
        st_batch_job = gr.State("")
        st_video_job = gr.State("")
        st_compare_job = gr.State("")
        st_seen = gr.State({})

        live.hero()
        live_html = live.live_strip(rm_snapshot, rm_control)

        with gr.Tabs(elem_classes="rm-tabs", elem_id="rm-tabs") as tabs:
            # ======================================================== single image
            with gr.Tab("✂ Remove Background", id="single"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Image", "drop, paste (Ctrl+V), webcam or URL")
                            inp = gr.Image(type="filepath", sources=["upload", "clipboard", "webcam"], height=400,
                                           label="Input image", show_label=False, elem_classes="rm-checker")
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
                                                             info="Auto: INT8 ConvRot on supported GPUs")
                                S["resolution_mode"] = gr.Radio(RESOLUTION_MODES, value=s0.resolution_mode,
                                                                label="Working size (BiRefNet)",
                                                                info="Model default = the size it was trained at")
                            with gr.Row(visible=s0.resolution_mode == "Custom") as custom_row:
                                S["custom_width"] = gr.Number(value=s0.custom_width, label="Width", precision=0, step=32)
                                S["custom_height"] = gr.Number(value=s0.custom_height, label="Height", precision=0, step=32)
                        with gr.Row():
                            run_btn = gr.Button("✂ Remove Background", variant="primary", elem_classes="rm-go", scale=3)
                            add_btn = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
                    with gr.Column(scale=6, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("3", "Result", "drag the slider · switch views and backgrounds instantly")
                            slider = gr.ImageSlider(label="Before / after", show_label=False, height=560,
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
                                                       elem_classes="rm-gallery-checker", preview=False)
                            batch_open = gr.Button("📂 Open batch output folder", elem_classes="rm-small")

            # ======================================================== video
            with gr.Tab("🎬 Video", id="video"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=380):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Video", "MP4, MOV, MKV, WebM…")
                            video_in = gr.Video(sources=["upload"], label="Input video", height=320)
                            video_model = gr.HTML(model_line(s0.model), padding=False)
                            S["video_outputs"] = gr.CheckboxGroup(VID_CHOICES, value=s0.video_outputs,
                                                                  label="Outputs")
                            with gr.Row():
                                S["temporal_smoothing"] = gr.Slider(0, 0.9, value=s0.temporal_smoothing, step=0.05,
                                                                    label="Flicker reduction",
                                                                    info="Smooths the matte between frames, never on motion")
                                S["video_frame_step"] = gr.Slider(1, 10, value=s0.video_frame_step, step=1,
                                                                  label="Process every Nth frame")
                            S["video_bg_color"] = gr.ColorPicker(value=s0.video_bg_color, label="Screen colour")
                            gr.HTML('<div class="rm-info">BiRefNet Lite / Lite 2K / Dynamic are the fast choices for video '
                                    '(RMBG-3.0 takes about 2 s per frame).</div>', padding=False)
                        with gr.Row():
                            video_run = gr.Button("🎬 Process Video", variant="primary", elem_classes="rm-go", scale=3)
                            video_add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
                    with gr.Column(scale=6, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("2", "Result")
                            video_out = gr.Video(label="Preview", height=420, interactive=False)
                            video_files = gr.File(label="All outputs", file_count="multiple", interactive=False)
                            video_info = gr.HTML(padding=False)

            # ======================================================== compare
            with gr.Tab("⚖ Compare Models", id="compare"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=360):
                        with gr.Group(elem_classes="rm-card"):
                            step("1", "Image")
                            cmp_in = gr.Image(type="filepath", sources=["upload", "clipboard"], height=330,
                                              show_label=False)
                            step("2", "Models", "each runs on the same image")
                            cmp_models = gr.CheckboxGroup(MODEL_CHOICES, value=COMPARE_DEFAULT, label="Models to compare", show_label=False)
                        cmp_run = gr.Button("⚖ Compare", variant="primary", elem_classes="rm-go")
                    with gr.Column(scale=7, min_width=420):
                        with gr.Group(elem_classes="rm-card"):
                            step("3", "Side by side", "click a result to enlarge")
                            cmp_gallery = gr.Gallery(label="Comparison", columns=2, height="auto", show_label=False,
                                                     object_fit="contain", elem_classes="rm-gallery-checker")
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

        # ---------------------------------------------------------------- settings plumbing
        FIELDS = list(S.keys())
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
            d["bg_image"] = d.get("bg_image") or ""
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
                elif f == "bg_image" and (not v or not os.path.isfile(str(v))):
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
            jid = qm.add("images", s.to_dict(), title=f"{m.label}: {Path(img).name}", inputs=[img], front=front,
                         model=m.id)
            msg = ("Started" if front and not qm.running_id else "Queued") + f" · {m.label}"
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
                img.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
            img.save(out)
            return str(out)

        url_btn.click(load_url, inputs=[url], outputs=[inp])
        url.submit(load_url, inputs=[url], outputs=[inp])

        S["model"].change(lambda m: (live.model_card_html(m), model_line(m), model_line(m)), inputs=[S["model"]],
                          outputs=[model_card, batch_model, video_model], show_progress="hidden", queue=False)
        S["resolution_mode"].change(lambda r: gr.update(visible=r == "Custom"), inputs=[S["resolution_mode"]],
                                    outputs=[custom_row], show_progress="hidden", queue=False)

        PREVIEW_FIELDS = ["sensitivity", "threshold", "offset_px", "feather_px", "remove_specks", "refine_radius",
                          "refine_foreground", "fill_holes", "invert", "keep_source_alpha", "bg_color", "bg_image",
                          "bg_blur", "shadow", "shadow_opacity", "crop_to_subject", "crop_padding_pct", "square_canvas"]

        def recompose(single, view_mode, quick, *vals, full: bool = False):
            """Re-apply matte ops + background on the cached matte (no model run)."""
            from ..processing.postprocess import PostSettings, apply_matte_ops, compose, make_preview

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
                    matte = np.asarray(Image.fromarray((matte * 255).astype(np.uint8)).resize(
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
            if view_mode == "Mask":
                out = make_preview(rgb, alpha, "mask")
            elif view_mode == "Overlay":
                out = make_preview(rgb, alpha, "overlay")
            elif view_mode == "Side by side":
                out = make_preview(rgb, alpha, "side_by_side", cutout=compose(rgb, alpha, post, device="cpu"))
            else:
                out = compose(rgb, alpha, post, device="cpu")
            before = single.get("before") or save_preview(Image.fromarray(rgb), "before")
            return (before, save_preview(out if isinstance(out, Image.Image) else Image.fromarray(out), "after")), gr.skip()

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
        def submit_video(front: bool, vid, quick, *vals):
            if not vid:
                raise gr.Error("Upload a video first.")
            s = collect(vals, quick)
            if not s.video_outputs:
                raise gr.Error("Pick at least one output format.")
            presets.save_last_used(s)
            m = catalog.resolve(s.model)
            jid = qm.add("video", s.to_dict(), title=f"Video · {m.label}: {Path(vid).name}", inputs=[vid], front=front,
                         model=m.id)
            if not front:
                gr.Info("Video added to the queue")
            return jid, '<div class="rm-result-meta"><b>⏳ Video queued</b> — progress shows in the bar above.</div>'

        video_run.click(lambda *a: submit_video(True, *a), inputs=[video_in, bg_quick, *COMP],
                        outputs=[st_video_job, video_info], show_progress="hidden")
        video_add.click(lambda *a: submit_video(False, *a), inputs=[video_in, bg_quick, *COMP],
                        outputs=[st_video_job, video_info], show_progress="hidden")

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
        def refresh(single_jid, batch_jid, video_jid, cmp_jid, seen, display_images, current_model):
            seen = dict(seen or {})
            # slider, meta, st_single, batch_gallery, batch_info, video_out, video_files, video_info, cmp_gallery,
            # cmp_info, model_card
            outs = [gr.skip()] * 11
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
                               f'<b>{summ.get("fps_processing", 0)}</b> frames/s · {summ.get("output_dir", "")}</div>')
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
            if finished and current_model:
                try:
                    outs[10] = live.model_card_html(current_model)
                except Exception:
                    pass
            return (*outs, seen)

        live_html.click(refresh, inputs=[st_single_job, st_batch_job, st_video_job, st_compare_job, st_seen,
                                         S["display_images"], S["model"]],
                        outputs=[slider, meta, st_single, batch_gallery, batch_info, video_out, video_files, video_info,
                                 cmp_gallery, cmp_info, model_card, st_seen], show_progress="hidden",
                        concurrency_id="refresh", concurrency_limit=1, trigger_mode="always_last")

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
            return [*settings_updates(s), gr.update(value=quick_from_settings(s)),
                    f'<div class="rm-info">✅ Loaded <b>{name}</b></div>']

        preset_load.click(do_load_preset, inputs=[preset_dd], outputs=[*COMP, bg_quick, preset_status],
                          show_progress="hidden")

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
- **BiRefNet HR / HR Matting**: large photos; Matting keeps soft, semi-transparent edges.
- **BiRefNet Dynamic**: works at each image's own size and aspect ratio.
- **BiRefNet Lite / Lite 2K**: the fastest, ideal for video and thousands of images.
- **Lucida**: glass, camouflage, text and logos, illustrations. **ToonOut**: anime and cartoons.
- Compare any of them on your own image in **Compare Models**.

## Speed and memory
- **INT8 ConvRot** halves model memory and runs on INT8 tensor cores; quality stays practically identical to BF16.
- Choose your card in **Settings → GPU memory** (8 to 32 GB) or leave it on *Auto*.
- Jobs run in a separate GPU worker: **Cancel** stops after the current step, **Force stop** frees all VRAM at once.
- Everything you start goes through the **Queue**: add as many jobs as you like; they survive an app restart.

## Batch and video
- Batch processes uploaded files or a whole folder tree (mirrored output folders, skip already processed).
- Video writes transparent WebM, ProRes 4444 (alpha), green-screen MP4, mask MP4, cutout on an image, or PNG frames, with the original audio.

## Your own models
- Put your own BiRefNet checkpoints (`.safetensors`, `.pth`, `.pt`, `.bin`, for example a fine-tune) in `pretrained_models/custom`, then click **Models → Rescan custom models**.
- They appear in every model list as *Custom: name*. The backbone (Swin-L or Swin-T) is read from the weights; *Auto* precision runs them in FP16, and INT8 ConvRot is made on load.
"""
