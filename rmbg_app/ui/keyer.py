"""Green Screen Keyer tab: CorridorKey with every control it has.

Screen colour, where the hint comes from (colour key, SAM 3.1 subject, the AI matte of the first tab, or the user's
own matte picture / video / folder), hint shaping (preset, erode, dilate, blur), the keyer itself (working size,
despill, despeckle, edge refiner, source texture in solid areas) and the outputs (cut-out, premultiplied, 16-bit
alpha, foreground colour, composite, hint; for videos the Video tab's formats). "Preview frame" keys one picture or
video frame and shows source, hint, alpha and result side by side, so settings can be tuned before a long run.
The Video tab's CorridorKey engine uses the same settings. GPU work: worker/keyer_job.py (pictures, preview) and
worker/video_job.py (videos).
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from .. import presets

from ..settings import (CK_BG_PICTURE_NEEDED, CK_HINTS, CK_OUTPUTS, CORRIDORKEY_SCREENS, VIDEO_OUTPUTS,
                        video_outputs_problem)
from .pickers import folder_field, frame_folders_note, job_folder, open_folder

MEDIA_CHOICES = [("Picture", "image"), ("Video", "video"), ("Folder of pictures", "folder")]
HINT_CHOICES = list(CK_HINTS.items())
OUT_CHOICES = list(CK_OUTPUTS.items())
VID_OUT_CHOICES = [("Transparent WebM (VP9 alpha)", "webm_alpha"), ("ProRes 4444 MOV (alpha, editing)", "prores4444"),
                   ("On the colour below (MP4)", "greenscreen_mp4"), ("Alpha matte MP4", "mask_mp4"),
                   ("On the picture below (MP4)", "cutout_mp4_on_bg_image"), ("PNG sequence (RGBA)", "png_sequence")]
PRESET_CHOICES = [("Automatic", "auto"), ("Soft (the matte as it is)", "soft"),
                  ("Coarse (eroded + blurred)", "coarse"), ("Binary (hard mask)", "binary")]
PREVIEW_SECONDS = 3.0
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
assert set(v for _l, v in VID_OUT_CHOICES) <= set(VIDEO_OUTPUTS.values())


def info_html(text: str, error: bool = False) -> str:
    style = ' style="color:#dc2626"' if error else ""
    return f'<div class="rm-info"{style}>{text}</div>'


def build(S: dict, s0, step) -> SimpleNamespace:
    c = SimpleNamespace()
    hint0 = s0.corridorkey_hint
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=380):
            with gr.Group(elem_classes="rm-card"):
                step("1", "Input", "green or blue screen footage: a picture, a video or a folder")
                c.media = gr.Radio(MEDIA_CHOICES, value="image", show_label=False, elem_classes="rm-seg")
                c.img = gr.Image(type="filepath", sources=["upload", "clipboard"], height=260, label="Picture",
                                 placeholder="Drop a green or blue screen picture\nor click to browse · paste with Ctrl+V")
                c.vid = gr.Video(sources=["upload"], height=260, label="Video", visible=False)
                with gr.Row(visible=False) as c.vrow:
                    c.start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0, step=0.5)
                    c.end = gr.Number(value=0, label="End (s, 0 = to the end)", precision=2, minimum=0, step=0.5)
                c.time = gr.Slider(0, 1, value=0, step=0.04, label="Frame to preview (s)", visible=False)
                with gr.Group(visible=False) as c.frow:
                    c.folder = folder_field("Folder of pictures", placeholder=r"D:\shoot\greenscreen")
                    c.recursive = gr.Checkbox(value=False, label="Include sub-folders")
            with gr.Group(elem_classes="rm-card"):
                step("2", "Screen and hint", "the keyer needs a rough idea of what to keep")
                S["corridorkey_screen"] = gr.Radio(list(CORRIDORKEY_SCREENS.items()), value=s0.corridorkey_screen,
                                                   label="Screen colour")
                S["corridorkey_hint"] = gr.Dropdown(HINT_CHOICES, value=hint0, label="Hint (rough matte)",
                                                    info="CorridorKey turns a rough matte into clean edges, hair and "
                                                         "motion blur with the screen colour removed")
                S["ck_subject_text"] = gr.Textbox(value=s0.ck_subject_text, label="What to keep",
                                                  placeholder="person, guitar", visible=hint0 == "subject",
                                                  info="SAM 3.1 finds every match; separate several with commas")
                S["ck_hint_file"] = gr.Textbox(value=s0.ck_hint_file, label="Hint file or folder",
                                               placeholder=r"D:\shoot\mattes  ·  D:\shoot\matte.mp4  ·  D:\garbage.png",
                                               visible=hint0 == "file",
                                               info="White = keep. A folder holds one matte per picture (same file "
                                                    "names); a video, one per frame; a picture is used for every frame")
                S["ck_tolerance"] = gr.Slider(0.03, 0.30, value=s0.ck_tolerance, step=0.01,
                                              label="Colour key tolerance", visible=hint0 in ("auto", "chroma"),
                                              info="Higher counts more colours as screen (uneven lighting); "
                                                   "lower keeps more of the subject")
                with gr.Accordion("Hint shaping", open=False):
                    S["ck_hint_preset"] = gr.Radio(PRESET_CHOICES, value=s0.ck_hint_preset, label="Preset",
                                                   info="Automatic: Coarse for SAM 3.1 masks, Soft for the others. "
                                                        "Soft suits AI mattes; Coarse suits hard masks and glass")
                    with gr.Row():
                        S["ck_erode_px"] = gr.Slider(0, 64, value=s0.ck_erode_px, step=1, label="Shrink (px)",
                                                     info="0 = preset")
                        S["ck_dilate_px"] = gr.Slider(0, 64, value=s0.ck_dilate_px, step=1, label="Grow (px)")
                        S["ck_blur_px"] = gr.Slider(0, 32, value=s0.ck_blur_px, step=0.5, label="Blur (px)",
                                                    info="0 = preset")
            with gr.Group(elem_classes="rm-card"):
                step("3", "Keyer")
                S["corridorkey_size"] = gr.Slider(1024, 2048, value=s0.corridorkey_size, step=256,
                                                  label="Working size",
                                                  info="2048 = trained size and finest detail; lower for 8-12 GB cards")
                with gr.Row():
                    S["ck_despill"] = gr.Slider(0, 1, value=s0.ck_despill, step=0.05, label="Remove screen spill",
                                                info="Green / blue cast on hair and edges")
                    S["ck_refiner"] = gr.Slider(0, 2, value=s0.ck_refiner, step=0.05, label="Edge refiner",
                                                info="1 = as trained; higher sharpens edge detail")
                with gr.Row():
                    S["ck_despeckle"] = gr.Checkbox(value=s0.ck_despeckle, label="Remove specks",
                                                    info="Small bits of alpha left in the background")
                    S["ck_despeckle_size"] = gr.Slider(0, 5000, value=s0.ck_despeckle_size, step=50,
                                                       label="Speck size (px)")
                S["ck_solid"] = gr.Slider(0, 1, value=s0.ck_solid, step=0.05, label="Keep source texture",
                                          info="Uses the original pixels inside the subject (sharp detail); edges "
                                               "keep the keyer's clean colour")
            with gr.Group(elem_classes="rm-card"):
                step("4", "Save")
                S["ck_outputs"] = gr.CheckboxGroup(OUT_CHOICES, value=s0.ck_outputs, label="Picture outputs")
                S["ck_video_outputs"] = gr.CheckboxGroup(VID_OUT_CHOICES, value=s0.ck_video_outputs,
                                                         label="Video outputs", visible=False)
                with gr.Row():
                    S["ck_bg_color"] = gr.ColorPicker(value=s0.ck_bg_color, label="Background colour")
                    S["ck_bg_image"] = gr.Image(value=s0.ck_bg_image or None, type="filepath", height=110,
                                                label="Background picture (optional)")
                c.vnote = gr.HTML(info_html("Videos use the codec, quality and audio settings of the Video tab's "
                                            "Encoding panel."), padding=False, visible=False)
            with gr.Row():
                c.preview = gr.Button("👁 Preview frame", elem_classes="rm-sec", scale=2, min_width=140)
                c.run = gr.Button("🟩 Key", variant="primary", elem_classes="rm-go", scale=3)
            with gr.Row():
                c.try3 = gr.Button("⏱ Try 3 s", elem_classes="rm-sec", scale=1, min_width=110, visible=False)
                c.add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
        with gr.Column(scale=6, min_width=420):
            with gr.Group(elem_classes="rm-card"):
                step("5", "Result", "Preview frame: source · hint · alpha · result")
                c.out_img = gr.Image(label="Preview / result", interactive=False, height=520, format="png")
                c.out_vid = gr.Video(label="Result", interactive=False, height=420, visible=False, autoplay=True, loop=True)
                c.files = gr.File(label="All outputs", file_count="multiple", interactive=False)
                c.result = gr.HTML(info_html("Add footage, press <b>Preview frame</b> to check the key, adjust, then "
                                             "<b>Key</b>."), padding=False)
                c.open = gr.Button("📂 Open output folder", elem_classes="rm-small", elem_id="rm-keyer-open")
    return c


def _first_picture(folder: str, recursive: bool):
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    return next((str(p) for p in sorted(it) if p.is_file() and p.suffix.lower() in IMG_EXT), None)


def wire(c: SimpleNamespace, S: dict, qm, collect, COMP: list, st_prev, st_run, vinfo):
    hidden = dict(show_progress="hidden")
    # the folder of this tab's last finished job, else its outputs root (<output folder>/keyer)
    c.open.click(lambda jid, d: open_folder(job_folder(qm, jid, d, "keyer")), inputs=[st_run, S["output_dir"]],
                 outputs=None)

    def media_changed(m):
        v, f = m == "video", m == "folder"
        return (gr.update(visible=m == "image"), gr.update(visible=v), gr.update(visible=v), gr.update(visible=v),
                gr.update(visible=f), gr.update(visible=v), gr.update(visible=not v), gr.update(visible=v),
                gr.update(visible=v), gr.update(visible=v))

    c.media.change(media_changed, inputs=[c.media],
                   outputs=[c.img, c.vid, c.vrow, c.time, c.frow, c.try3, S["ck_outputs"], S["ck_video_outputs"],
                            c.out_vid, c.vnote], queue=False, **hidden)

    def hint_changed(h):
        return (gr.update(visible=h == "subject"), gr.update(visible=h == "file"),
                gr.update(visible=h in ("auto", "chroma")))

    S["corridorkey_hint"].change(hint_changed, inputs=[S["corridorkey_hint"]],
                                 outputs=[S["ck_subject_text"], S["ck_hint_file"], S["ck_tolerance"]], queue=False,
                                 **hidden)

    def vid_loaded(vid):
        if not vid:
            return gr.update(maximum=1, value=0), ""
        try:
            info = vinfo(vid)
        except Exception as exc:
            return gr.update(), info_html(f"Could not read this video: {exc}", True)
        dur = float(info.get("duration") or 0)
        meta = f'{info.get("width")}×{info.get("height")} · {float(info.get("fps") or 0):.3g} fps · {dur:.1f} s'
        return gr.update(maximum=max(0.04, round(dur, 2)), value=0), info_html(meta)

    c.vid.change(vid_loaded, inputs=[c.vid], outputs=[c.time, c.result], **hidden)

    def _check_hint(s):
        if s.corridorkey_hint == "subject" and not s.ck_subject_text.strip():
            raise gr.Error("Type what to keep (Screen and hint), or pick another hint.")
        if s.corridorkey_hint == "file":
            f = (s.ck_hint_file or "").strip().strip('"')
            if not f or not os.path.exists(f):
                raise gr.Error("Type the path of the hint picture, video or folder (Screen and hint).")

    def preview(media, img, vid, folder, recursive, t, *vals):
        s = collect(vals)
        _check_hint(s)
        if media == "folder":
            folder = (folder or "").strip().strip('"')
            src = _first_picture(folder, bool(recursive)) if folder and os.path.isdir(folder) else None
            if not src:
                raise gr.Error("Type the path of a folder with pictures first.")
        else:
            src = vid if media == "video" else img
            if not src:
                raise gr.Error("Add a picture first." if media == "image" else "Upload a video first.")
        extra = {"time_s": float(t or 0) if media == "video" else 0.0}
        jid = qm.add("ck_preview", s.to_dict(), title=f"Keyer preview: {Path(src).name}", inputs=[src], front=True,
                     model="corridorkey", extra=extra)
        return jid, info_html("👁 Keying one frame… (the first time it loads the keyer)")

    c.preview.click(preview, inputs=[c.media, c.img, c.vid, c.folder, c.recursive, c.time, *COMP],
                    outputs=[st_prev, c.result], **hidden)

    def submit(front: bool, try3: bool, media, img, vid, folder, recursive, t0, t1, *vals):
        s = collect(vals)
        _check_hint(s)
        presets.save_last_used(s)  # the tab's settings come back after a restart
        if media == "video":
            if not vid:
                raise gr.Error("Upload a video first.")
            if not s.ck_video_outputs:
                raise gr.Error("Tick at least one video output (Save).")
            problem = video_outputs_problem(s.ck_video_outputs, s.ck_bg_image, CK_BG_PICTURE_NEEDED)
            if problem:
                raise gr.Error(problem)
            t0, t1 = float(t0 or 0), float(t1 or 0)
            if t1 and t1 <= t0:
                raise gr.Error("The end time must be after the start time (0 = to the end).")
            if try3:
                t1 = t0 + PREVIEW_SECONDS if not t1 else min(t1, t0 + PREVIEW_SECONDS)
            sub = "text" if s.corridorkey_hint == "subject" else "all"
            d = s.to_dict()
            d.update(video_engine="corridorkey", video_subject=sub, video_subject_text=s.ck_subject_text.strip(),
                     video_outputs=list(s.ck_video_outputs), video_bg_color=s.ck_bg_color,
                     bg_image=s.ck_bg_image or "")
            extra = {"start_s": t0, "end_s": t1, "preview": try3,
                     "subject": {"mode": sub, "text": s.ck_subject_text.strip(), "frame_index": 0, "points": [],
                                 "labels": [], "keep": None}}
            title = f"{'Try 3 s · ' if try3 else ''}Keyer: {Path(vid).name}"
            jid = qm.add("video", d, title=title, inputs=[vid], front=front, model="corridorkey", extra=extra)
        else:
            if not s.ck_outputs:
                raise gr.Error("Tick at least one picture output (Save).")
            if media == "folder":
                folder = (folder or "").strip().strip('"')
                if not folder or not os.path.isdir(folder):
                    raise gr.Error("Type the path of an existing folder of pictures.")
                jid = qm.add("ck_run", s.to_dict(), title=f"Keyer · {Path(folder).name}/", inputs=[],
                             input_dir=folder, front=front, model="corridorkey", extra={"recursive": bool(recursive)})
            else:
                if not img:
                    raise gr.Error("Add a picture first.")
                jid = qm.add("ck_run", s.to_dict(), title=f"Keyer: {Path(img).name}", inputs=[img], front=front,
                             model="corridorkey", extra={})
        if not front:
            gr.Info("Added to the queue")
        return jid, '<div class="rm-result-meta"><b>⏳ Queued</b> — progress shows in the bar above.</div>'

    RUN_IN = [c.media, c.img, c.vid, c.folder, c.recursive, c.start, c.end, *COMP]
    c.run.click(lambda *a: submit(True, False, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)
    c.try3.click(lambda *a: submit(True, True, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)
    c.add.click(lambda *a: submit(False, False, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)


# ------------------------------------------------------------------------------------------------ refresh
def _fail(j: dict):
    if j["status"] == "error":
        return info_html(f"<b>Failed:</b> {j['error']}", True)
    if j["status"] == "cancelled":
        return info_html("Cancelled.")
    return None


def refresh_preview(j: dict):
    """-> (image, info) for a ck_preview job."""
    bad = _fail(j)
    if bad:
        return gr.skip(), bad
    items = j.get("items") or []
    if not items:
        return gr.skip(), gr.skip()
    it = items[-1]
    p = (it.get("outputs") or {}).get("preview")
    cov = float(it.get("coverage") or 0)
    msg = (f'✅ <b>{it.get("screen", "")}</b> screen · subject covers <b>{100 * cov:.0f} %</b> of the frame · '
           f'{it.get("seconds", 0)} s. Too much kept: lower the tolerance or shrink the hint; holes: raise Grow or '
           'try another hint.')
    return (p if p and os.path.exists(p) else gr.skip()), info_html(msg)


def refresh_run(j: dict):
    """-> (image, video, files, info) for a ck_run job or a keyer video job."""
    items = j.get("items") or []
    paths = []
    for it in items:
        for p in (it.get("outputs") or {}).values():
            if p and os.path.isfile(str(p)) and p not in paths:
                paths.append(p)
    pics = [p for p in paths if str(p).lower().endswith((".png", ".jpg", ".webp"))]
    show = next((p for p in reversed(pics) if "_composite" in Path(p).stem or "_keyed" in Path(p).stem), None)
    show = show or (pics[-1] if pics else None)
    vids = [p for p in paths if str(p).lower().endswith((".mp4", ".webm", ".mov"))]
    vid = next((p for p in vids if p.lower().endswith(".mp4") and "mask" not in Path(p).stem.lower()), None)
    vid = vid or (vids[0] if vids else None)
    summ = j.get("summary") or {}
    bad = _fail(j)
    if bad:
        info = bad
    elif j["status"] == "done":
        if "frames" in summ:
            info = (f'<div class="rm-result-meta">✅ <b>{summ.get("frames", 0)}</b> frames at '
                    f'<b>{summ.get("fps_processing", 0)}</b> frames/s · {summ.get("output_dir", "")}'
                    f'{frame_folders_note(items)}</div>')
        else:
            extra = f' · <b>{summ["failed"]}</b> failed (see the log)' if summ.get("failed") else ""
            info = (f'<div class="rm-result-meta">✅ <b>{summ.get("pictures", 0)}</b> picture(s){extra} · '
                    f'{summ.get("output_dir", "")}</div>')
    else:
        info = f'<div class="rm-result-meta"><b>{len(items)}</b> done · {j.get("msg", "")}</div>'
    return (show if show else gr.skip(), vid if vid else gr.skip(), paths[-200:] or gr.skip(), info)
