"""Object Studio tab (SAM 3.1): find, follow and use any objects (not only background removal).

Text concepts (each its own class), include / exclude clicks, boxes, an example box ("find more like this"),
several click objects; numbered preview with tick boxes; effects (highlight, cut out, blur / pixelate for privacy,
background blur, colour splash, spotlight, silhouettes, new background); exports (per-object masks and cut-outs,
ID maps, JSON, COCO, YOLO, counts CSV) for a picture, a folder of pictures or a video. GPU work runs in the worker
(worker/studio_job.py); this module only builds the tab and turns clicks into prompts.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import numpy as np
from PIL import Image

from .. import presets
from ..processing import sam_fx as fx
from . import subject as subj
from .pickers import folder_field, frame_folders_note, job_folder, open_folder

MEDIA_CHOICES = [("Picture", "image"), ("Video", "video"), ("Folder of pictures", "folder")]
TOOLS = ["✚ Include", "✖ Exclude", "▭ Box", "★ Example box"]
EFFECT_CHOICES = [(v, k) for k, v in fx.EFFECTS.items()]
EXPORT_CHOICES = [(v, k) for k, v in fx.EXPORTS.items()]
HL_CHOICES = [(v, k) for k, v in fx.HL_ITEMS.items()]
MATTE_CHOICES = [("SAM 3.1 masks (fast)", "sam"), ("Matting Anything 2 soft edges", "mam2")]
EMPTY = {"frame": 0, "scale": 1.0, "base": None, "objects": [], "cur": {"points": [], "labels": [], "box": None},
         "corner": None, "corner_for": None, "exemplar": None, "keep": None}
PREVIEW_SECONDS = 3.0


def _empty(**kw) -> dict:
    d = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in EMPTY.items()}
    d["cur"] = {"points": [], "labels": [], "box": None}
    d.update(kw)
    return d


def info_html(text: str, error: bool = False) -> str:
    style = ' style="color:#dc2626"' if error else ""
    return f'<div class="rm-info"{style}>{text}</div>'


def strength_update(effect: str):
    lab = fx.STRENGTH_EFFECTS.get(effect)
    return gr.update(visible=lab is not None, label=lab or "Strength")


def build(S: dict, s0, step) -> SimpleNamespace:
    c = SimpleNamespace()
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=380):
            with gr.Group(elem_classes="rm-card"):
                step("1", "Input", "a picture, a video or a folder of pictures")
                c.media = gr.Radio(MEDIA_CHOICES, value="image", show_label=False, elem_classes="rm-seg")
                c.img = gr.Image(type="filepath", sources=["upload", "clipboard"], height=280, label="Picture",
                                 placeholder="Drop a picture here\nor click to browse · paste with Ctrl+V")
                c.vid = gr.Video(sources=["upload"], height=280, label="Video", visible=False)
                with gr.Row(visible=False) as c.vrow:
                    c.start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0, step=0.5)
                    c.end = gr.Number(value=0, label="End (s, 0 = to the end)", precision=2, minimum=0, step=0.5)
                with gr.Group(visible=False) as c.frow:
                    c.folder = folder_field("Folder of pictures", placeholder=r"D:\photos\dataset")
                    c.recursive = gr.Checkbox(value=False, label="Include sub-folders")
            with gr.Group(elem_classes="rm-card"):
                step("2", "What to find", "concepts, clicks or boxes")
                S["sam_concepts"] = gr.Textbox(value=s0.sam_concepts, label="Concepts",
                                               placeholder="person, dog, red car, helmet, license plate",
                                               info="Separate with commas: each concept is its own class and every "
                                                    "match is found")
                c.time = gr.Slider(0, 1, value=0, step=0.04, label="Frame to work on (s)", visible=False)
                c.pick = gr.Image(label="Click objects · Box: click two corners · Example box: find more like it",
                                  type="filepath", interactive=False, height=360, elem_classes="rm-pick")
                c.tool = gr.Radio(TOOLS, value=TOOLS[0], show_label=False, elem_classes="rm-seg")
                with gr.Row():
                    c.next_obj = gr.Button("➕ Next object", elem_classes="rm-small", min_width=120)
                    c.find = gr.Button("🔍 Find", elem_classes="rm-small", min_width=100)
                    c.clear = gr.Button("✕ Clear", elem_classes="rm-small", min_width=90)
                c.keep = gr.CheckboxGroup([], value=[], label="Keep these (numbers on the picture)", visible=False)
                c.info = gr.HTML(info_html("Type concepts and press <b>Find</b>, or click an object. Clicks on one "
                                           "object: <b>Include</b> parts, <b>Exclude</b> parts; <b>Next object</b> "
                                           "starts another one."), padding=False)
                with gr.Accordion("⚙ Detection settings", open=False):
                    with gr.Row():
                        S["sam_score"] = gr.Slider(0.05, 0.95, value=s0.sam_score, step=0.05, label="Confidence",
                                                   info="Lower finds more, higher only sure matches")
                        S["sam_max_objects"] = gr.Slider(1, 64, value=s0.sam_max_objects, step=1, label="Max objects")
                    with gr.Row():
                        S["sam_min_area"] = gr.Slider(0, 10, value=s0.sam_min_area, step=0.1,
                                                      label="Ignore objects smaller than (% of the frame)")
                        S["sam_non_overlap"] = gr.Checkbox(value=s0.sam_non_overlap, label="One object per pixel")
                    with gr.Row():
                        S["sam_detect_every"] = gr.Slider(0, 30, value=s0.sam_detect_every, step=1,
                                                          label="Video: look for new objects every N frames",
                                                          info="0 = follow only the objects found on the picked frame")
                        S["sam_new_threshold"] = gr.Slider(0.3, 0.95, value=s0.sam_new_threshold, step=0.05,
                                                           label="Confidence for new objects")
            with gr.Group(elem_classes="rm-card"):
                step("3", "Effect")
                S["sam_effect"] = gr.Dropdown(EFFECT_CHOICES, value=s0.sam_effect, label="Effect")
                S["sam_strength"] = gr.Slider(1, 100, value=s0.sam_strength, step=1,
                                              label=fx.STRENGTH_EFFECTS.get(s0.sam_effect, "Strength"),
                                              visible=s0.sam_effect in fx.STRENGTH_EFFECTS)
                with gr.Row():
                    S["sam_color"] = gr.ColorPicker(value=s0.sam_color, label="Colour",
                                                    visible=s0.sam_effect in fx.COLOR_EFFECTS)
                    S["sam_bg_image"] = gr.Image(value=s0.sam_bg_image or None, type="filepath", height=110,
                                                 label="Background picture (optional)",
                                                 visible=s0.sam_effect == "replace_bg")
                with gr.Row(visible=s0.sam_effect == "highlight") as c.hl_row:
                    S["sam_hl_items"] = gr.CheckboxGroup(HL_CHOICES, value=s0.sam_hl_items, label="Show")
                    S["sam_hl_opacity"] = gr.Slider(0, 1, value=s0.sam_hl_opacity, step=0.05, label="Colour strength")
                S["sam_matte"] = gr.Radio(MATTE_CHOICES, value=s0.sam_matte, label="Edges",
                                          info="Matting Anything 2 turns each object's mask into a soft matte: hair, "
                                               "fur, motion blur, glass (slower, more VRAM)")
                with gr.Row():
                    S["sam_grow_px"] = gr.Slider(-32, 32, value=s0.sam_grow_px, step=1, label="Grow / shrink (px)")
                    S["sam_feather_px"] = gr.Slider(0, 32, value=s0.sam_feather_px, step=1, label="Soft edges (px)")
            with gr.Group(elem_classes="rm-card"):
                step("4", "Save", "pictures, videos and data files")
                S["sam_exports"] = gr.CheckboxGroup(EXPORT_CHOICES, value=s0.sam_exports, label="Outputs")
                gr.HTML(info_html("Videos use the codec, quality and audio settings of the Video tab's Encoding "
                                  "panel. COCO / YOLO / JSON from a folder make one labelled dataset."), padding=False)
            with gr.Row():
                c.run = gr.Button("🎯 Run", variant="primary", elem_classes="rm-go", scale=3)
                c.try3 = gr.Button("⏱ Try 3 s", elem_classes="rm-sec", scale=1, min_width=110, visible=False)
                c.add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=130)
        with gr.Column(scale=6, min_width=420):
            with gr.Group(elem_classes="rm-card"):
                step("5", "Result")
                c.out_img = gr.Image(label="Result", interactive=False, height=480, format="png")
                c.out_vid = gr.Video(label="Result", interactive=False, height=420, visible=False, autoplay=True, loop=True)
                c.files = gr.File(label="All outputs", file_count="multiple", interactive=False)
                c.result = gr.HTML(padding=False)
                c.open = gr.Button("📂 Open output folder", elem_classes="rm-small", elem_id="rm-studio-open")
    c.st = gr.State(_empty())
    return c


# ------------------------------------------------------------------------------------------------ pick image
def _base_frame(media: str, img, vid, frame: int):
    """(display RGB, scale source px per display px)."""
    if media == "video":
        return subj.display_frame(vid, frame)
    with Image.open(img) as im:
        rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    s = min(1.0, subj.DISPLAY_SIDE / max(h, w))
    if s < 1.0:
        rgb = np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.BILINEAR))
    return rgb, 1.0 / s


def _load_base(media, img, vid, frame: int = 0) -> dict:
    rgb, scale = _base_frame(media, img, vid, frame)
    base = subj.save_pick(Image.fromarray(rgb), "studio_base")
    return _empty(frame=frame, scale=scale, base=base)


def objects_of(st: dict) -> list:
    objs = [dict(o) for o in st.get("objects") or []]
    cur = st.get("cur") or {}
    if cur.get("points") or cur.get("box"):
        objs.append(dict(cur))
    return objs


def redraw(st: dict):
    from ..worker.studio_job import draw_box

    if not st.get("base") or not os.path.exists(st["base"]):
        return None
    with Image.open(st["base"]) as im:
        frame = np.asarray(im.convert("RGB"))
    to_disp = 1.0 / float(st.get("scale") or 1.0)
    pts, labs = [], []
    for o in objects_of(st):
        pts += o.get("points") or []
        labs += o.get("labels") or []
    img = subj.draw_points(frame, pts, labs, to_display=to_disp) if pts else Image.fromarray(frame)
    for o in objects_of(st):
        if o.get("box"):
            img = draw_box(img, o["box"], to_disp)
    if st.get("exemplar"):
        img = draw_box(img, st["exemplar"], to_disp, dashed=True)
    if st.get("corner"):
        x, y = st["corner"]
        img = subj.draw_points(np.asarray(img), [[x, y]], [1], to_display=to_disp)
    return subj.save_pick(img, "studio_clicks")


def prompt_extra(st: dict, concepts_text: str, media: str) -> dict:
    return {"media": media, "frame_index": int(st.get("frame") or 0), "concepts": fx.parse_concepts(concepts_text),
            "objects": objects_of(st), "exemplar": st.get("exemplar"), "keep": st.get("keep")}


# ------------------------------------------------------------------------------------------------ events
def wire(c: SimpleNamespace, S: dict, qm, collect, COMP: list, st_find, st_run, vinfo):
    hidden = dict(show_progress="hidden")
    # the folder of this tab's last finished job, else its outputs root (<output folder>/sam3)
    c.open.click(lambda jid, d: open_folder(job_folder(qm, jid, d, "sam3")), inputs=[st_run, S["output_dir"]],
                 outputs=None)
    reset_keep = (gr.update(choices=[], value=[], visible=False),)

    def media_changed(m):
        v, f = m == "video", m == "folder"
        return (gr.update(visible=m == "image"), gr.update(visible=v), gr.update(visible=v), gr.update(visible=f),
                gr.update(visible=v), gr.update(visible=not f), gr.update(visible=not f), gr.update(visible=not f),
                gr.update(visible=v), gr.update(visible=not v), gr.update(visible=v))

    c.media.change(media_changed, inputs=[c.media],
                   outputs=[c.img, c.vid, c.vrow, c.frow, c.time, c.pick, c.tool, c.next_obj, c.try3, c.out_img,
                            c.out_vid], queue=False, **hidden)

    def img_loaded(img):
        if not img:
            return None, _empty(), *reset_keep, ""
        st = _load_base("image", img, None)
        return st["base"], st, *reset_keep, ""

    c.img.change(img_loaded, inputs=[c.img], outputs=[c.pick, c.st, c.keep, c.info], **hidden)

    def vid_loaded(vid):
        if not vid:
            return None, _empty(), gr.update(maximum=1, value=0), *reset_keep, ""
        try:
            info = vinfo(vid)
            dur = float(info.get("duration") or 0)
            st = _load_base("video", None, vid, 0)
        except Exception as exc:
            return None, _empty(), gr.update(), *reset_keep, info_html(f"Could not read this video: {exc}", True)
        meta = (f'{info.get("width")}×{info.get("height")} · {float(info.get("fps") or 0):.3g} fps · {dur:.1f} s')
        return st["base"], st, gr.update(maximum=max(0.04, round(dur, 2)), value=0), *reset_keep, info_html(meta)

    c.vid.change(vid_loaded, inputs=[c.vid], outputs=[c.pick, c.st, c.time, c.keep, c.info], **hidden)

    def time_changed(vid, t):
        if not vid:
            return gr.skip(), gr.skip(), gr.skip()
        st = _load_base("video", None, vid, subj.frame_index(vinfo(vid), float(t or 0)))
        return st["base"], st, *reset_keep

    c.time.release(time_changed, inputs=[c.vid, c.time], outputs=[c.pick, c.st, c.keep], trigger_mode="always_last",
                   **hidden)

    def clicked(st, tool, evt: gr.SelectData):
        if not st or not st.get("base"):
            return gr.skip(), gr.skip(), gr.skip()
        st = dict(st)
        sc = float(st.get("scale") or 1.0)
        x, y = round(evt.index[0] * sc, 1), round(evt.index[1] * sc, 1)
        cur = dict(st.get("cur") or {"points": [], "labels": [], "box": None})
        if tool.startswith("✚") or tool.startswith("✖"):
            cur["points"] = list(cur.get("points") or []) + [[x, y]]
            cur["labels"] = list(cur.get("labels") or []) + [1 if tool.startswith("✚") else 0]
            st["corner"] = None
        else:
            target = "exemplar" if tool.startswith("★") else "box"
            if st.get("corner") and st.get("corner_for") == target:
                x0, y0 = st["corner"]
                box = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
                if target == "exemplar":
                    st["exemplar"] = box
                else:
                    cur["box"] = box
                st["corner"], st["corner_for"] = None, None
            else:
                st["corner"], st["corner_for"] = [x, y], target
        st["cur"] = cur
        st["keep"] = None
        return redraw(st), st, *reset_keep

    # every click counts, in order (the default "once" drops a click made while the previous one is drawing)
    c.pick.select(clicked, inputs=[c.st, c.tool], outputs=[c.pick, c.st, c.keep], trigger_mode="multiple",
                  concurrency_id="studio_click", concurrency_limit=1, **hidden)

    def next_object(st):
        st = dict(st or _empty())
        cur = st.get("cur") or {}
        if not (cur.get("points") or cur.get("box")):
            return gr.skip(), st, info_html("Click the current object first, then start the next one.")
        st["objects"] = list(st.get("objects") or []) + [dict(cur)]
        st["cur"] = {"points": [], "labels": [], "box": None}
        st["keep"] = None
        return redraw(st), st, info_html(f"Object {len(st['objects'])} saved · click the next object.")

    c.next_obj.click(next_object, inputs=[c.st], outputs=[c.pick, c.st, c.info], **hidden)

    def cleared(st):
        st = dict(st or _empty())
        st.update(objects=[], cur={"points": [], "labels": [], "box": None}, corner=None, corner_for=None,
                  exemplar=None, keep=None)
        return redraw(st), st, *reset_keep, ""

    c.clear.click(cleared, inputs=[c.st], outputs=[c.pick, c.st, c.keep, c.info], **hidden)

    def keep_changed(keep, st):
        st = dict(st or _empty())
        st["keep"] = [int(k) for k in (keep or [])]
        return st

    c.keep.change(keep_changed, inputs=[c.keep, c.st], outputs=[c.st], queue=False, **hidden)

    def prompts_edited(st):
        st = dict(st or _empty())
        st["keep"] = None
        return st, *reset_keep

    for comp in (S["sam_concepts"], S["sam_score"], S["sam_min_area"], S["sam_max_objects"]):
        comp.input(prompts_edited, inputs=[c.st], outputs=[c.st, c.keep], queue=False, **hidden)

    def effect_changed(e):
        return (strength_update(e), gr.update(visible=e in fx.COLOR_EFFECTS), gr.update(visible=e == "replace_bg"),
                gr.update(visible=e == "highlight"))

    S["sam_effect"].change(effect_changed, inputs=[S["sam_effect"]],
                           outputs=[S["sam_strength"], S["sam_color"], S["sam_bg_image"], c.hl_row], queue=False,
                           **hidden)

    def _source(media, img, vid):
        src = vid if media == "video" else img
        if not src:
            raise gr.Error("Add a picture first." if media == "image" else "Upload a video first.")
        return src

    def find(media, img, vid, st, concepts, *vals):
        if media == "folder":
            raise gr.Error("Find works on one picture or video frame: switch to Picture, try the concepts, then run "
                           "them on the folder.")
        src = _source(media, img, vid)
        extra = prompt_extra(st or _empty(), concepts, media)
        extra["keep"] = None
        if not (extra["concepts"] or extra["objects"] or extra["exemplar"]):
            raise gr.Error("Type concepts (for example: person, dog) or click an object first.")
        s = collect(vals)
        jid = qm.add("sam_find", s.to_dict(), title=f"SAM 3.1 find: {Path(src).name}", inputs=[src], front=True,
                     model="sam3", extra=extra)
        return jid, info_html("🔍 Finding objects with SAM 3.1… (the first time it loads the model)")

    c.find.click(find, inputs=[c.media, c.img, c.vid, c.st, S["sam_concepts"], *COMP], outputs=[st_find, c.info],
                 **hidden)

    def submit(front: bool, preview: bool, media, img, vid, folder, recursive, t0, t1, st, concepts, *vals):
        s = collect(vals)
        if not s.sam_exports:
            raise gr.Error("Tick at least one output (step 4).")
        presets.save_last_used(s)  # the tab's settings come back after a restart
        extra = prompt_extra(st or _empty(), concepts, media)
        if media == "folder":
            folder = (folder or "").strip().strip('"')
            if not folder or not os.path.isdir(folder):
                raise gr.Error("Type the path of an existing folder of pictures.")
            if not extra["concepts"]:
                raise gr.Error("A folder needs concepts (for example: person, car): clicks belong to one picture.")
            extra.update(objects=[], exemplar=None, keep=None, recursive=bool(recursive))
            title, inputs, input_dir = f"SAM 3.1 · {Path(folder).name}/", [], folder
        else:
            src = _source(media, img, vid)
            if not (extra["concepts"] or extra["objects"] or extra["exemplar"]):
                raise gr.Error("Type concepts or click an object first (step 2).")
            title, inputs, input_dir = f"SAM 3.1 · {fx.EFFECTS.get(s.sam_effect, '')}: {Path(src).name}", [src], ""
        if media == "video":
            t0, t1 = float(t0 or 0), float(t1 or 0)
            if t1 and t1 <= t0:
                raise gr.Error("The end time must be after the start time (0 = to the end).")
            extra.update(start_s=t0, end_s=t1, preview=preview)
            if preview:
                title = "Try 3 s · " + title
        jid = qm.add("sam_run", s.to_dict(), title=title, inputs=inputs, input_dir=input_dir, front=front,
                     model="sam3", extra=extra)
        if not front:
            gr.Info("Added to the queue")
        return jid, '<div class="rm-result-meta"><b>⏳ Queued</b> — progress shows in the bar above.</div>'

    RUN_IN = [c.media, c.img, c.vid, c.folder, c.recursive, c.start, c.end, c.st, S["sam_concepts"], *COMP]
    c.run.click(lambda *a: submit(True, False, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)
    c.try3.click(lambda *a: submit(True, True, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)
    c.add.click(lambda *a: submit(False, False, *a), inputs=RUN_IN, outputs=[st_run, c.result], **hidden)


# ------------------------------------------------------------------------------------------------ refresh
def refresh_find(j: dict):
    """-> (pick image, keep checkbox, info) updates for a finished / progressing sam_find job."""
    if j["status"] == "error":
        return gr.skip(), gr.skip(), info_html(f"<b>Failed:</b> {j['error']}", True)
    if j["status"] == "cancelled":
        return gr.skip(), gr.skip(), info_html("Cancelled.")
    if not j.get("items"):
        return gr.skip(), gr.skip(), gr.skip()
    it = j["items"][-1]
    ov = (it.get("outputs") or {}).get("overlay")
    cands = it.get("candidates") or []
    img = ov if ov and os.path.exists(ov) else gr.skip()
    if not cands:
        return img, gr.update(choices=[], value=[], visible=False), info_html(
            "Nothing found: try other words, a lower confidence (Detection settings), another frame or clicks.", True)
    choices = [(f'{c_["obj_id"]} · {c_.get("label", "")} · {100 * c_.get("score", 0):.0f} %', str(c_["obj_id"]))
               for c_ in cands]
    counts = {}
    for c_ in cands:
        counts[c_.get("label", "object")] = counts.get(c_.get("label", "object"), 0) + 1
    summary = ", ".join(f"<b>{n}</b> {lab}" for lab, n in counts.items())
    return img, gr.update(choices=choices, value=[v for _l, v in choices], visible=True), info_html(
        f"✅ Found {summary} · untick numbers you do not want, then pick the effect and press Run.")


def refresh_run(j: dict):
    """-> (result image, result video, files, info) updates for a sam_run job."""
    items = j.get("items") or []
    paths = []
    for it in items:
        for p in (it.get("outputs") or {}).values():
            if p and os.path.isfile(str(p)) and p not in paths:
                paths.append(p)
    pics = [p for p in paths if str(p).lower().endswith((".png", ".jpg", ".webp"))]
    eff = next((p for it in reversed(items) for k, p in (it.get("outputs") or {}).items()
                if k == "effect" and p and os.path.isfile(p)), None)
    vid = next((p for it in items for k, p in (it.get("outputs") or {}).items()
                if k.startswith("effect_") and p and os.path.isfile(p)), None)
    img_out = eff or (pics[0] if pics else None)
    summ = j.get("summary") or {}
    if j["status"] == "done":
        if "frames" in summ:
            info = (f'<div class="rm-result-meta">✅ <b>{summ.get("frames", 0)}</b> frames · <b>{summ.get("objects", 0)}'
                    f'</b> objects ({", ".join(summ.get("labels") or []) or "-"}) at <b>{summ.get("fps_processing", 0)}'
                    f'</b> frames/s · {summ.get("output_dir", "")}{frame_folders_note(items)}</div>')
        else:
            info = (f'<div class="rm-result-meta">✅ <b>{summ.get("pictures", 0)}</b> picture(s) · '
                    f'<b>{summ.get("objects", 0)}</b> objects · {summ.get("output_dir", "")}</div>')
    elif j["status"] == "error":
        info = f'<div class="rm-result-meta" style="color:#dc2626"><b>Failed:</b> {j["error"]}</div>'
    elif j["status"] == "cancelled":
        info = '<div class="rm-result-meta"><b>Cancelled.</b></div>'
    else:
        info = f'<div class="rm-result-meta"><b>{len(items)}</b> done · {j.get("msg", "")}</div>'
    return (img_out if img_out else gr.skip(), vid if vid else gr.skip(), paths[-200:] or gr.skip(), info)
