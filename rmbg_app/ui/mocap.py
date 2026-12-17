"""Motion Capture tab: a video of people -> skeleton animation (SOMA 77 joints: body and fingers) for Blender, Maya,
Unity and Unreal, with an animated 3D view in the browser.

Who to capture is found and followed by SAM 3.1 (a text such as "person" or "the man on the left"; the N largest
matches get one animation each). The engine (GEM-X or FlowHMR) reconstructs world motion for a fixed camera; then optional
smoothing, the feet put on the floor and the frame rate of the exports. Outputs: FBX (Blender / Maya / Unity), BVH,
Unreal Engine 5 Manny / Quinn FBX (retargeted to the stock mannequin), an animated GLB (shown here in 3D), a preview
video (skeleton and body over the source, beside a 3D side view) and the motion data (.npz). GPU work:
worker/mocap_job.py; exporters: rmbg_app/mocap.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from .. import presets
from .pickers import job_folder, open_folder

ENGINE_CHOICES = [("GEM-X · body + fingers, fixed camera", "gemx"),
                  ("FlowHMR · body + fingers, fixed camera", "flowhmr")]
SMOOTHING_CHOICES = [("Off", "off"), ("Weak", "weak"), ("Normal", "normal"), ("Strong", "strong")]
FLOOR_CHOICES = [("Feet on the floor", "auto"), ("As estimated", "off")]
REST_CHOICES = [("SOMA bind pose", "native"), ("T-pose", "t"), ("A-pose", "a")]
FPS_CHOICES = [("24", 24.0), ("25", 25.0), ("30 (captured)", 30.0), ("50", 50.0), ("60", 60.0)]
OUT_CHOICES = [("FBX · Blender / Maya / Unity", "fbx"), ("BVH", "bvh"), ("Unreal Engine 5 · Manny", "ue5_manny"),
               ("Unreal Engine 5 · Quinn", "ue5_quinn"), ("Animated GLB (3D view)", "glb"),
               ("Face expressions · ARKit 52 (Live Link CSV)", "face_csv"), ("Preview video", "preview"),
               ("Motion data (.npz)", "npz")]
STRENGTH_CHOICES = [("Weak", "weak"), ("Normal", "normal"), ("Strong", "strong")]
PREVIEW_CHOICES = [("Overlay | 3D side view", "side_by_side"), ("Overlay only", "overlay")]
PREVIEW_SECONDS = 3.0
DEFAULT_VIEW = (None, 75, 4.0)
# The 3D viewer's Undo button (camera reset): Gradio keeps it disabled on an output Model3D (it only arms it after an
# upload), and its reset would go to Babylon's default framing, not to the run's start view. Arm it, take its click
# and let the server set the start view again (refresh_run's camera_position).
VIEW_RESET_JS = r"""
const SEL = '#rm-mc-3d button[aria-label="Undo"]';
const arm = () => { const b = document.querySelector(SEL); if (b && b.disabled) { b.disabled = false; b.removeAttribute('disabled'); } };
new MutationObserver(arm).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['disabled'] });
window.addEventListener('click', (e) => {
  if (!(e.target instanceof Element) || !e.target.closest(SEL)) return;
  e.preventDefault(); e.stopImmediatePropagation();
  trigger('click');
}, true);
arm();
"""
MIN_SECONDS = 1.0  # the engine needs a few frames of motion


def info_html(text: str, error: bool = False) -> str:
    style = ' style="color:#dc2626"' if error else ""
    return f'<div class="rm-info"{style}>{text}</div>'


def build(S: dict, s0, step) -> SimpleNamespace:
    c = SimpleNamespace()
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=380):
            with gr.Group(elem_classes="rm-card"):
                step("1", "Video", "a fixed camera works best · up to 60 s")
                c.vid = gr.Video(sources=["upload"], height=260, label="Video")
                c.meta = gr.HTML(info_html("Upload a clip: its length, size and frame rate show here."), padding=False)
                with gr.Row():
                    c.start = gr.Number(value=0, label="Start (s)", precision=2, minimum=0, step=0.5)
                    c.end = gr.Number(value=0, label="End (s, 0 = to the end)", precision=2, minimum=0, step=0.5)
            with gr.Group(elem_classes="rm-card"):
                step("2", "Who", "SAM 3.1 finds and follows them")
                S["mc_people_text"] = gr.Textbox(value=s0.mc_people_text, label="Who to capture",
                                                 placeholder="person · the man on the left · the dancer",
                                                 info="Describe the person; every match is followed through the clip")
                S["mc_max_people"] = gr.Slider(1, 4, value=s0.mc_max_people, step=1, label="People",
                                               info="The largest N matches, one animation each")
            with gr.Group(elem_classes="rm-card"):
                step("3", "Motion")
                S["mc_engine"] = gr.Radio(ENGINE_CHOICES, value=s0.mc_engine, label="Engine",
                                          info="Two different models: try the other one when a pose comes out wrong")
                S["mc_smoothing"] = gr.Radio(SMOOTHING_CHOICES, value=s0.mc_smoothing, label="Smoothing",
                                             info="Removes jitter; Strong also softens fast moves")
                with gr.Row():
                    S["mc_finger_smoothing"] = gr.Checkbox(value=s0.mc_finger_smoothing, label="Smooth fingers")
                    S["mc_origin"] = gr.Checkbox(value=s0.mc_origin, label="Start at the origin",
                                                 info="Moves the first position to x = z = 0")
                with gr.Row():
                    S["mc_floor"] = gr.Radio(FLOOR_CHOICES, value=s0.mc_floor, label="Height")
                    S["mc_fps"] = gr.Dropdown(FPS_CHOICES, value=float(s0.mc_fps), label="Frame rate of the exports")
                with gr.Accordion("Contact cleanup · feet and hands", open=False):
                    with gr.Row():
                        S["mc_foot_lock"] = gr.Checkbox(value=s0.mc_foot_lock, label="Foot lock",
                                                        info="Planted feet stay put: no sliding or floating")
                        S["mc_hand_lock"] = gr.Checkbox(value=s0.mc_hand_lock, label="Palm lock",
                                                        info="Hands on the floor stay put (crawls, push-ups)")
                    with gr.Row():
                        S["mc_stay_in_place"] = gr.Checkbox(value=s0.mc_stay_in_place, label="No drift",
                                                            info="Removes sideways creep while a foot is planted")
                        S["mc_flat_ground"] = gr.Checkbox(value=s0.mc_flat_ground, label="Flat floor",
                                                          info="Off for stairs and steps: each stance keeps its "
                                                               "own height")
                    with gr.Row():
                        S["mc_lock_strength"] = gr.Radio(STRENGTH_CHOICES, value=s0.mc_lock_strength,
                                                         label="Lock strength")
                        S["mc_hip_cm"] = gr.Slider(-25, 25, value=s0.mc_hip_cm, step=1, label="Hip height (cm)",
                                                   info="Hips up or down while a foot is planted (up only as far "
                                                        "as the legs reach)")
            with gr.Group(elem_classes="rm-card"):
                step("4", "Save")
                S["mc_outputs"] = gr.CheckboxGroup(OUT_CHOICES, value=s0.mc_outputs, label="Outputs")
                with gr.Row():
                    S["mc_rest_pose"] = gr.Radio(REST_CHOICES, value=s0.mc_rest_pose, label="FBX rest pose")
                    S["mc_rest_frame"] = gr.Checkbox(value=s0.mc_rest_frame, label="Rest pose as frame 0",
                                                     info="For retargeters that read the bind pose from the first frame")
                with gr.Row():
                    S["mc_preview_mode"] = gr.Radio(PREVIEW_CHOICES, value=s0.mc_preview_mode, label="Preview video")
                    S["mc_mesh"] = gr.Checkbox(value=s0.mc_mesh, label="Body surface",
                                               info="Draw the body in the preview, GLB and FBX")
            with gr.Row():
                c.run = gr.Button("🕺 Capture Motion", variant="primary", elem_classes="rm-go", scale=3, min_width=180)
                c.try3 = gr.Button("⏱ Try 3 s", elem_classes="rm-sec", scale=1, min_width=110)
                c.add = gr.Button("➕ Add to Queue", elem_classes="rm-sec", scale=1, min_width=190)
        with gr.Column(scale=6, min_width=420):
            with gr.Group(elem_classes="rm-card"):
                step("5", "Result", "drag to orbit · scroll to zoom")
                c.model3d = gr.Model3D(label="Animated skeleton", height=420, interactive=False,
                                       clear_color=(0.06, 0.07, 0.1, 1.0), zoom_speed=0.5, pan_speed=0.5,
                                       camera_position=DEFAULT_VIEW, elem_id="rm-mc-3d")
                # not shown: the viewer's own Undo button sends its clicks here (see VIEW_RESET_JS)
                c.view_reset = gr.HTML("", js_on_load=VIEW_RESET_JS, apply_default_css=False, padding=False,
                                       elem_id="rm-mc-view-reset", elem_classes="rm-hide")
                c.out_vid = gr.Video(label="Preview", interactive=False, height=320, autoplay=True, loop=True)
                c.files = gr.File(label="All outputs", file_count="multiple", interactive=False)
                c.result = gr.HTML(info_html("Upload a clip, say who to capture and press <b>Capture Motion</b>. "
                                             "<b>Try 3 s</b> checks the person and the settings first."),
                                   padding=False)
                c.open = gr.Button("📂 Open output folder", elem_classes="rm-small", elem_id="rm-mc-open")
    return c


def wire(c: SimpleNamespace, S: dict, qm, collect, COMP: list, st_run, vinfo):
    hidden = dict(show_progress="hidden")
    # the folder of this tab's last finished job, else its outputs root (<output folder>/mocap)
    c.open.click(lambda jid, d: open_folder(job_folder(qm, jid, d, "mocap")), inputs=[st_run, S["output_dir"]],
                 outputs=None)

    def vid_loaded(vid):
        if not vid:
            return info_html("Upload a clip: its length, size and frame rate show here.")
        try:
            info = vinfo(vid)
        except Exception as exc:
            return info_html(f"Could not read this video: {exc}", True)
        dur = float(info.get("duration") or 0)
        return info_html(f'{info.get("width")}×{info.get("height")} · {float(info.get("fps") or 0):.3g} fps · '
                         f'{dur:.1f} s')

    c.vid.change(vid_loaded, inputs=[c.vid], outputs=[c.meta], **hidden)

    def submit(front: bool, try3: bool, vid, t0, t1, *vals):
        s = collect(vals)
        if not vid:
            raise gr.Error("Upload a video first.")
        if not s.mc_people_text.strip():
            raise gr.Error("Type who to capture (Who), for example: person.")
        if not s.mc_outputs:
            raise gr.Error("Tick at least one output (Save).")
        t0, t1 = float(t0 or 0), float(t1 or 0)
        if t1 and t1 <= t0:
            raise gr.Error("The end time must be after the start time (0 = to the end).")
        if try3:
            t1 = t0 + PREVIEW_SECONDS if not t1 else min(t1, t0 + PREVIEW_SECONDS)
        if t1 and t1 - t0 < MIN_SECONDS:
            raise gr.Error(f"Pick at least {MIN_SECONDS:g} s of video.")
        presets.save_last_used(s)
        starts_now = front and not qm.running_id  # read before add(): add() may start the job at once
        extra = {"start_s": t0, "end_s": t1, "preview": try3}
        title = f"{'Try 3 s · ' if try3 else ''}Motion capture: {Path(vid).name}"
        jid = qm.add("mocap", s.to_dict(), title=title, inputs=[vid], front=front, model=s.mc_engine, extra=extra)
        if not front:
            gr.Info("Added to the queue")
        msg = "▶ Started" if starts_now else "⏳ Queued"
        return jid, None, None, f'<div class="rm-result-meta"><b>{msg}</b> — progress shows in the bar above.</div>'

    RUN_IN = [c.vid, c.start, c.end, *COMP]
    OUT = [st_run, c.model3d, c.out_vid, c.result]
    c.run.click(lambda *a: submit(True, False, *a), inputs=RUN_IN, outputs=OUT, **hidden)
    c.try3.click(lambda *a: submit(True, True, *a), inputs=RUN_IN, outputs=OUT, **hidden)
    c.add.click(lambda *a: submit(False, False, *a), inputs=RUN_IN, outputs=OUT, **hidden)

    def reset_view(jid):
        """The viewer's Undo: back to where the last run's view started."""
        j = qm.get(jid) if jid else None
        return gr.update(camera_position=start_view((j or {}).get("summary")))

    c.view_reset.click(reset_view, inputs=[st_run], outputs=[c.model3d], queue=False, **hidden)


def start_view(summary) -> tuple:
    """camera_position of a finished run's 3D view: where the video camera stood, at a distance that fits every
    person's whole motion. Numbers only: a numpy float reaches the browser as a string and the viewer then shows
    nothing."""
    view = (summary or {}).get("view") or DEFAULT_VIEW
    return tuple(None if x is None else float(x) for x in view)


# ------------------------------------------------------------------------------------------------ refresh
def refresh_run(j: dict):
    """-> (3D model, preview video, files, info) for a mocap job."""
    items = j.get("items") or []
    paths = []
    for it in items:
        for p in (it.get("outputs") or {}).values():
            if p and os.path.isfile(str(p)) and p not in paths:
                paths.append(p)
    glb = next((p for p in paths if str(p).lower().endswith(".glb")), None)
    vid = next((p for p in paths if str(p).lower().endswith(".mp4")), None)
    summ = j.get("summary") or {}
    if j["status"] == "error":
        info = info_html(f"<b>Failed:</b> {j['error']}", True)
    elif j["status"] == "cancelled":
        info = info_html("Cancelled.")
    elif j["status"] == "done":
        people = summ.get("people") or []
        who = " · ".join(f'person {p["person"]}: <b>{p["frames"]}</b> frames' for p in people)
        info = (f'<div class="rm-result-meta">✅ <b>{len(people)}</b> animation(s) · {who} · '
                f'<b>{summ.get("fps", 30):g}</b> fps · {summ.get("seconds_total", summ.get("seconds", ""))} s · '
                f'{summ.get("output_dir", "")}</div>')
        if summ.get("notes"):
            info += info_html(" · ".join(summ["notes"]))
    else:
        info = f'<div class="rm-result-meta"><b>{len(items)}</b> done · {j.get("msg", "")}</div>'
    model = gr.skip()
    if glb:
        model = gr.update(value=glb, camera_position=start_view(summ))
    return (model, vid if vid else gr.skip(), paths[-200:] or gr.skip(), info)
