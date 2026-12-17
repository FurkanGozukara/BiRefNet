"""📜 Version History tab: one accordion per release, newest first (the newest opens by default)."""
import gradio as gr

PATREON_URL = "https://www.patreon.com/posts/121679760"

# (accordion title, markdown body), newest first
CHANGELOG_ENTRIES = [
    (
        "V1.0 — 17 December 2026 — 🎉 Initial release: background remover for pictures and video, Object Studio, "
        "Green Screen Keyer and Motion Capture",
        """
**🎉 First release of SECourses Cutout Studio**, formerly SECourses RMBG Pro (V1 to V12) and the SECourses BiRefNet
HR app: the same installers and the same update path. Everything runs locally on your own NVIDIA GPU from 8 GB, on
Windows and Linux (RunPod, SimplePod, Massed Compute).

**🖼 Pictures**

- Bria **RMBG-3.0** (8B matting model) in INT8 ConvRot; it runs on 8 GB cards by streaming its blocks from RAM and
  fully on the GPU from 24 GB.
- **BEN3** for hair, beards, fur and sheer veils (a veil stays see-through), RMBG-2.0 and the whole **BiRefNet**
  family: General, HR, HR Matting, Dynamic, Portrait, Lite, Lucida, ToonOut and more.
- **BiRefNet-V2** specialists: DIS5K and Lite DIS5K for thin stems, wires and lattices, COD for camouflaged
  subjects, HRSOD for the single most eye-catching object.
- Instant background swaps on the cached matte without a re-run: transparent, colour, picture or blur; edge
  refinement, expand / shrink, feathered edges and a soft drop shadow.
- Your own BiRefNet checkpoints (.safetensors / .pth) in `pretrained_models/custom` appear as "Custom: name".
- Pictures after video work no longer run the GPU out of memory: before RMBG-3.0 or a BiRefNet model loads, the
  video, Keyer, Object Studio and Motion Capture models are unloaded when the card lacks room (always below 24 GB),
  and a job that still runs out unloads every other model and tries once more.

**🗂 Batch**

- Many files or whole folder trees, with the folder structure mirrored in the output and already processed files
  skipped.
- Very large photos (6000 px and up) no longer run the GPU out of memory in the edge refine step: it needs about
  half the memory, and a picture that still does not fit is finished on the CPU instead of stopping the batch.

**🎬 Video**

- Video engines: Bria **VRMBG-3.0** (automatic video matting with steady edges), **Matting Anything 2** (soft,
  hair-level edges that follow chosen subjects), **CorridorKey** (green and blue screen) or any picture model frame
  by frame.
- **Meta SAM 3.1** keeps only the subject you pick: everything, by words ("person") or by clicks and a box.
- Trim start and end, a **Try 3 s** preview, automatic reset at scene cuts, encoding options (codec, quality, your
  own FFmpeg arguments).
- Outputs: transparent WebM, ProRes 4444 with alpha, MP4 on a colour or a picture, green screen, mask video and PNG
  frames, with the original sound.
- **📂 Open output folder** under the result on the Video, Object Studio, Green Screen Keyer and Motion Capture
  tabs: it opens the folder of the last finished job (or the tab's outputs folder).

**🎯 Object Studio (Meta SAM 3.1)**

- Find objects by words (each word its own class), clicks, a box or an example box that finds every similar object.
- Highlight with numbers, labels and outlines; cut out; remove; blur or pixelate (faces, number plates); blur the
  background; colour splash; spotlight; silhouettes; a new background colour or picture.
- Matting Anything 2 soft edges; per-object masks and cut-outs, 16-bit ID map, JSON, COCO polygons, YOLO-seg and
  counts, for pictures, folders and videos.
- Cut-outs keep solid parts solid when SAM 3.1 is unsure they belong to the object (a bedroll on a backpack, the
  coins in a chest came out see-through), with the same soft edges.
- Videos: an object that drifts onto someone already followed no longer fills both masks with a dot pattern.

**🟩 Green Screen Keyer (CorridorKey)**

- Green or blue screen, found automatically. Hint from a colour key, a SAM 3.1 subject, the AI matte of the first
  tab or your own matte (picture, folder, matte video or garbage matte).
- Despill, despeckle, refiner strength; a 2x2 preview sheet; straight, premultiplied and 16-bit alpha outputs;
  pictures, folders and videos.

**🕺 Motion Capture (GEM-X or FlowHMR)**

- A video of people becomes a 77-joint skeleton animation (body and fingers) for Blender, Maya, Unity and Unreal
  Engine 5. SAM 3.1 follows the people you describe; People = N gives each of the N largest its own animation.
- Two engines, GEM-X and FlowHMR: when a pose comes out wrong, try the other one.
- Smoothing, finger smoothing, contact cleanup (foot lock, palm lock, no drift, flat floor, lock strength, hip
  height), feet on the floor or as estimated, start at the origin, 24 to 60 fps exports.
- Exports: FBX with a SOMA bind, T or A rest pose, BVH, **Unreal Engine 5 Manny / Quinn FBX** (already retargeted to
  the stock mannequin), animated GLB shown in a 3D viewer, **face expressions** (ARKit 52 blendshapes as Live Link
  Face CSV, one per person), a preview video and the motion data.
- With Foot lock on, the preview video's body overlay stays on each person (it could sink below them or drift off
  them in longer clips and in two-person clips).
- The 3D viewer's Undo button turns the view back to where it started.
- FBX and Unreal Engine 5 FBX files open in Unreal Engine 5.9 and other FBX SDK apps (they were called corrupted)
  and carry the standard 24, 25, 30, 50 or 60 fps frame rate.
- A person who walks out of the shot no longer throws the scene off: everyone stays in place in the animations, and
  the 3D view and the preview's side view frame the people instead of zooming far out.
- FlowHMR's Unreal Engine 5 Manny / Quinn files stand on the floor (the mannequin floated about 1 m up).

**⚖ Compare, 📋 Queue, 📦 Models, ⚙ Settings & Presets**

- Compare models side by side on your own picture.
- Add as many jobs as you like: they run in a separate GPU worker and survive restarts; cancel or force stop.
- Models download themselves on first use: several connections at once, resumable, SHA-256 verified.
- Built-in and your own presets, VRAM presets for 8 to 32 GB cards, light and dark theme.

**🛠 Under the hood**

- Gradio 6.33.1, PyTorch 2.13 with CUDA 13, SageAttention, INT8 ConvRot linears, CUDA graphs and fused attention
  for the BiRefNet family.
""",
    ),
]


def version_history_tab():
    """The tab body: a title row with an Open / Close All button, the Patreon link, then the releases."""
    with gr.Column():
        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                gr.Markdown("## 📜 Version History / Changelog")
            with gr.Column(scale=1, min_width=200):
                toggle_btn = gr.Button("Open All Sections", variant="secondary", elem_classes="rm-small",
                                       elem_id="rm-changelog-toggle")
        state = gr.State("closed")
        gr.Markdown("Complete release history of **SECourses Cutout Studio**, newest release first. Click a version "
                    "to open its changelog.\n\n"
                    f"**Latest zip file, tutorials and support:** [{PATREON_URL}]({PATREON_URL})")
        accordions = []
        for i, (title, body) in enumerate(CHANGELOG_ENTRIES):
            with gr.Accordion(title, open=(i == 0)) as acc:
                gr.Markdown(body)
            accordions.append(acc)

    def toggle(current):
        opening = current == "closed"
        return ["open" if opening else "closed",
                gr.Button(value="Close All Sections" if opening else "Open All Sections"),
                *[gr.Accordion(open=opening) for _ in accordions]]

    toggle_btn.click(toggle, inputs=[state], outputs=[state, toggle_btn, *accordions], show_progress="hidden")
