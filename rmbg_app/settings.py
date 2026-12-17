"""Settings schema: one source of truth for the UI controls, presets and job snapshots."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List

from .config import OUTPUTS_DIR

PRECISIONS = {
    "Auto (recommended)": "auto",
    "INT8 ConvRot (fastest, least VRAM)": "int8",
    "FP16": "fp16",
    "BF16": "bf16",
    "FP32 (reference)": "fp32",
}
RESOLUTION_MODES = ["Model default", "Custom", "Original size"]
BACKGROUNDS = {
    "Transparent": "transparent",
    "Solid colour": "color",
    "Image": "image",
    "Blurred original": "blur",
}
OUTPUT_FORMATS = ["png", "webp", "tiff", "jpg"]
VIDEO_OUTPUTS = {
    "Transparent WebM (VP9 alpha)": "webm_alpha",
    "ProRes 4444 MOV (alpha, editing)": "prores4444",
    "Green-screen MP4": "greenscreen_mp4",
    "Mask MP4 (black & white)": "mask_mp4",
    "Cutout on background image MP4": "cutout_mp4_on_bg_image",
    "PNG sequence": "png_sequence",
}
VIDEO_ENGINES = {
    "VRMBG-3.0 video model (automatic, steady edges)": "vrmbg3",
    "Image model, frame by frame (the model on the first tab)": "frame",
    "Matting Anything 2 (any object you pick, finest edges)": "mam2",
    "CorridorKey (green / blue screen footage)": "corridorkey",
}
VIDEO_SUBJECTS = {
    "Everything in front (automatic)": "all",
    "Describe it (text)": "text",
    "Click on it": "clicks",
}
CORRIDORKEY_SCREENS = {"Detect automatically": "auto", "Green screen": "green", "Blue screen": "blue"}
CK_HINTS = {
    "Automatic (colour key, or the Subject when set)": "auto",
    "Colour key (classic chroma key)": "chroma",
    "SAM 3.1 subject (type what to keep)": "subject",
    "AI matte (the image model of the first tab)": "ai",
    "My own hint (picture / video / folder)": "file",
}
CK_OUTPUTS = {
    "Cut-out PNG (straight alpha)": "rgba",
    "Premultiplied PNG (for compositing apps)": "premult",
    "Alpha matte PNG (16-bit)": "alpha",
    "Foreground colour PNG (screen removed, no alpha)": "fg",
    "On a colour or picture (JPG)": "comp",
    "The hint that was used (PNG)": "hint",
}
VRAM_PRESETS = ["Auto", "8 GB", "10 GB", "12 GB", "16 GB", "24 GB", "32 GB+"]
RMBG3_RESIDENCY = {
    "Auto (from free VRAM)": "auto",
    "Everything on GPU (fastest)": "all_gpu",
    "Swap text encoder (16 GB)": "swap_text_encoder",
    "Stream DiT blocks (8-12 GB)": "offload_blocks",
}


@dataclass
class AppSettings:
    # model
    model: str = "rmbg_3_0"
    precision: str = "auto"
    resolution_mode: str = "Model default"
    custom_width: int = 2048
    custom_height: int = 2048
    max_side: int = 2560              # cap for "Original size"
    batch_size: int = 0               # 0 = automatic from VRAM
    cuda_graphs: bool = True
    torch_compile: bool = False
    # RMBG-3.0
    rmbg3_megapixels: float = 1.0
    rmbg3_steps: int = 4
    rmbg3_seed: int = 0
    rmbg3_te_precision: str = "auto"
    rmbg3_residency: str = "auto"
    rmbg3_blocks_on_gpu: int = -1
    # memory
    vram_preset: str = "Auto"
    # matte
    threshold: float = 0.0
    sensitivity: float = 0.5
    offset_px: int = 0
    feather_px: float = 0.0
    fill_holes: bool = False
    remove_specks: int = 0
    invert: bool = False
    refine_foreground: bool = True
    refine_radius: int = 90
    keep_source_alpha: bool = True
    # composition
    background: str = "transparent"
    bg_color: str = "#FFFFFF"
    bg_image: str = ""
    bg_blur: int = 30
    shadow: bool = False
    shadow_opacity: float = 0.35
    crop_to_subject: bool = False
    crop_padding_pct: float = 5.0
    square_canvas: bool = False
    # output
    output_format: str = "png"
    jpg_quality: int = 95
    save_cutout: bool = True
    save_mask: bool = False
    save_overlay: bool = False
    output_dir: str = OUTPUTS_DIR
    organize_by_model: bool = True
    naming: str = "{name}"
    overwrite: bool = False
    # batch
    batch_input: str = ""
    batch_output: str = ""
    recursive: bool = True
    mirror_structure: bool = True
    skip_existing: bool = True
    display_images: bool = True
    # video
    video_outputs: List[str] = field(default_factory=lambda: ["webm_alpha", "greenscreen_mp4"])
    temporal_smoothing: float = 0.35
    video_bg_color: str = "#00B140"
    video_frame_step: int = 1
    # video engines (V12)
    video_engine: str = "vrmbg3"            # vrmbg3 | frame (the image model above) | mam2 | corridorkey
    video_subject: str = "all"              # all | text | clicks (SAM 3.1 picks and follows the subject)
    video_subject_text: str = ""            # "person", "the dog", "red car"
    video_scene_reset: bool = True          # restart temporal memory at scene cuts
    subject_expand_px: int = 16             # how far a matte may reach outside the tracked subject mask
    vrmbg3_size: int = 1024                 # VRMBG-3.0 working size
    mam2_max_size: int = 0                  # MEMatte long side; 0 = from the VRAM preset
    corridorkey_screen: str = "auto"        # auto | green | blue
    corridorkey_hint: str = "auto"          # auto (SAM subject when set, else colour key) | chroma | subject | ai | file
    corridorkey_size: int = 2048            # keyer working size
    # Green Screen Keyer tab (CorridorKey); the Video tab's CorridorKey engine uses the same keyer settings
    ck_subject_text: str = "person"         # SAM 3.1 hint: what to keep
    ck_hint_file: str = ""                  # own hint: picture / video / folder (same names), white = subject
    ck_tolerance: float = 0.10              # colour-key hint: distance from the screen colour that still counts as screen
    ck_hint_preset: str = "auto"            # auto (coarse for SAM masks, else soft) | soft | coarse | binary
    ck_erode_px: int = 0                    # 0 = the preset's value
    ck_dilate_px: int = 0
    ck_blur_px: float = 0.0
    ck_despill: float = 1.0                 # screen colour removed from the edges (0-1)
    ck_despeckle: bool = True               # drop small specks of alpha in the background
    ck_despeckle_size: int = 400            # specks smaller than this many pixels
    ck_refiner: float = 1.0                 # edge refiner strength (1 = trained)
    ck_solid: float = 1.0                   # source pixels in solid areas (keeps full-resolution texture)
    ck_outputs: List[str] = field(default_factory=lambda: ["rgba", "comp"])
    ck_video_outputs: List[str] = field(default_factory=lambda: ["webm_alpha", "greenscreen_mp4"])
    ck_bg_color: str = "#1F2937"            # composite colour
    ck_bg_image: str = ""                   # composite picture (optional)
    # video encoding (processing/encoding.py): codec for the colour MP4 outputs, NVENC falls back to the CPU
    video_codec: str = "h264"               # h264 | h265 | av1 | h264_nvenc | hevc_nvenc | av1_nvenc
    video_quality: int = 18                 # CRF (CPU) / CQ (NVENC); lower = better
    video_preset: str = "fast"              # ultrafast ... veryslow (NVENC p1-p7, SVT-AV1 12-2)
    video_pix_fmt: str = "yuv420p"          # yuv420p | yuv420p10le | yuv444p | yuv444p10le
    h265_tune: str = "none"
    av1_film_grain: int = 0                 # 0-50, SVT-AV1 synthetic grain
    webm_quality: int = 28                  # transparent WebM (VP9) CRF
    webm_speed: str = "fast"                # fast | balanced | best
    prores_profile: str = "4444"            # 4444 | 4444xq
    audio_codec: str = "auto"               # auto | copy | aac | opus | none
    audio_bitrate: str = "192k"
    video_custom_args: str = ""             # custom FFmpeg video arguments for the colour MP4 outputs
    # images: keep only the subject SAM 3.1 finds ("" = everything the model keeps)
    image_subject_text: str = ""
    # SAM 3.1 Studio tab (worker/studio_job.py, processing/sam_fx.py)
    sam_concepts: str = ""                  # "person, dog, red car": each concept is its own class
    sam_score: float = 0.5                  # detection confidence threshold
    sam_max_objects: int = 32
    sam_min_area: float = 0.0               # % of the frame; smaller detections are dropped
    sam_detect_every: int = 0               # video: look for new objects every N frames (0 = only the ones found)
    sam_new_threshold: float = 0.65         # confidence for objects that appear later
    sam_non_overlap: bool = True            # one object per pixel
    sam_matte: str = "sam"                  # sam (SAM 3.1 masks) | mam2 (Matting Anything 2 soft alpha of each object)
    sam_effect: str = "highlight"           # see sam_fx.EFFECTS
    sam_strength: int = 30                  # blur radius / pixel size / dimming %
    sam_color: str = "#00FF00"              # silhouette / background colour
    sam_bg_image: str = ""                  # picture behind the objects (New background)
    sam_grow_px: int = 0                    # grow (+) or shrink (-) the masks
    sam_feather_px: int = 0                 # soften mask edges
    sam_hl_opacity: float = 0.45            # highlight tint
    sam_hl_items: List[str] = field(default_factory=lambda: ["numbers", "labels", "outline"])
    sam_exports: List[str] = field(default_factory=lambda: ["effect", "json"])
    # Motion Capture tab (worker/mocap_job.py, rmbg_app/mocap): video of people -> SOMA skeleton animation
    mc_engine: str = "gemx"                 # gemx (body + fingers, fixed camera) | flowhmr (SOMA-X body, fixed camera)
    mc_people_text: str = "person"          # SAM 3.1 finds who to capture ("the man on the left", "person")
    mc_max_people: int = 1                  # largest N people (one animation each)
    mc_smoothing: str = "normal"            # off | weak | normal | strong
    mc_finger_smoothing: bool = True
    mc_floor: str = "auto"                  # auto (feet on y = 0) | off
    mc_foot_lock: bool = True               # contact cleanup: pin feet in stance, stop sliding (mocap/correction)
    mc_hand_lock: bool = False              # contact cleanup: pin palms that touch the floor
    mc_stay_in_place: bool = False          # contact cleanup: no horizontal drift while a foot is planted
    mc_lock_strength: str = "normal"        # weak | normal | strong
    mc_hip_cm: float = 0.0                  # contact cleanup: hips up (+, up to the leg reach) or down (-) while planted
    mc_flat_ground: bool = True             # one floor plane (off: stairs / several levels)
    mc_origin: bool = False                 # start the animation at the origin (x = z = 0)
    mc_rest_pose: str = "native"            # FBX rest pose: native | t | a
    mc_rest_frame: bool = False             # add the rest pose as frame 0 (some retargeters want it)
    mc_fps: float = 30.0                    # animation frame rate of the exports
    mc_outputs: List[str] = field(default_factory=lambda: ["fbx", "bvh", "glb", "preview"])
    mc_preview_mode: str = "side_by_side"   # side_by_side | overlay
    mc_mesh: bool = True                    # SOMA body surface in the preview, GLB and FBX
    # app
    offline_mode: bool = False
    attention: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any] | None) -> "AppSettings":
        s = cls()
        if not d:
            return s
        d = migrate_legacy(dict(d))
        names = {f.name: f for f in fields(cls)}
        for k, v in d.items():
            if k in names:
                try:
                    cur = getattr(s, k)
                    if isinstance(cur, bool):
                        v = bool(v)
                    elif isinstance(cur, int) and not isinstance(cur, bool):
                        v = int(v)
                    elif isinstance(cur, float):
                        v = float(v)
                    setattr(s, k, v)
                except (TypeError, ValueError):
                    pass
        return s


BG_PICTURE_OUTPUT = "cutout_mp4_on_bg_image"
BG_PICTURE_NEEDED = ("Cutout on background image needs a background picture: pick one under Background → Image on "
                     "the Pictures tab, or untick this output.")
CK_BG_PICTURE_NEEDED = ("'On the picture below' needs a background picture: add one under Background picture in "
                        "the Save step, or untick this output.")


def picture_missing(path: Any) -> bool:
    """True when a picture setting holds nothing usable: empty, or a local file that is gone (an http(s) address
    counts as set; postprocess.load_image fetches it)."""
    p = str(path or "").strip()
    if not p:
        return True
    if p.lower().startswith(("http://", "https://")):
        return False
    return not os.path.isfile(p)


def video_outputs_problem(outputs: List[str] | None, bg_image: Any, message: str = BG_PICTURE_NEEDED) -> str | None:
    """The message for a video job whose ticked outputs need an input it lacks, else None. Checked when the job is
    queued (UI) and again when it starts (worker), so no job fails after its models load and frames run."""
    if BG_PICTURE_OUTPUT in (outputs or []) and picture_missing(bg_image):
        return message
    return None


def migrate_legacy(d: Dict[str, Any]) -> Dict[str, Any]:
    """Accept presets saved by the previous app version (V10)."""
    from .catalog import LEGACY_LABELS

    if "weights_file" in d and "model" not in d:
        d["model"] = LEGACY_LABELS.get(d["weights_file"], "birefnet_hr")
    if "precision_mode" in d and "precision" not in d:
        pm = str(d["precision_mode"])
        d["precision"] = "bf16" if "BF16" in pm else "fp16" if "FP16" in pm else "fp32" if "FP32" in pm else "auto"
    if "resolution_preset" in d and "resolution_mode" not in d:
        rp = str(d["resolution_preset"])
        if rp.startswith("Original"):
            d["resolution_mode"] = "Original size"
        elif rp == "Custom":
            d["resolution_mode"] = "Custom"
            try:
                w, h = str(d.get("resolution_custom", "2048x2048")).lower().split("x")
                d["custom_width"], d["custom_height"] = int(w), int(h)
            except ValueError:
                pass
        elif "x" in rp:
            w, h = rp.split("x")
            d["resolution_mode"], d["custom_width"], d["custom_height"] = "Custom", int(w), int(h)
    if "background_color" in d and "background" not in d:
        bc = str(d["background_color"]).lower()
        if "white" in bc:
            d["background"], d["bg_color"] = "color", "#FFFFFF"
        elif "black" in bc:
            d["background"], d["bg_color"] = "color", "#000000"
        else:
            d["background"] = "transparent"
    if "add_metadata" in d:
        d.setdefault("organize_by_model", bool(d["add_metadata"]))
    if "batch_folder" in d:
        d.setdefault("batch_input", d["batch_folder"])
    if "output_folder" in d and d.get("output_folder") not in ("", "results"):
        d.setdefault("batch_output", d["output_folder"])
    return d
