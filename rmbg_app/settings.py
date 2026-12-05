"""Settings schema: one source of truth for the UI controls, presets and job snapshots."""
from __future__ import annotations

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
