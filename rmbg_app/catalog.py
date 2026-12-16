"""Model catalog: what the app offers, where each file comes from, and sensible defaults.

File hashes and sizes live in model_manifest.json (generated from the hosted files), so this module stays data
about models. Every download comes from the SECourses Hugging Face repo (folder RMBG_BiRefNet/).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import HF_REPO, HF_SUBFOLDER, MODELS_DIR
from .downloader import FileSpec

_MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")


def _manifest() -> Dict[str, dict]:
    try:
        return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    family: str                              # "rmbg3" | "birefnet" | "ben3" | "birefnet_v2"
    group: str
    blurb: str                               # one line for the model card
    default_size: Optional[Tuple[int, int]]  # (W, H); None = each image's own size (dynamic models)
    backbone: str = "swin_v1_l"
    precisions: Tuple[str, ...] = ("int8", "fp16", "bf16", "fp32")
    default_precision: str = "int8"
    badges: Tuple[str, ...] = ()
    best_for: str = ""
    matting: bool = False                    # predicts soft alpha (hair, glass) rather than a hard mask
    min_vram_gb: float = 2.0


RMBG3 = ModelInfo(
    id="rmbg_3_0", label="RMBG-3.0 (Bria, 8B)", family="rmbg3", group="RMBG",
    blurb="Bria's newest background remover: an 8B image-editing model that renders a soft alpha matte in 4 steps.",
    default_size=None, backbone="fibo2", precisions=("int8", "bf16"), default_precision="int8",
    badges=("Best quality", "Hair and fur", "Products and text"),
    best_for="Hard images: hair and fur, motion blur, groups, holes and mesh, shadows, glass, product text and logos.",
    matting=True, min_vram_gb=8.0,
)

BIREFNET_MODELS: List[ModelInfo] = [
    ModelInfo("rmbg_2_0", "RMBG-2.0 (Bria)", "birefnet", "RMBG",
              "Bria's BiRefNet-based remover trained on curated data; fast and reliable at 1024.",
              (1024, 1024), badges=("Fast", "Reliable"), best_for="Everyday photos, products, people."),
    ModelInfo("birefnet_hr_matting", "BiRefNet HR Matting (2048)", "birefnet", "BiRefNet Matting",
              "High-resolution matting with soft transparent edges, trained at 2048x2048.",
              (2048, 2048), badges=("Soft edges", "High-res"), best_for="Hair, fur, veils and glass at high resolution.",
              matting=True, min_vram_gb=6.0),
    ModelInfo("birefnet_hr", "BiRefNet HR (2048)", "birefnet", "BiRefNet General",
              "General background removal trained at 2048x2048 for large photos.",
              (2048, 2048), badges=("High-res",), best_for="Large photos with fine detail.", min_vram_gb=6.0),
    ModelInfo("birefnet_dynamic", "BiRefNet Dynamic (any size)", "birefnet", "BiRefNet General",
              "Trained on 256 to 2304 px images of any shape: runs at each image's own resolution.",
              None, badges=("Any aspect ratio",), best_for="Wide or tall images, original-size masks."),
    ModelInfo("birefnet_general", "BiRefNet General (1024)", "birefnet", "BiRefNet General",
              "The standard general-use BiRefNet at 1024x1024.", (1024, 1024), badges=("Balanced",),
              best_for="Everyday photos."),
    ModelInfo("birefnet_matting", "BiRefNet Matting (1024)", "birefnet", "BiRefNet Matting",
              "Trimap-free matting: soft alpha for hair and semi-transparent edges.", (1024, 1024),
              badges=("Soft edges",), best_for="Portraits with hair, pets, semi-transparent objects.", matting=True),
    ModelInfo("birefnet_dynamic_matting", "BiRefNet Dynamic Matting (any size)", "birefnet", "BiRefNet Matting",
              "Matting at each image's own resolution and aspect ratio.", None, badges=("Soft edges", "Any aspect ratio"),
              best_for="Soft edges on wide or tall images.", matting=True),
    ModelInfo("birefnet_portrait", "BiRefNet Portrait", "birefnet", "Portrait",
              "Portrait matting trained on human photos.", (1024, 1024), badges=("People",),
              best_for="Headshots and people.", matting=True),
    ModelInfo("birefnet_lite", "BiRefNet Lite (fastest)", "birefnet", "BiRefNet Lite",
              "Swin-Tiny backbone: about 3x faster with slightly less detail.", (1024, 1024), backbone="swin_v1_t",
              badges=("Fastest", "Low VRAM"), best_for="Huge batches and low-VRAM GPUs.", min_vram_gb=1.5),
    ModelInfo("birefnet_lite_2k", "BiRefNet Lite 2K (2560x1440)", "birefnet", "BiRefNet Lite",
              "Lite model trained for 2K landscape images.", (2560, 1440), backbone="swin_v1_t",
              badges=("Fast", "16:9"), best_for="Landscape photos and video frames."),
    ModelInfo("birefnet_lite_matting", "BiRefNet Lite Matting", "birefnet", "BiRefNet Lite",
              "Lite matting model with soft edges.", (1024, 1024), backbone="swin_v1_t",
              badges=("Fast", "Soft edges"), best_for="Fast soft-edge cutouts.", matting=True, min_vram_gb=1.5),
    ModelInfo("birefnet_512", "BiRefNet 512", "birefnet", "BiRefNet General",
              "Trained at 512x512: best choice for small images and thumbnails.", (512, 512),
              badges=("Small images",), best_for="Thumbnails, icons, small product shots.", min_vram_gb=1.5),
    ModelInfo("lucida", "Lucida (camouflage, glass, text)", "birefnet", "Community",
              "BiRefNet HR fine-tune for camouflage, glass, text, logos and illustrations.", (1024, 1024),
              badges=("Glass", "Text and logos"), best_for="Camouflaged subjects, glassware, illustrations."),
    ModelInfo("toonout", "ToonOut (anime)", "birefnet", "Community",
              "BiRefNet fine-tuned for anime and cartoon characters.", (1024, 1024), badges=("Anime",),
              best_for="Anime, cartoons, illustrations."),
    ModelInfo("birefnet_dis5k_massive", "BiRefNet DIS Massive", "birefnet", "Specialized",
              "DIS model trained on the full DIS5K set: very fine structures.", (1024, 1024),
              best_for="Thin structures, lattices, bikes, plants."),
    ModelInfo("birefnet_dis5k", "BiRefNet DIS5K", "birefnet", "Specialized",
              "Paper checkpoint for dichotomous image segmentation.", (1024, 1024), best_for="Fine structures."),
    ModelInfo("birefnet_hrsod", "BiRefNet HRSOD", "birefnet", "Specialized",
              "Salient object detection checkpoint.", (1024, 1024), best_for="The single most salient object."),
    ModelInfo("birefnet_cod", "BiRefNet COD", "birefnet", "Specialized",
              "Camouflaged object detection checkpoint.", (1024, 1024), best_for="Animals hidden in their surroundings."),
    ModelInfo("birefnet_legacy", "BiRefNet Legacy", "birefnet", "Specialized",
              "The older general model (no portrait data); kept for reproducing old results.", (1024, 1024),
              default_precision="fp32", best_for="Matching results of older versions."),
]

# DINOv3-based mattes (dev_work/ben3v2/REPORT.md): one half-precision file each, no INT8 (not faster on an A6000,
# and its mattes drifted more)
DINO_MODELS: List[ModelInfo] = [
    ModelInfo("ben3", "BEN3 (PramaLLC)", "ben3", "BEN3",
              "DINOv3 ViT-B with a head that draws three candidate mattes and keeps the best one; small and fast at 1024.",
              (1024, 1024), backbone="dinov3_vitb16", precisions=("fp16", "fp32"), default_precision="fp16",
              badges=("Fast", "Low VRAM", "Soft edges"),
              best_for="People, hair, beards and fur, sheer fabric and veils; quick everyday cutouts and video frames.",
              matting=True, min_vram_gb=3.0),
    ModelInfo("birefnet_v2_dis5k", "BiRefNet-V2 DIS5K", "birefnet_v2", "Specialized",
              "BiRefNet-V2 with a DINOv3-L backbone trained on DIS5K: very fine structures, far steadier than v1 DIS5K.",
              (1024, 1024), backbone="dino_v3_l", precisions=("bf16", "fp32"), default_precision="bf16",
              badges=("Fine structures",), best_for="Thin stems, wires, spokes, lattices and plants.", min_vram_gb=6.0),
    ModelInfo("birefnet_v2_lite_dis5k", "BiRefNet-V2 Lite DIS5K", "birefnet_v2", "Specialized",
              "The DIS5K model with the small DINOv3-S+ backbone: a 70 MB file, about 1.8x faster than V2 DIS5K.",
              (1024, 1024), backbone="dino_v3_s_plus", precisions=("bf16", "fp32"), default_precision="bf16",
              badges=("Fast", "Fine structures"), best_for="Fine structures when speed matters.", min_vram_gb=5.0),
    ModelInfo("birefnet_v2_cod", "BiRefNet-V2 COD", "birefnet_v2", "Specialized",
              "Camouflaged object detection with the V2 architecture; unlike v1 COD it also cuts ordinary subjects cleanly.",
              (1024, 1024), backbone="dino_v3_l", precisions=("bf16", "fp32"), default_precision="bf16",
              best_for="Animals and objects that blend into their surroundings.", min_vram_gb=6.0),
    ModelInfo("birefnet_v2_hrsod", "BiRefNet-V2 HRSOD", "birefnet_v2", "Specialized",
              "Salient object detection with the V2 architecture: sharper edges than v1 HRSOD.",
              (1024, 1024), backbone="dino_v3_l", precisions=("bf16", "fp32"), default_precision="bf16",
              best_for="The single most eye-catching object in a scene.", min_vram_gb=6.0),
]
# image models the BiRefNet-style engines run (everything except RMBG-3.0)
MATTE_FAMILIES = ("birefnet", "ben3", "birefnet_v2")

# BEN3 sits beside RMBG-2.0 as an everyday model; the V2 specialists follow the v1 ones
ALL_MODELS: List[ModelInfo] = [RMBG3] + BIREFNET_MODELS[:1] + DINO_MODELS[:1] + BIREFNET_MODELS[1:] + DINO_MODELS[1:]
BY_ID: Dict[str, ModelInfo] = {m.id: m for m in ALL_MODELS}
# Names used by the previous app version (presets saved with it keep working)
LEGACY_LABELS = {
    "General (BiRefNet)": "birefnet_general",
    "General-Lite (BiRefNet_T)": "birefnet_lite",
    "Portrait (BiRefNet-portrait)": "birefnet_portrait",
    "DIS (BiRefNet-DIS5K)": "birefnet_dis5k",
    "HRSOD (BiRefNet-HRSOD)": "birefnet_hrsod",
    "COD (BiRefNet-COD)": "birefnet_cod",
    "DIS-TR_TEs (BiRefNet-DIS5K-TR_TEs)": "birefnet_dis5k_massive",
    "BiRefNet_HR (High Resolution 2048x2048)": "birefnet_hr",
}

RMBG3_CONFIG_FILES = [
    "rmbg3/config/transformer/config.json",
    "rmbg3/config/text_encoder/config.json",
    "rmbg3/config/text_encoder/generation_config.json",
    "rmbg3/config/vae/config.json",
    "rmbg3/config/scheduler/scheduler_config.json",
    "rmbg3/config/processor/processor_config.json",
    "rmbg3/config/processor/tokenizer_config.json",
    "rmbg3/config/processor/tokenizer.json",
    "rmbg3/config/processor/chat_template.jinja",
]
RMBG3_WEIGHTS = {
    "dit_int8": "rmbg3/rmbg3_dit_int8_convrot.safetensors",
    "dit_bf16": "rmbg3/rmbg3_dit_bf16.safetensors",
    "te_int8": "rmbg3/qwen3vl4b_te_int8_convrot.safetensors",
    "te_bf16": "rmbg3/qwen3vl4b_te_bf16.safetensors",
    "vae": "rmbg3/flux2_vae.safetensors",
}


# ---------------------------------------------------------------- video engines and the subject tracker (V12)
@dataclass(frozen=True)
class VideoEngineInfo:
    id: str
    label: str
    icon: str
    blurb: str
    best_for: str
    badges: Tuple[str, ...] = ()
    subject_note: str = ""                   # what the engine needs from the Subject step
    min_vram_gb: float = 2.0


VIDEO_ENGINES: Dict[str, VideoEngineInfo] = {
    "vrmbg3": VideoEngineInfo(
        "vrmbg3", "VRMBG-3.0 (Bria video model)", "🎞",
        "Bria's video background remover: it sees the previous frame and its matte, so edges stay steady from frame "
        "to frame without any clicks.",
        "People, animals and products in everyday footage; long clips.",
        badges=("Automatic", "Steady edges", "Fast"), subject_note="optional (keeps only the subject you pick)",
        min_vram_gb=4.0),
    "frame": VideoEngineInfo(
        "frame", "Image model, frame by frame", "🖼",
        "Runs the image model of the first tab on every frame, with optional flicker reduction.",
        "Using a special image model (anime, glass, matting) on video.",
        badges=("Any image model",), subject_note="optional", min_vram_gb=2.0),
    "mam2": VideoEngineInfo(
        "mam2", "Matting Anything 2", "🪄",
        "Promptable video matting: you pick the subject (text or clicks) and it follows it with fine, soft edges "
        "(hair, fur, motion blur).",
        "One chosen person, pet, car or product among others; the finest edges.",
        badges=("Pick a subject", "Finest edges", "Any object"),
        subject_note="pick it (text or clicks); automatic picks the main subject", min_vram_gb=6.0),
    "corridorkey": VideoEngineInfo(
        "corridorkey", "CorridorKey (green / blue screen keyer)", "🟩",
        "Corridor Digital's neural keyer for green and blue screen footage: clean soft edges and the subject's true "
        "colours with the screen's spill removed.",
        "Studio green-screen and blue-screen shots, VFX plates.",
        badges=("Green screen", "Blue screen", "Spill removal"), subject_note="optional (guides the keyer)",
        min_vram_gb=8.0),
}

# Hosted files per engine and precision (relative to RMBG_BiRefNet/ on the hub, pinned in model_manifest.json).
# Filled from the model reports; an engine whose files are not hosted yet has an empty list.
VIDEO_FILES: Dict[str, Dict[str, List[str]]] = {
    "vrmbg3": {"int8": ["vrmbg3/vrmbg3_int8_convrot.safetensors"], "fp16": ["vrmbg3/vrmbg3_fp16.safetensors"]},
    "sam3": {"int8": ["sam3/sam3.1_multiplex_int8_convrot.safetensors", "sam3/tokenizer.json"],
             "fp16": ["sam3/sam3.1_multiplex_fp16.safetensors", "sam3/tokenizer.json"]},
    "mam2": {"int8": [], "fp16": ["mam2/mam2_main_bf16.safetensors", "mam2/mam2_matter_bf16.safetensors"]},
    "corridorkey_green": {"int8": [], "fp16": ["corridorkey/corridorkey_green_fp16.safetensors"]},
    "corridorkey_blue": {"int8": [], "fp16": ["corridorkey/corridorkey_blue_fp16.safetensors"]},
    # Motion Capture (engines/gemx): two ViT-H image models (half precision), the motion network and the SOMA body
    # (FP16 files serve fp16/bf16/fp32; INT8 was slower and less accurate: dev_work/mocap_gemx/REPORT.md)
    "gemx": {"int8": [], "fp16": ["gemx/gemx_vitpose77_fp16.safetensors", "gemx/gemx_pose_body_fp16.safetensors",
                                  "gemx/gemx_motion_native77_fp16.safetensors", "gemx/soma_mid.safetensors"]},
    # Motion Capture, second engine (engines/flowhmr): SAM 3D Body + the FlowHMR generator, RGB MoCap's SOMA
    # calibration and the SOMA-X template for the surface (FP16 ships; INT8 was not faster and drifted 13.6 mm:
    # dev_work/mocap_flowhmr/REPORT.md)
    "flowhmr": {"int8": [], "fp16": ["flowhmr/flowhmr_sam3d_body_fp16.safetensors", "flowhmr/flowhmr_0.46b_fp16.safetensors",
                                     "flowhmr/flowhmr_soma_calibration.npz", "flowhmr/SOMA_template_rig.usda"]},
}


# Rows of the Models tab and the downloader menu: (key in VIDEO_FILES, label, best for)
VIDEO_MODEL_ROWS: List[Tuple[str, str, str]] = [
    ("vrmbg3", "VRMBG-3.0 (Bria video model)", "Automatic video background removal with steady edges."),
    ("sam3", "SAM 3.1 (subject picker)", "Finds and follows the subject you describe or click, in video and images."),
    ("mam2", "Matting Anything 2", "Video matting of the subject you pick, finest soft edges."),
    ("corridorkey_green", "CorridorKey green screen", "Keys green-screen footage with spill removal."),
    ("corridorkey_blue", "CorridorKey blue screen", "Keys blue-screen footage with spill removal."),
    ("gemx", "GEM-X motion capture", "Turns a video of people into a skeleton animation (body and fingers) for 3D apps."),
    ("flowhmr", "FlowHMR motion capture", "Second motion engine (SOMA-X body): another take on the same people."),
]


# Precision the half-precision file slot ("fp16" in VIDEO_FILES) runs at: SAM 3.1 FP16 is 10x closer to FP32
# than BF16 (dev_work/sam3/REPORT.md); Matting Anything 2 ships BF16 (its trained dtype).
VIDEO_HALF: Dict[str, str] = {"vrmbg3": "fp16", "sam3": "fp16", "mam2": "bf16", "corridorkey_green": "fp16",
                              "corridorkey_blue": "fp16", "gemx": "fp16", "flowhmr": "fp16"}
VIDEO_LABEL: Dict[str, str] = {k: label for k, label, _b in VIDEO_MODEL_ROWS}


def video_paths(key: str, precision: str) -> Dict[str, str]:
    """Local paths of one video model's files by the role its engine's load() expects."""
    out: Dict[str, str] = {}
    for rel in _video_rel(key, precision):
        name = rel.rsplit("/", 1)[-1].lower()
        dest = local_path(rel)
        if key == "mam2":
            role = "matter" if "matter" in name else "main"
        elif key == "sam3":
            role = "tokenizer" if name.endswith(".json") else "int8" if "int8" in name else "model"
        elif key == "gemx":
            role = ("detector" if "vitpose77" in name else "pose" if "pose_body" in name else
                    "motion" if "motion" in name else "soma")
        elif key == "flowhmr":
            role = ("sam3d" if "sam3d" in name else "flow" if "0.46b" in name else
                    "calibration" if "calibration" in name else "soma_template")
        else:
            role = "weights"
        out[role] = dest
    return out


def face_model_file() -> FileSpec:
    """MediaPipe Face Landmarker of the Motion Capture tab's face expressions (mocap/face)."""
    from .mocap.face.runtime import MODEL_REL

    return _spec(MODEL_REL)


def video_model_files(key: str, precision: str) -> List[FileSpec]:
    """Files of one video model (a VIDEO_FILES key) at a precision (int8 falls back to fp16 when not hosted)."""
    return [_spec(r) for r in _video_rel(key, precision)]


def _video_rel(key: str, precision: str) -> List[str]:
    table = VIDEO_FILES.get(key, {})
    p = "int8" if precision == "int8" else "fp16"
    return list(table.get(p) or table.get("fp16") or [])


def video_files(engine: str, precision: str, model_id: str = "", subject: str = "all", screen: str = "green",
                te_precision: str = "int8") -> List[FileSpec]:
    """Every file a video job needs: the engine, SAM 3.1 when a subject is picked (or Matting Anything 2 needs a
    prompt), and the image model for the frame-by-frame engine."""
    rels: List[str] = []
    if engine == "frame":
        specs = files_for(model_id or "rmbg_2_0", precision, te_precision) if model_id else []
    else:
        specs = []
        if engine == "corridorkey":
            rels += _video_rel("corridorkey_blue" if screen == "blue" else "corridorkey_green", precision)
        else:
            rels += _video_rel(engine, precision)
    if subject != "all":
        rels += _video_rel("sam3", precision)
    seen = {sp.dest for sp in specs}
    for r in rels:
        sp = _spec(r)
        if sp.dest not in seen:
            specs.append(sp)
            seen.add(sp.dest)
    return specs


# ---------------------------------------------------------------- custom weights (your own BiRefNet checkpoints)
CUSTOM_PREFIX = "custom:"
CUSTOM_EXTS = (".safetensors", ".pth", ".pt", ".bin")


def custom_dir() -> str:
    """Put your own BiRefNet weights here; they show up as "Custom: <file name>"."""
    return os.path.join(MODELS_DIR, "custom")


def is_custom(model_id: str) -> bool:
    return str(model_id).startswith(CUSTOM_PREFIX)


def file_tag(model_id: str) -> str:
    """A model name safe for folder and file names ("custom:my net.pth" -> "custom_my_net")."""
    if is_custom(model_id):
        stem = os.path.splitext(str(model_id)[len(CUSTOM_PREFIX):])[0]
        return "custom_" + "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
    return str(model_id)


def custom_path(model_id: str) -> str:
    return os.path.join(custom_dir(), str(model_id)[len(CUSTOM_PREFIX):])


def _custom_info(file_name: str) -> ModelInfo:
    stem = os.path.splitext(file_name)[0]
    return ModelInfo(CUSTOM_PREFIX + file_name, f"Custom: {stem}", "birefnet", "Custom",
                     "Your own BiRefNet checkpoint from pretrained_models/custom; the backbone is detected from the weights.",
                     (1024, 1024), backbone="", default_precision="fp16", badges=("Custom",),
                     best_for="Your fine-tuned BiRefNet model.")


def custom_models() -> List[ModelInfo]:
    """Custom checkpoints found now (rescanned on every call, so new files appear without a restart)."""
    try:
        names = sorted(os.listdir(custom_dir()), key=str.lower)
    except OSError:
        return []
    return [_custom_info(n) for n in names
            if n.lower().endswith(CUSTOM_EXTS) and os.path.isfile(os.path.join(custom_dir(), n))]


def all_models() -> List[ModelInfo]:
    """Built-in models followed by the custom checkpoints."""
    return ALL_MODELS + custom_models()


def resolve(model_id: str) -> ModelInfo:
    if model_id in BY_ID:
        return BY_ID[model_id]
    if model_id in LEGACY_LABELS:
        return BY_ID[LEGACY_LABELS[model_id]]
    if is_custom(model_id):
        return _custom_info(str(model_id)[len(CUSTOM_PREFIX):])
    for m in all_models():
        if m.label == model_id:
            return m
    raise KeyError(f"unknown model: {model_id}")


def _spec(rel: str) -> FileSpec:
    info = _manifest().get(rel, {})
    return FileSpec(repo=HF_REPO, path=f"{HF_SUBFOLDER}/{rel}", dest=os.path.join(MODELS_DIR, *rel.split("/")),
                    sha256=info.get("sha256", ""), size=int(info.get("size", 0)))


def birefnet_file(model_id: str, precision: str) -> FileSpec:
    kind = "int8_convrot" if precision == "int8" else "fp16"
    return _spec(f"birefnet/{model_id}_{kind}.safetensors")


def model_weights_file(model_id: str, precision: str) -> FileSpec:
    """The one weights file of a BiRefNet-style model (BEN3 and V2 keep one half-precision file for every mode)."""
    m = resolve(model_id)
    if m.family == "ben3":
        return _spec("ben3/ben3_fp16.safetensors")
    if m.family == "birefnet_v2":
        return _spec(f"birefnet_v2/{m.id}_bf16.safetensors")
    return birefnet_file(model_id, precision)


def files_for(model_id: str, precision: str, te_precision: str = "int8") -> List[FileSpec]:
    """Every file one model needs at the given precision."""
    m = resolve(model_id)
    if is_custom(m.id):
        return []  # your own file: nothing to download
    if m.family in MATTE_FAMILIES:
        return [model_weights_file(m.id, precision)]
    specs = [_spec(r) for r in RMBG3_CONFIG_FILES]
    specs.append(_spec(RMBG3_WEIGHTS["vae"]))
    specs.append(_spec(RMBG3_WEIGHTS["dit_int8" if precision == "int8" else "dit_bf16"]))
    specs.append(_spec(RMBG3_WEIGHTS["te_int8" if te_precision == "int8" else "te_bf16"]))
    return specs


def local_path(rel: str) -> str:
    return os.path.join(MODELS_DIR, *rel.split("/"))


def download_groups() -> Dict[str, List[FileSpec]]:
    """Groups for the standalone downloader menu."""
    groups: Dict[str, List[FileSpec]] = {
        "RMBG-3.0 for 8-16 GB GPUs (INT8 transformer + INT8 text encoder, ~14 GB)": files_for("rmbg_3_0", "int8", "int8"),
        "RMBG-3.0 for 24 GB+ GPUs (INT8 transformer + BF16 text encoder, ~18 GB)": files_for("rmbg_3_0", "int8", "bf16"),
        "RMBG-3.0 BF16 transformer (max precision, 32 GB+, ~16 GB extra)": [_spec(RMBG3_WEIGHTS["dit_bf16"])],
    }
    for prec in ("int8", "fp16"):
        groups[f"All BiRefNet-family models ({prec.upper()})"] = [birefnet_file(m.id, prec) for m in BIREFNET_MODELS]
    video_all = []
    for key, label, _best in VIDEO_MODEL_ROWS:
        specs = video_model_files(key, "int8")
        if key == "gemx":
            groups["Motion Capture: GEM-X + face expressions (~3.6 GB)"] = specs + [face_model_file()]
            continue
        if key == "flowhmr":
            groups["Motion Capture: FlowHMR engine (~3.2 GB)"] = specs
            continue
        if specs:
            groups[f"Video: {label}"] = specs
            video_all += specs
    if video_all:
        groups["Video: all video models (VRMBG-3.0, SAM 3.1, Matting Anything 2, CorridorKey)"] = video_all
    groups["BEN3 + BiRefNet-V2 specialists (~2.2 GB)"] = [model_weights_file(m.id, m.default_precision)
                                                           for m in DINO_MODELS]
    for m in BIREFNET_MODELS:
        groups[f"{m.label} (INT8 + FP16)"] = [birefnet_file(m.id, "int8"), birefnet_file(m.id, "fp16")]
    for m in DINO_MODELS:
        groups[f"{m.label} ({m.default_precision.upper()})"] = [model_weights_file(m.id, m.default_precision)]
    return groups
