"""Paths and constants shared by the whole app."""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "SECourses Cutout Studio"
APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = os.environ.get("RMBG_MODELS_DIR") or str(APP_DIR / "pretrained_models")
OUTPUTS_DIR = os.environ.get("RMBG_OUTPUTS_DIR") or str(APP_DIR / "outputs")
PRESETS_DIR = str(APP_DIR / "presets")
TEMP_DIR = str(APP_DIR / "temp")
STATE_DIR = str(APP_DIR / "app_state")
HF_REPO = "MonsterMMORPG/Wan_GGUF"
HF_SUBFOLDER = "RMBG_BiRefNet"
PATREON_URL = "https://www.patreon.com/posts/121679760"

for _d in (MODELS_DIR, OUTPUTS_DIR, PRESETS_DIR, TEMP_DIR, STATE_DIR):
    os.makedirs(_d, exist_ok=True)
