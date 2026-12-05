"""Preset files: built-in presets (presets/builtin/*.json, shipped) and user presets (presets/*.json)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from .config import PRESETS_DIR
from .settings import AppSettings

USER_DIR = Path(PRESETS_DIR)
BUILTIN_DIR = USER_DIR / "builtin"
LAST_USED = USER_DIR / "last_used.json"
LAST_SELECTED = USER_DIR / "last_selected_preset.txt"
BUILTIN_PREFIX = "★ "


def _safe(name: str) -> str:
    name = re.sub(r"[^\w\- ]+", "", (name or "").strip())
    return name[:80].strip()


def list_presets() -> List[str]:
    names = []
    if BUILTIN_DIR.is_dir():
        names += [BUILTIN_PREFIX + p.stem for p in sorted(BUILTIN_DIR.glob("*.json"))]
    names += [p.stem for p in sorted(USER_DIR.glob("*.json")) if p.name != LAST_USED.name]
    return names


def _path(name: str) -> Path:
    if name.startswith(BUILTIN_PREFIX):
        return BUILTIN_DIR / f"{name[len(BUILTIN_PREFIX):]}.json"
    return USER_DIR / f"{_safe(name)}.json"


def load_preset(name: str) -> Optional[AppSettings]:
    p = _path(name)
    if not p.is_file():
        return None
    try:
        return AppSettings.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def save_preset(name: str, settings: AppSettings) -> str:
    safe = _safe(name)
    if not safe:
        raise ValueError("Enter a preset name (letters, numbers, spaces, - and _).")
    if name.startswith(BUILTIN_PREFIX):
        raise ValueError("Built-in presets are read-only: save under a new name.")
    tmp = USER_DIR / f".{safe}.json.tmp"
    tmp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp, USER_DIR / f"{safe}.json")
    return safe


def delete_preset(name: str) -> bool:
    if name.startswith(BUILTIN_PREFIX):
        raise ValueError("Built-in presets cannot be deleted.")
    p = _path(name)
    if p.is_file():
        trash = USER_DIR / "deleted"
        trash.mkdir(exist_ok=True)
        os.replace(p, trash / p.name)  # recoverable
        if load_last_selected() == name:
            save_last_selected("")
        return True
    return False


def save_last_used(settings: AppSettings) -> None:
    try:
        tmp = LAST_USED.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, LAST_USED)
    except OSError:
        pass


def load_last_used() -> AppSettings:
    try:
        return AppSettings.from_dict(json.loads(LAST_USED.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return AppSettings()


def save_last_selected(name: str) -> None:
    try:
        LAST_SELECTED.write_text(name or "", encoding="utf-8")
    except OSError:
        pass


def load_last_selected() -> str:
    try:
        name = LAST_SELECTED.read_text(encoding="utf-8").strip()
        return name if name in list_presets() else ""
    except OSError:
        return ""


def initial_settings() -> AppSettings:
    """Last selected preset if any, else the last used settings (previous app behaviour)."""
    name = load_last_selected()
    if name:
        s = load_preset(name)
        if s is not None:
            return s
    return load_last_used()
