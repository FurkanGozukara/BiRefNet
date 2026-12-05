"""GPU detection without creating a CUDA context in the UI process, VRAM tiers and automatic choices."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from typing import Dict, Optional

TIERS = [8, 10, 12, 16, 24, 32]
_CACHE: Dict[str, object] = {"t": 0.0, "info": None}


def _visible_index() -> int:
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(v) if v.isdigit() else 0


def gpu_info(max_age: float = 2.0) -> Optional[dict]:
    """{'name', 'total_gb', 'used_gb', 'free_gb', 'util', 'index'} for the first visible GPU (nvidia-smi), or None."""
    now = time.time()
    if _CACHE["info"] is not None and now - float(_CACHE["t"]) < max_age:
        return _CACHE["info"]  # type: ignore[return-value]
    exe = shutil.which("nvidia-smi")
    info = None
    if exe:
        try:
            kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
            out = subprocess.run([exe, "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4, **kw).stdout
            rows = [r.split(", ") for r in out.strip().splitlines() if r.strip()]
            idx = _visible_index()
            row = next((r for r in rows if r[0].strip() == str(idx)), rows[0] if rows else None)
            if row:
                total, used = float(row[2]) / 1024, float(row[3]) / 1024
                info = {"index": int(row[0]), "name": row[1].strip(), "total_gb": round(total, 1),
                        "used_gb": round(used, 1), "free_gb": round(total - used, 1),
                        "util": int(float(row[4])) if row[4].strip().replace(".", "").isdigit() else 0}
        except Exception:
            info = None
    _CACHE.update(t=now, info=info)
    return info


def tier_for(total_gb: float) -> int:
    """Largest tier the card reaches (a 24 GB card reports ~23.9)."""
    best = TIERS[0]
    for t in TIERS:
        if total_gb >= t - 0.6:
            best = t
    return best


def preset_tier(preset: str) -> Optional[int]:
    """'Auto' -> None; '16 GB' -> 16; '32 GB+' -> 32."""
    if not preset or preset.lower().startswith("auto"):
        return None
    try:
        return int(preset.split()[0])
    except ValueError:
        return None


def effective_tier(preset: str) -> int:
    t = preset_tier(preset)
    if t is not None:
        return t
    info = gpu_info()
    return tier_for(info["total_gb"]) if info else 8


def rmbg3_text_encoder(te_setting: str, vram_preset: str) -> str:
    """Qwen3-VL text encoder precision: BF16 on 24 GB+ tiers (fits beside the INT8 DiT), INT8 below."""
    if te_setting in ("int8", "bf16"):
        return te_setting
    return "bf16" if effective_tier(vram_preset) >= 24 else "int8"


# Defaults per tier. BiRefNet batch sizes are for a 1024² working size; larger sizes scale down by area.
TIER_DEFAULTS = {
    8: {"birefnet_batch": 1, "rmbg3_mp": 1.0, "label": "8 GB: RMBG-3.0 streams DiT blocks; BiRefNet one image at a time"},
    10: {"birefnet_batch": 1, "rmbg3_mp": 1.0, "label": "10 GB: RMBG-3.0 streams some DiT blocks; BiRefNet one at a time"},
    12: {"birefnet_batch": 2, "rmbg3_mp": 1.0, "label": "12 GB: RMBG-3.0 streams a few DiT blocks; BiRefNet batch 2"},
    16: {"birefnet_batch": 2, "rmbg3_mp": 1.0, "label": "16 GB: RMBG-3.0 swaps the text encoder; BiRefNet batch 2"},
    24: {"birefnet_batch": 4, "rmbg3_mp": 1.0, "label": "24 GB: RMBG-3.0 fully on GPU; BiRefNet batch 4"},
    32: {"birefnet_batch": 4, "rmbg3_mp": 1.0, "label": "32 GB+: everything on GPU, BF16 RMBG-3.0 possible"},
}


def birefnet_batch(tier: int, w: int, h: int, lite: bool = False) -> int:
    base = TIER_DEFAULTS.get(tier, TIER_DEFAULTS[8])["birefnet_batch"]
    scale = (1024 * 1024) / max(1, w * h)
    n = int(base * min(1.0, scale) * (2 if lite else 1))
    return max(1, min(8, n))


def describe(preset: str) -> str:
    t = effective_tier(preset)
    info = gpu_info()
    gpu = f"{info['name']} ({info['total_gb']:.0f} GB)" if info else "no NVIDIA GPU detected"
    src = "detected" if preset_tier(preset) is None else "selected"
    return f"{gpu} · tier {t} GB ({src}) · {TIER_DEFAULTS[t]['label']}"
