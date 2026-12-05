"""CorridorKey (Corridor Digital) neural green/blue-screen keyer, vendored inference path.

Upstream: github.com/nikopueringer/CorridorKey @ 97e55a4 (2026-05-28); weights nikopueringer/CorridorKey_v1.0 and
nikopueringer/CorridorKeyBlue_1.0. Hiera backbone vendored from timm 1.0.26.
"""
from .engine import (INT8_SCOPES, TRAINED_SIZE, Cancelled, CorridorKeyEngine, aspect_size, estimate_vram_gb,
                     int8_select, int8_selector)
from .hints import auto_screen, chroma_hint, default_hint_params, HINT_PRESETS, prepare_hint, screen_scores, shape_hint

__all__ = ["CorridorKeyEngine", "Cancelled", "TRAINED_SIZE", "aspect_size", "estimate_vram_gb", "int8_select", "int8_selector", "INT8_SCOPES",
           "auto_screen", "chroma_hint", "default_hint_params", "HINT_PRESETS", "prepare_hint", "screen_scores", "shape_hint"]
