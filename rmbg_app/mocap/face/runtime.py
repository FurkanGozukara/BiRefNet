# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_runtime.py; pinned model only (no runtime pip overlay, no download).
"""Pinned MediaPipe Face Landmarker model and the lazy mediapipe import used by Track Face."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/'
             'face_landmarker.task')
MODEL_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
MODEL_BYTES = 3758596
MODEL_REL = 'mocap/face/face_landmarker.task'   # under the app models folder (and the hosted RMBG_BiRefNet folder)

MISSING = ('Track Face needs the optional "mediapipe" package (CPU Face Landmarker). Install it into the app '
           'environment: uv pip install --no-deps mediapipe==0.10.32')


def default_model_path() -> Path:
    from ...config import MODELS_DIR
    return Path(MODELS_DIR).joinpath(*MODEL_REL.split('/'))


def check_model(path, verify_hash=False) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'The Face Landmarker model is missing ({path}). Download it in the model manager.')
    if path.stat().st_size != MODEL_BYTES or (
            verify_hash and hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256):
        raise ValueError(f'The Face Landmarker model is damaged ({path}). Download it again.')
    return path


def available() -> bool:
    return importlib.util.find_spec('mediapipe') is not None


def import_mediapipe():
    """Import mediapipe lazily. Its package init imports matplotlib.pyplot only for drawing helpers, which Track Face
    never uses: when matplotlib is not installed a placeholder module stands in during the import and is removed
    again, so a later `import matplotlib` elsewhere still fails normally."""
    if 'mediapipe' in sys.modules:
        return sys.modules['mediapipe']
    if not available():
        raise ImportError(MISSING)
    stubs = {}
    if importlib.util.find_spec('matplotlib') is None:
        plt = types.ModuleType('matplotlib.pyplot')
        mpl = types.ModuleType('matplotlib')
        mpl.pyplot = plt
        stubs = {'matplotlib': mpl, 'matplotlib.pyplot': plt}
        sys.modules.update(stubs)
    try:
        import mediapipe as mp
    except ImportError as error:
        raise ImportError(f'{MISSING} ({error})') from error
    finally:
        for name, module in stubs.items():
            if sys.modules.get(name) is module:
                sys.modules.pop(name)
    return mp
