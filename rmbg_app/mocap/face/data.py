# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_data.py; project archive plumbing replaced by FaceTrack.
"""Face Landmarker results for one person: ARKit 52 weights per frame, detection mask and landmark subset.

A FaceTrack is saved as one .npz without pickles. Missing frames hold NaN coefficients; exports and playback hold
the last tracked expression (``held``) exactly as RGB MoCap does.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

VERSION = 1
CHANNELS = tuple('''browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight
eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft
eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight
eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose
mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight
mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight
mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut'''.split())
CONTOURS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263),
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61),
    (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    (168, 6, 197, 195, 5, 4, 2), (129, 98, 97, 2, 326, 327, 358),
)
STABLE = (33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 2)
POINTS = sorted({n for contour in CONTOURS for n in contour} | set(STABLE))
POINT_INDEX = {landmark: i for i, landmark in enumerate(POINTS)}
EDGES = np.array([(POINT_INDEX[a], POINT_INDEX[b])
                  for path in CONTOURS for a, b in zip(path, path[1:])], dtype=np.int32)

# Optional Track Face behaviour, all off by default. Only the capture options change the capture;
# Steady Blinks applies when curves are smoothed.
FACE_OPTIONS = ('sensitive_detection', 'jaw_from_lips', 'steady_blinks')
CAPTURE_OPTIONS = ('sensitive_detection', 'jaw_from_lips')
STATES = ('missing', 'tracked', 'held')


def face_options(value=None):
    value = value if isinstance(value, dict) else {}
    return {key: value.get(key) is True for key in FACE_OPTIONS}


def last_success(valid):
    frames = np.arange(len(valid), dtype=np.int32)
    return np.maximum.accumulate(np.where(valid, frames, -1))


@dataclass
class FaceTrack:
    coeffs: np.ndarray                    # (T, 52) float32 ARKit weights in CHANNELS order, NaN where not tracked
    valid: np.ndarray                     # (T,) bool, a face was detected for this person at this frame
    fps: float                            # capture rate (frames of coeffs)
    landmarks: np.ndarray | None = None   # (T, len(POINTS), 3) float32 source pixel x, y and MediaPipe z * width
    options: dict = field(default_factory=face_options)
    neutral_frame: int | None = None      # Set Neutral: a tracked frame that becomes zero expression
    smoothed: bool = False                # coeffs already passed through smooth_face
    start_seconds: float = 0.0            # source-video time of frame 0
    size: tuple | None = None             # (width, height) of the analysed frames
    meta: dict = field(default_factory=dict)  # mediapipe version, timings (JSON-serialisable)

    @property
    def frames(self) -> int:
        return int(len(self.valid))

    @property
    def channels(self):
        return CHANNELS

    @property
    def held(self) -> np.ndarray:
        """(T,) int32 frame that supplies each frame's expression (last detection), -1 before the first one."""
        return last_success(np.asarray(self.valid, bool))

    @property
    def state(self) -> np.ndarray:
        """(T,) uint8 index into STATES: 0 missing, 1 tracked, 2 held."""
        held = self.held
        return np.where(held < 0, 0, np.where(held == np.arange(len(held)), 1, 2)).astype(np.uint8)

    def state_names(self) -> list[str]:
        return [STATES[i] for i in self.state]

    def validate(self):
        t = len(self.valid)
        if (self.coeffs.shape != (t, len(CHANNELS)) or self.valid.dtype != bool
                or not np.isfinite(self.coeffs[self.valid]).all() or not np.isfinite(self.fps) or self.fps <= 0):
            raise ValueError('Invalid face track.')
        if self.landmarks is not None and self.landmarks.shape != (t, len(POINTS), 3):
            raise ValueError('Invalid face landmarks.')
        if self.neutral_frame is not None and not (0 <= self.neutral_frame < t and self.valid[self.neutral_frame]):
            raise ValueError('The neutral frame has no tracked face.')
        return self

    def replace(self, **changes) -> "FaceTrack":
        return replace(self, **changes)

    def save(self, path) -> Path:
        path = Path(path)
        arrays = {'coeffs': np.asarray(self.coeffs, np.float32), 'valid': np.asarray(self.valid, bool),
                  'channels': np.asarray(CHANNELS)}
        if self.landmarks is not None:
            arrays['landmarks'] = np.asarray(self.landmarks, np.float32)
        info = dict(version=VERSION, fps=float(self.fps), options=face_options(self.options),
                    neutral_frame=self.neutral_frame, smoothed=bool(self.smoothed),
                    start_seconds=float(self.start_seconds), size=list(self.size) if self.size else None,
                    meta=self.meta)
        arrays['json'] = np.array(json.dumps(info))
        tmp = path.with_name(path.name + '.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path) -> "FaceTrack":
        with np.load(path, allow_pickle=False) as data:
            d = {k: data[k] for k in data.files}
        info = json.loads(str(d['json']))
        if info.get('version') != VERSION or tuple(d['channels'].tolist()) != CHANNELS:
            raise ValueError('Unsupported face track file.')
        neutral = info.get('neutral_frame')
        return cls(coeffs=d['coeffs'], valid=d['valid'], fps=float(info['fps']), landmarks=d.get('landmarks'),
                   options=face_options(info.get('options')), neutral_frame=None if neutral is None else int(neutral),
                   smoothed=bool(info.get('smoothed')), start_seconds=float(info.get('start_seconds', 0.)),
                   size=tuple(info['size']) if info.get('size') else None, meta=info.get('meta') or {}).validate()
