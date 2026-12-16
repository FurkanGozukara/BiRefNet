# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_smoothing.py; scipy percentile_filter inlined, archive/offset plumbing removed.
"""Deterministic One Euro filtering of ARKit face curves (Smooth Face) and Steady Blinks."""
import math

import numpy as np


def _alpha(cutoff, dt):
    return 1 / (1 + 1 / (2 * math.pi * np.asarray(cutoff) * dt))


class _AdaptiveFilter:
    def __init__(self, min_cutoff, beta, max_cutoff, vector):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.max_cutoff = max_cutoff
        self.vector = vector
        self.raw = self.value = self.derivative = None

    def update(self, value, dt):
        sample = np.asarray(value, dtype=np.float64)
        if self.raw is not None and dt == 0 and self.raw.shape == sample.shape:
            return self.value.astype(np.float32)
        if self.raw is None or not 0 < dt <= .25 or self.raw.shape != sample.shape:
            self.raw = sample.copy()
            self.value = sample.copy()
            self.derivative = np.zeros_like(sample)
            return self.value.astype(np.float32)

        derivative = (sample - self.raw) / dt
        self.derivative += _alpha(1., dt) * (derivative - self.derivative)
        speed = (np.linalg.norm(self.derivative, axis=-1, keepdims=True)
                 if self.vector else np.abs(self.derivative))
        cutoff = np.minimum(self.max_cutoff, self.min_cutoff + self.beta * speed)
        self.value += _alpha(cutoff, dt) * (sample - self.value)
        self.raw = sample.copy()
        return self.value.astype(np.float32)


def expression_profile(name):
    if name.startswith(('eyeBlink', 'eyeLook')):
        return 9., 3.2, 32.
    if name.startswith('jaw') or (name.startswith('mouth') and
            not name.startswith(('mouthSmile', 'mouthFrown', 'mouthDimple'))):
        return 4.5, 1.8, 24.
    return 2.4, .9, 16.


def smooth_valid(values, valid, fps, profiles, *, vector=False, cancelled=None):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid face capture frame rate.')
    minimum, beta, maximum = np.asarray(profiles).T
    if vector:
        minimum, beta, maximum = minimum[:, None], beta[:, None], maximum[:, None]
    smoothing = _AdaptiveFilter(min_cutoff=minimum, beta=beta, max_cutoff=maximum,
                               vector=vector)
    filtered = values.copy()
    previous = None
    for count, index in enumerate(np.flatnonzero(valid)):
        if count % 64 == 0 and cancelled is not None and cancelled():
            raise InterruptedError('Face smoothing cancelled.')
        if not np.isfinite(values[index]).all():
            raise ValueError('Face tracking contains non-finite samples.')
        elapsed = 0. if previous is None else (index - previous) / fps
        filtered[index] = smoothing.update(values[index], elapsed)
        previous = index
    return filtered


def smooth_face_values(values, valid, fps, channels, *, steady_blinks=False, cancelled=None):
    smooth = smooth_valid(values, valid, fps, [expression_profile(n) for n in channels],
                          cancelled=cancelled)
    return steady_eyes(smooth, valid, fps, list(channels)) if steady_blinks else smooth


def percentile_filter_nearest(values, percentile, size):
    """1-D scipy.ndimage.percentile_filter(values, percentile, size=size, mode='nearest') for odd size."""
    rank = size - 1 if percentile == 100 else int(float(size) * percentile / 100.0)
    padded = np.pad(values, size // 2, mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    return np.partition(windows, rank, axis=-1)[:, rank]


def steady_eyes(values, valid, fps, channels):
    """Steady Blinks: both eyes blink by the less closed eye, above its resting level over the surrounding second.

    MediaPipe raises eyeBlink while the gaze is lowered and often reads one eye
    closed for long stretches. Real blinks close both eyes briefly.
    """
    index = np.flatnonzero(valid)
    if not len(index):
        return values
    eyes = [channels.index('eyeBlinkLeft'), channels.index('eyeBlinkRight')]
    blink = values[index][:, eyes].min(1)
    rest = percentile_filter_nearest(blink, 20, size=2*round(fps)+1)
    out = values.copy()
    out[index[:, None], eyes] = np.clip((blink-rest)/np.maximum(1.-rest, .1), 0., 1.)[:, None]
    return out
