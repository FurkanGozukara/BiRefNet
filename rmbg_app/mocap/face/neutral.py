# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_neutral.py; face_neutral.json storage replaced by FaceTrack.neutral_frame.
"""Per-person neutral-frame calibration (Set Neutral); captured face arrays stay untouched."""
import numpy as np

from .data import FaceTrack


def set_neutral(track: FaceTrack, frame) -> FaceTrack:
    """Return the track with `frame` as its neutral expression (None resets). The frame needs a fresh detection."""
    if frame is None:
        return track.replace(neutral_frame=None)
    if (isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer))
            or not 0 <= frame < track.frames or not bool(track.valid[frame])):
        raise ValueError('Choose a frame where this person’s face was tracked successfully.')
    return track.replace(neutral_frame=int(frame))


def relative_values(values, frame):
    baseline = values[frame]
    # Keep the usable [neutral, full expression] range. Near-saturated neutral
    # channels have little usable information; cap gain to avoid huge noise.
    return np.clip((values - baseline) / np.maximum(1. - baseline, .1), 0., 1.)


def expression_values(track: FaceTrack, *, smooth, cancelled=None):
    """(T, 52) export/playback weights: Smooth Face (One Euro, Steady Blinks) then the neutral calibration."""
    from .smoothing import smooth_face_values

    values = track.coeffs
    if smooth and not track.smoothed:
        values = smooth_face_values(values, track.valid, float(track.fps), track.channels,
                                    steady_blinks=track.options.get('steady_blinks', False), cancelled=cancelled)
    frame = track.neutral_frame
    return relative_values(values, frame) if frame is not None else values


def smooth_face(track: FaceTrack, *, steady_blinks=None, cancelled=None) -> FaceTrack:
    """One Euro per channel (RGB MoCap Smooth Face); Steady Blinks from the track options unless given."""
    from .smoothing import smooth_face_values

    if track.smoothed:
        return track
    options = dict(track.options)
    if steady_blinks is not None:
        options['steady_blinks'] = bool(steady_blinks)
    values = smooth_face_values(track.coeffs, track.valid, float(track.fps), track.channels,
                                steady_blinks=options['steady_blinks'], cancelled=cancelled)
    return track.replace(coeffs=values.astype(np.float32), options=options, smoothed=True)
