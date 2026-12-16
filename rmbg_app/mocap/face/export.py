# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/face_export.py; project/take plumbing replaced by FaceTrack + export timeline arguments.
"""Face exports: Unreal Live Link Face CSV (iOS ARKit recording layout) and the RGB MoCap Face .txt (tab-separated)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .data import FaceTrack
from .neutral import expression_values

# iOS Live Link Face ARKit recording column order.
LIVE_LINK_CHANNELS = '''eyeBlinkLeft eyeLookDownLeft eyeLookInLeft eyeLookOutLeft
eyeLookUpLeft eyeSquintLeft eyeWideLeft eyeBlinkRight eyeLookDownRight eyeLookInRight
eyeLookOutRight eyeLookUpRight eyeSquintRight eyeWideRight jawForward jawRight jawLeft
jawOpen mouthClose mouthFunnel mouthPucker mouthRight mouthLeft mouthSmileLeft
mouthSmileRight mouthFrownLeft mouthFrownRight mouthDimpleLeft mouthDimpleRight
mouthStretchLeft mouthStretchRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthPressLeft mouthPressRight mouthLowerDownLeft mouthLowerDownRight
mouthUpperUpLeft mouthUpperUpRight browDownLeft browDownRight browInnerUp browOuterUpLeft
browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight noseSneerLeft noseSneerRight
tongueOut'''.split()
LIVE_LINK_ROTATIONS = ('HeadYaw', 'HeadPitch', 'HeadRoll', 'LeftEyeYaw', 'LeftEyePitch',
                       'LeftEyeRoll', 'RightEyeYaw', 'RightEyePitch', 'RightEyeRoll')
LIVE_LINK_HEADER = ('Timecode', 'BlendShapeCount',
                    *(name[0].upper() + name[1:] for name in LIVE_LINK_CHANNELS),
                    *LIVE_LINK_ROTATIONS)
FORMATS = {'livelink_csv': '.csv', 'txt': '.txt'}


class _Timeline:
    """Export timeline over a face capture (RGB MoCap take manifest + FaceArchive.resolve)."""

    def __init__(self, track: FaceTrack, fps=None, frames=None, start_seconds=None):
        self.track = track
        self.fps = float(track.fps if fps is None else fps)
        self.start = float(track.start_seconds if start_seconds is None else start_seconds)
        self.frames = int(round(track.frames * self.fps / track.fps) if frames is None else frames)
        self.held = track.held

    def resolve(self, frame):
        now = self.start + frame / self.fps
        index = round((now - self.track.start_seconds) * self.track.fps)
        if not 0 <= index < len(self.held):
            return -1, index
        return int(self.held[index]), index


def expression_frames(timeline, filtered):
    for frame in range(timeline.frames):
        sample, source = timeline.resolve(frame)
        weights = None
        if sample >= 0:
            weights = filtered[sample]
        yield frame, sample, source, weights


def write_txt(stream, timeline, offset, leading, name, filtered):
    fps = timeline.fps
    track = timeline.track
    stream.write('# rgbmocap_face_v1\n')
    stream.write('# channels=ARKit52; tongueOut=unsupported_zero\n')
    stream.write('# frame_origin=0; timestamps=seconds; missing_values=empty\n')
    stream.write('# state=tracked,held,missing,reference\n')
    stream.write('# person='+json.dumps(name, ensure_ascii=False)+'\n')
    stream.write(f'# fps={fps:.9f}; capture_fps={track.fps}; capture_start={track.start_seconds:.9f}\n')
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerow(['export_frame', 'export_seconds', 'source_frame', 'source_seconds',
                     'state', 'last_detected_source_frame', *track.channels])
    for index in range(offset - leading, offset):
        writer.writerow([index, f'{index/fps:.9f}', '', '', 'reference', '', *([0.]*52)])
    for frame, sample, source, weights in expression_frames(timeline, filtered):
        label = 'missing' if sample < 0 else 'tracked' if sample == source else 'held'
        coeff = ['']*52 if weights is None else [f'{v:.7f}' for v in weights]
        writer.writerow([frame+offset, f'{(frame+offset)/fps:.9f}', source,
                         f'{timeline.start+frame/fps:.9f}', label, sample if sample >= 0 else '', *coeff])


def live_link_timecode(frame, fps):
    # Unreal infers 30 or 60 fps from the frame field. Express export times
    # on a 30 fps clock, with subframes so other export rates keep their timing.
    seconds, subframes = divmod(round(frame * 30_000 / fps), 30_000)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    frames, fraction = divmod(subframes, 1000)
    return f'{hours:02}:{minutes:02}:{seconds:02}:{frames:02}.{fraction:03}'


def write_live_link_csv(stream, timeline, offset, leading, filtered):
    fps = timeline.fps
    channels = [timeline.track.channels.index(name) for name in LIVE_LINK_CHANNELS]
    empty = (0,) * len(channels)
    rotations = (0,) * len(LIVE_LINK_ROTATIONS)
    count = len(channels) + len(rotations)
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(LIVE_LINK_HEADER)
    for index in range(offset - leading, offset):
        writer.writerow([live_link_timecode(index, fps), count, *empty, *rotations])
    for frame, _, _, weights in expression_frames(timeline, filtered):
        values = empty if weights is None else [f'{weights[index]:.7f}' for index in channels]
        writer.writerow([live_link_timecode(frame + offset, fps), count, *values, *rotations])


def hold_missing(rows, width):
    if all(row is None for row in rows):
        raise ValueError('No face was tracked for this person.')
    held = next(row for row in rows if row is not None)
    out = np.empty((len(rows), width), np.float32)
    for frame, row in enumerate(rows):
        held = held if row is None else row
        out[frame] = held
    return out


def character_weights(track: FaceTrack, *, smooth=True, fps=None, frames=None):
    """(N, 52) ARKit weights for every export frame (shape-key baking, preview, streaming).

    A missed face holds its last value; frames before the first face hold the first.
    """
    timeline = _Timeline(track, fps, frames)
    filtered = expression_values(track, smooth=smooth)
    rows = [weights for *_, weights in expression_frames(timeline, filtered)]
    return track.channels, hold_missing(rows, len(track.channels))


def face_path(motion_path, fmt='livelink_csv', suffix='_face'):
    """RGB MoCap sidecar name beside a motion export: <motion stem>_face.csv / .txt."""
    motion_path = Path(motion_path)
    return motion_path.with_name(motion_path.stem + suffix + FORMATS[fmt])


def export_face(track: FaceTrack, path, fmt='livelink_csv', *, smooth=True, start_frame=0, leading_frames=0,
                name='Person 1', fps=None, frames=None, overwrite=True) -> Path:
    """Write one face file. Returns the written path.

    fmt: "livelink_csv" (Unreal Live Link Face CSV; held expression through gaps, zeros before the first face and
    for leading frames) or "txt" (RGB MoCap Face .txt: per-frame state, source frame/time, blank when missing).
    smooth: Smooth Face (One Euro per channel + Steady Blinks if the track has it on); the neutral frame applies
    either way. start_frame: export frame of the first written row (combined-scene offset). leading_frames:
    reference rows (zero expression) before the motion, matching a body export's leading rest frame.
    fps / frames: export timeline rate and length when the motion export differs from the capture.
    """
    from ..export import _atomic

    if fmt not in FORMATS:
        raise ValueError(f'Unknown face export format: {fmt}')
    if int(start_frame) < 0 or int(leading_frames) < 0:
        raise ValueError('start_frame and leading_frames must be >= 0.')
    track.validate()
    timeline = _Timeline(track, fps, frames)
    filtered = expression_values(track, smooth=smooth)
    leading = int(leading_frames)
    offset = int(start_frame) + leading

    def write(tmp):
        with open(tmp, 'w', encoding='utf8', newline='') as stream:
            if fmt == 'livelink_csv':
                write_live_link_csv(stream, timeline, offset, leading, filtered)
            else:
                write_txt(stream, timeline, offset, leading, name, filtered)

    return _atomic(path, write, overwrite)
