# Vendored from NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/common/detectors/tracks.py (primary track, gap filling, clamp, box smoothing, square crops); the SAM 3.1 person source is our own.
"""Person boxes for GEM-X: from the app's SAM 3.1 track (preferred) or our SAM 3.1 engine as a fallback.

Box policy as deployed upstream: the primary track is the person with the largest summed box area; frames
without a box take the first/last box at the clip ends and a linear interpolation inside gaps; boxes are
clamped to the image, smoothed with a 5-frame moving average and turned into square crops of
``1.2 * max(height, width / 0.75)``.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np
import torch

BBOX_ENLARGE = 1.2
SMOOTH_WINDOW = 5


def fill_boxes(boxes: np.ndarray, width: int, height: int):
    """(T,4) xyxy with NaN rows (not visible) -> (filled (T,4) float32, observed (T,) bool)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    observed = np.isfinite(b).all(1) & (b[:, 2] >= b[:, 0]) & (b[:, 3] >= b[:, 1])
    idx = np.flatnonzero(observed)
    if idx.size == 0:
        raise ValueError("No person box in the clip: track the person first (SAM 3.1) or choose another clip.")
    out = b.copy()
    t = np.arange(len(b))
    for k in range(4):
        out[:, k] = np.interp(t, idx, b[idx, k])  # ends take the first/last box, gaps are linear
    out = out.astype(np.float32)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width - 1)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height - 1)
    return out, observed


def smooth_boxes(boxes: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Replicate-padded moving average, skipped for T <= window."""
    if window <= 1 or len(boxes) <= window:
        return boxes
    values = torch.as_tensor(boxes, dtype=torch.float32)
    kernel = torch.ones(1, 1, window, dtype=values.dtype) / window
    padded = torch.nn.functional.pad(values.T.unsqueeze(1), (window // 2, window // 2), mode="replicate")
    return torch.nn.functional.conv1d(padded, kernel).squeeze(1).T.numpy()


def square_crops(boxes: np.ndarray, enlarge: float = BBOX_ENLARGE) -> np.ndarray:
    """xyxy -> (cx, cy, size) with size = enlarge * max(height, width / 0.75)."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    widths, heights = (boxes[:, 2:] - boxes[:, :2]).T
    size = np.maximum(heights, widths / 0.75) * enlarge
    return np.concatenate((centers, size[:, None]), axis=-1).astype(np.float32)


def crop_boxes(boxes: np.ndarray, width: int, height: int):
    """App boxes (T,4) xyxy/NaN -> (xyxy filled (T,4), square crops (T,3), observed (T,))."""
    filled, observed = fill_boxes(boxes, width, height)
    return filled, square_crops(smooth_boxes(filled)), observed


# SAM 3.1 mask boxes are tight; the detector boxes GEM-X was deployed with are larger. Scaling mask boxes 1.08x about
# their centre moved world joints from 71 to 40 mm (mean) of the upstream run on the squats clip
# (dev_work/mocap_gemx/REPORT.md, section 7).
MASK_BOX_SCALE = 1.08


def sam3_people_boxes(sam3, frames: Iterable[np.ndarray], num_frames: Optional[int] = None, text: str = "person",
                      max_people: int = 1, detect_every: int = 1, cancel=None,
                      progress: Optional[Callable[[float], None]] = None) -> list:
    """Track every ``text`` instance with a loaded SAM3Engine; return one (T,4) xyxy box array per person for the
    ``max_people`` largest tracks (summed mask-box area), largest first, NaN where that person is not visible.
    Boxes are scaled by MASK_BOX_SCALE about their centre (clamped later by fill_boxes)."""
    def numbered():
        for i, f in enumerate(frames):
            yield i, (f[1] if isinstance(f, tuple) else f)

    rows, area = [], {}
    for i, masks in sam3.track_video(numbered(), [{"frame_index": 0, "obj_id": 1, "text": text}],
                                     mode="all_instances", cancel=cancel, num_frames=num_frames, return_torch=True,
                                     detect_every=max(1, int(detect_every))):
        row = {}
        for oid, m in masks.items():
            m = torch.as_tensor(m)
            m = m.reshape(m.shape[-2:]) > 0.5
            ys = torch.nonzero(m.any(1)).flatten()
            if ys.numel() == 0:
                continue
            xs = torch.nonzero(m.any(0)).flatten()
            box = np.array([xs[0].item(), ys[0].item(), xs[-1].item() + 1, ys[-1].item() + 1], np.float32)
            row[int(oid)] = box
            area[int(oid)] = area.get(int(oid), 0.0) + float((box[2] - box[0]) * (box[3] - box[1]))
        rows.append(row)
        if progress is not None and num_frames:
            progress(min(1.0, (i + 1) / num_frames))
    out = []
    for oid in sorted(area, key=area.get, reverse=True)[:max(1, int(max_people))]:
        b = np.full((len(rows), 4), np.nan, np.float32)
        for t, row in enumerate(rows):
            if oid in row:
                b[t] = row[oid]
        c, half = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]) / 2 * MASK_BOX_SCALE
        out.append(np.concatenate([c - half, c + half], 1).astype(np.float32))
    return out


def sam3_person_boxes(sam3, frames: Iterable[np.ndarray], num_frames: Optional[int] = None, text: str = "person",
                      cancel=None, progress: Optional[Callable[[str, float], None]] = None) -> np.ndarray:
    """(T,4) xyxy boxes of the primary person (largest summed mask-box area), NaN where not visible."""
    step = None if progress is None else (lambda f: progress("Tracking the person (SAM 3.1)", f))
    found = sam3_people_boxes(sam3, frames, num_frames, text, 1, 1, cancel, step)
    return found[0] if found else np.full((0, 4), np.nan, np.float32)
