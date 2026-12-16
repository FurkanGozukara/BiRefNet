# Filters vendored from toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/gemx_smoothing.py and mocap/finger_smoothing.py (applied to joint-local rotations of any engine's result).
"""Engine-independent temporal smoothing, finger smoothing and frame-rate resampling of a MotionResult.

RGB MoCap's GEM-X smoothing runs on the native SOMA parameters (global_orient, body_pose, transl) before the
skeleton is evaluated. Here the same filters run on the joint-local rotations read back from the world transforms,
so they work for every engine. For a SOMA result the two are the same filter: local = C1 @ pose @ C2 with constant
bind rotations, and the SO(3) steps, speeds and midpoints are invariant under such constant factors; the Hips XZ
position is the SOMA transl XZ. Bone offsets of every frame are kept, so shapes and bone lengths do not change.

The surface (result.vertices) is re-skinned with the rig skin weights (delta linear blend skinning of the evaluated
vertices); without skin weights it is dropped (vertices=None) because it would no longer match the bones.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .result import MotionResult

# --- upstream mocap/gemx_smoothing.py (verbatim filters) -----------------------------------------------------------

# Strength multiplies the smoothing time constants.
LEVELS = {'weak': .5, 'normal': 1., 'strong': 1.5}
UPPER_SIGMA = .5  # frames at normal strength
MIN_CUTOFF = .8   # Hz at normal strength
BETA = .3         # cutoff increase per rad/s (per 0.1 m/s for root travel)
DERIVATIVE_CUTOFF = 1.
LEG = ('Leg', 'Shin', 'Foot', 'ToeBase', 'ToeEnd')
ROOT_AXES = (0, 2)  # horizontal root travel; Y stays as inferred


def _log(rotation):
    return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec().reshape(rotation.shape[:-1])


def _exp(vector):
    return Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(vector.shape + (3,))


def _relative(a, b):
    return _log(a.swapaxes(-1, -2) @ b)


def gaussian(rotation, sigma):
    """Gaussian along the first axis of [frames, ..., 3, 3]: one weighted tangent-space step per frame."""
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    frames = np.arange(len(rotation))
    mean = sum(w * _relative(rotation, rotation[np.clip(frames + k, 0, len(rotation) - 1)])
               for k, w in zip(offsets, weights))
    return rotation @ _exp(mean)


def _alpha(cutoff, fps):
    return 1 / (1 + fps / (2 * np.pi * cutoff))


def _one_euro_pass(rotation, fps, min_cutoff, beta):
    out = np.empty_like(rotation)
    value = out[0] = rotation[0]
    speed = np.zeros(rotation.shape[1:-1])
    for t in range(1, len(rotation)):
        step = _relative(value, rotation[t])
        speed += _alpha(DERIVATIVE_CUTOFF, fps) * (step * fps - speed)
        cutoff = min_cutoff + beta * np.linalg.norm(speed, axis=-1)
        value = out[t] = value @ _exp(_alpha(cutoff, fps)[..., None] * step)
    return out


def one_euro(rotation, fps, min_cutoff, beta):
    """Zero-phase One Euro on SO(3) along the first axis of [frames, ..., 3, 3]."""
    forward = _one_euro_pass(rotation, fps, min_cutoff, beta)
    backward = _one_euro_pass(rotation[::-1], fps, min_cutoff, beta)[::-1]
    return forward @ _exp(.5 * _relative(forward, backward))


def _one_euro_vector_pass(values, fps, min_cutoff, beta):
    out = np.empty_like(values)
    value = out[0] = values[0]
    speed = np.zeros_like(value)
    for t in range(1, len(values)):
        speed += _alpha(DERIVATIVE_CUTOFF, fps) * ((values[t] - value) * fps - speed)
        cutoff = min_cutoff + beta * 10 * np.linalg.norm(speed)
        value = out[t] = value + _alpha(cutoff, fps) * (values[t] - value)
    return out


def one_euro_vector(values, fps, min_cutoff, beta):
    """Filter horizontal travel without shortening the clip's net displacement."""
    time = np.linspace(0., 1., len(values))[:, None]
    travel = values[0] + time * (values[-1] - values[0])
    deviation = values - travel
    forward = _one_euro_vector_pass(deviation, fps, min_cutoff, beta)
    backward = _one_euro_vector_pass(deviation[::-1], fps, min_cutoff, beta)[::-1]
    filtered = .5 * (forward + backward)
    # Anchor the smoothed deviation at both trim edges as well.
    edge_drift = filtered[0] + time * (filtered[-1] - filtered[0])
    return travel + (filtered - edge_drift)


# --- upstream mocap/finger_smoothing.py ------------------------------------------------------------------------------

SIGMA_SECONDS = 0.05  # 1.5 frames on the standard 30 fps timeline.
TRUNCATE = 4.0


def smooth_quaternions(rotation, sigma_frames):
    """Gaussian-smooth [frames, ..., 3, 3] rotations as sign-aligned quaternions (upstream smooth_rotvecs)."""
    from scipy.ndimage import gaussian_filter1d
    shape = rotation.shape
    q = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(shape[0], -1, 4)
    flips = np.sign(np.sum(q[1:] * q[:-1], -1))
    flips[flips == 0] = 1
    q[1:] *= np.cumprod(flips, 0)[..., None]  # one hemisphere per joint before averaging
    q = gaussian_filter1d(q, sigma_frames, axis=0, mode='nearest', truncate=TRUNCATE)
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(shape)


# --- MotionResult glue ---------------------------------------------------------------------------------------------

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def local_transforms(world: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """(T, J, 4, 4) joint-to-parent transforms; joint 0 keeps its world transform."""
    world = np.asarray(world, np.float64)
    local = world.copy()
    local[:, 1:] = np.linalg.inv(world[:, parents[1:]]) @ world[:, 1:]
    return local


def forward_kinematics(local: np.ndarray, parents: np.ndarray) -> np.ndarray:
    world = np.array(local, np.float64)
    for j in range(1, world.shape[1]):
        world[:, j] = world[:, parents[j]] @ local[:, j]
    return world


def segments(result: MotionResult) -> list[tuple[int, int]]:
    """[start, end) runs of motion frames without gaps in frame_index (a person leaving the view)."""
    n = result.frames
    if result.frame_index is None or n < 2:
        return [(0, n)]
    step = np.diff(np.asarray(result.frame_index, np.int64))
    usual = max(1., float(np.median(step)))
    # Resampled motion has uneven (or repeated) source indices; only a jump of more than twice the usual step,
    # or going back in time, separates two runs.
    cuts = np.flatnonzero((step > max(2., 2 * usual)) | (step < 0)) + 1
    bounds = [0, *cuts.tolist(), n]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def reskin(result: MotionResult, world: np.ndarray) -> np.ndarray | None:
    """The result's evaluated surface moved from result.world to `world` by delta linear blend skinning.

    v' = sum_k w_k * world'[j_k] @ inv(world[j_k]) @ v. None when the result has no surface or no skin weights.
    """
    rig = result.rig
    if result.vertices is None or rig.skin_joints is None or rig.skin_weights is None:
        return None
    joints = np.asarray(rig.skin_joints, np.int64)
    weights = np.asarray(rig.skin_weights, np.float32)
    weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)
    out = np.empty_like(result.vertices, dtype=np.float32)
    for t in range(result.frames):
        delta = (np.asarray(world[t], np.float64) @ np.linalg.inv(np.asarray(result.world[t], np.float64))).astype(np.float32)
        m = np.einsum("vk,vkij->vij", weights, delta[joints])
        v = np.asarray(result.vertices[t], np.float32)
        out[t] = np.einsum("vij,vj->vi", m[:, :3, :3], v) + m[:, :3, 3]
    return out


def _lowest(world, vertices):
    return (vertices[..., 1].min(1) if vertices is not None else world[:, :, 1, 3].min(1))


def _replace(result: MotionResult, world: np.ndarray, note: dict, *, reground: bool) -> MotionResult:
    out = copy.copy(result)
    out.meta = {**result.meta, **note}
    vertices = reskin(result, world)
    world = np.array(world, np.float64)
    if reground:
        # Upstream re-grounds every smoothed take (5th percentile of the lowest surface point on the floor). Keep
        # the result's own floor instead: the same 5th percentile as before smoothing.
        shift = float(np.percentile(_lowest(result.world, result.vertices if vertices is not None else None), 5)
                      - np.percentile(_lowest(world, vertices), 5))
        world[:, :, 1, 3] += shift
        if vertices is not None:
            vertices[..., 1] += shift
        out.meta["vertical_shift_m"] = shift
    out.world = world.astype(np.float32)
    out.vertices = vertices
    if result.vertices is not None and vertices is None:
        out.meta["surface_dropped"] = "no skin weights to re-skin the surface"
    out.params = {}  # native parameters no longer describe the motion
    return out


def smooth_motion(result: MotionResult, level: str = "normal", *, reground: bool = True) -> MotionResult:
    """RGB MoCap GEM-X 'Smoothing' (Weak / Normal / Strong) on any result; returns a new MotionResult.

    Legs (Leg, Shin, Foot, ToeBase, ToeEnd), pelvis orientation and horizontal root travel: zero-phase One Euro.
    Spine, neck, head, arms, hands and fingers: light Gaussian (0.5 frame sigma at Normal). Root height: unfiltered.
    Each gap-free run of frames is filtered on its own.
    """
    if level not in LEVELS:
        raise ValueError(f"Unknown smoothing level: {level}")
    names = [str(n) for n in result.rig.names]
    parents = np.asarray(result.rig.parents, np.int64)
    if len(names) < 2 or names[0] != 'Hips':
        raise ValueError('Unsupported native SOMA hierarchy for smoothing.')
    strength = LEVELS[level]
    fps = float(result.fps)
    lower = [names.index(side + part) for side in ('Left', 'Right') for part in LEG if side + part in names]
    upper = [j for j in range(1, len(names)) if j not in lower]
    min_cutoff, beta = MIN_CUTOFF / strength, BETA / strength
    local = local_transforms(result.world, parents)
    for a, b in segments(result):
        if b - a < 2:
            continue
        rot = local[a:b, :, :3, :3]
        rot[:, upper] = gaussian(rot[:, upper], UPPER_SIGMA * strength)
        rot[:, lower] = one_euro(rot[:, lower], fps, min_cutoff, beta)
        rot[:, 0] = one_euro(rot[:, 0], fps, min_cutoff, beta)
        local[a:b, 0, ROOT_AXES, 3] = np.asarray(one_euro_vector(local[a:b, 0, ROOT_AXES, 3], fps, min_cutoff, beta))
    world = forward_kinematics(local, parents)
    return _replace(result, world, {"smoothing": level}, reground=reground)


def smooth_fingers(result: MotionResult, sigma_seconds: float = SIGMA_SECONDS) -> MotionResult:
    """RGB MoCap 'Finger Smoothing': Gaussian (0.05 s) over sign-aligned finger joint quaternions; new MotionResult."""
    names = [str(n) for n in result.rig.names]
    parents = np.asarray(result.rig.parents, np.int64)
    fingers = [j for j, n in enumerate(names) if any(k in n for k in FINGERS)]
    if not fingers or sigma_seconds <= 0:
        return result
    local = local_transforms(result.world, parents)
    for a, b in segments(result):
        if b - a >= 2:
            local[a:b, fingers, :3, :3] = smooth_quaternions(local[a:b, fingers, :3, :3], sigma_seconds * result.fps)
    return _replace(result, forward_kinematics(local, parents), {"finger_smoothing_s": sigma_seconds},
                    reground=False)


def resample(result: MotionResult, fps: float) -> MotionResult:
    """The motion at another frame rate (e.g. 30 fps <-> the video's original rate); new MotionResult.

    Joint-local rotations are slerped, local translations and the root position interpolated linearly, per gap-free
    run. frame_index becomes the nearest source video frame of each new sample. The surface is linearly interpolated
    (exact at the original samples). Native parameters are dropped.
    """
    from scipy.spatial.transform import Slerp
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("The frame rate must be positive.")
    parents = np.asarray(result.rig.parents, np.int64)
    local = local_transforms(result.world, parents)
    source_index = (np.asarray(result.frame_index, np.float64) if result.frame_index is not None
                    else np.arange(result.frames, dtype=np.float64))
    worlds, verts, index = [], [], []
    for a, b in segments(result):
        time = np.arange(b - a) / result.fps
        new = np.arange(0., time[-1] + 1e-9, 1. / fps) if b - a > 1 else np.zeros(1)
        k = np.clip(np.searchsorted(time, new, side="right") - 1, 0, max(0, b - a - 2))
        u = np.clip((new - time[k]) * result.fps, 0., 1.)[:, None] if b - a > 1 else np.zeros((1, 1))
        part = np.repeat(np.eye(4)[None, None], len(new), 0).repeat(local.shape[1], 1)
        if b - a > 1:
            for j in range(local.shape[1]):
                part[:, j, :3, :3] = Slerp(time, Rotation.from_matrix(local[a:b, j, :3, :3]))(new).as_matrix()
            nxt = np.minimum(k + 1, b - a - 1)
            part[:, :, :3, 3] = local[a:b][k, :, :3, 3] * (1 - u[:, :, None]) + local[a:b][nxt, :, :3, 3] * u[:, :, None]
            if result.vertices is not None:
                verts.append(result.vertices[a:b][k] * (1 - u[:, :, None]) + result.vertices[a:b][nxt] * u[:, :, None])
            index.append(np.rint(np.interp(new, time, source_index[a:b])).astype(np.int64))
        else:
            part[:] = local[a:b]
            if result.vertices is not None:
                verts.append(result.vertices[a:b])
            index.append(source_index[a:b].astype(np.int64))
        worlds.append(forward_kinematics(part, parents))
    out = copy.copy(result)
    out.world = np.concatenate(worlds).astype(np.float32)
    out.vertices = np.concatenate(verts).astype(np.float32) if result.vertices is not None else None
    out.frame_index = np.concatenate(index)
    out.fps = fps
    out.params = {}
    boxes = result.person.get("boxes") if isinstance(result.person, dict) else None
    if boxes is not None and len(boxes) == result.frames:
        lookup = {int(f): i for i, f in enumerate(source_index)}
        nearest = np.searchsorted(source_index, out.frame_index).clip(0, result.frames - 1)
        out.person = {**result.person, "boxes": np.asarray(boxes)[[lookup.get(int(f), int(n)) for f, n in
                                                                    zip(out.frame_index, nearest)]]}
    cam = result.camera.get("world_to_cam") if isinstance(result.camera, dict) else None
    if cam is not None and np.ndim(cam) == 3 and len(cam) == result.frames:
        nearest = np.searchsorted(source_index, out.frame_index).clip(0, result.frames - 1)
        out.camera = {**result.camera, "world_to_cam": np.asarray(cam)[nearest]}
    out.meta = {**result.meta, "resampled_from_fps": float(result.fps)}
    return out
