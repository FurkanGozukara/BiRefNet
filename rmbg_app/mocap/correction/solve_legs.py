# Ported from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: third_party/KimodoMotionCorrection/src/cpp/AnimProcessing/RGBMoCapAnatomical.h (RGBMoCap::SolveLegs) and the anatomical branch of src/cpp/BindingsPython.cpp (correct_motion), to numpy, vectorised over frames.
"""Analytic anatomical leg IK: hip swing + knee flexion about a fixed knee axis; the ankle world rotation is kept.

RGB MoCap calls the native Kimodo module's ``correct_motion`` with every keyframe mask zero and ``anatomical_axes``
given. In that mode the generic Kimodo ``CorrectMotion`` runs with an empty contact list and no pins (root and
rotations come back unchanged), the rotations are reset to the source values, and ``SolveLegs`` is the final solver.
``correct_motion`` below is that call: same arguments, same in-place outputs, same metrics. Math in float64, public
motion in float32, quaternions scalar-first, exactly like the C++ (Eigen) code.
"""
import math

import numpy as np

# The vendored correction.correct_arrays checks this marker exactly like the native module.
rgb_mocap_anatomical_version = 1

FLEX_LIMIT = 160. * math.pi / 180.


def quat_to_matrix(q):
    """Eigen Quaterniond::toRotationMatrix for (..., 4) scalar-first unit quaternions (float64)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    tx, ty, tz = 2 * x, 2 * y, 2 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - (tyy + tzz)
    m[..., 0, 1] = txy - twz
    m[..., 0, 2] = txz + twy
    m[..., 1, 0] = txy + twz
    m[..., 1, 1] = 1 - (txx + tzz)
    m[..., 1, 2] = tyz - twx
    m[..., 2, 0] = txz - twy
    m[..., 2, 1] = tyz + twx
    m[..., 2, 2] = 1 - (txx + tyy)
    return m


def matrix_to_quat(m):
    """Eigen Quaterniond(Matrix3d) (Shepperd branch choice, no sign canonicalisation), then normalize(); (..., 4) wxyz."""
    m = np.asarray(m, np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))  # x, y, z, w (Eigen coeffs order)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    pos = trace > 0
    if pos.any():
        mm = m[pos]
        t = np.sqrt(trace[pos] + 1.)
        q[pos, 3] = .5 * t
        t = .5 / t
        q[pos, 0] = (mm[:, 2, 1] - mm[:, 1, 2]) * t
        q[pos, 1] = (mm[:, 0, 2] - mm[:, 2, 0]) * t
        q[pos, 2] = (mm[:, 1, 0] - mm[:, 0, 1]) * t
    rest = np.flatnonzero(~pos)
    if len(rest):
        mm = m[rest]
        i = np.where(mm[:, 1, 1] > mm[:, 0, 0], 1, 0)
        i = np.where(mm[:, 2, 2] > mm[np.arange(len(rest)), i, i], 2, i)
        for which in (0, 1, 2):
            sel = i == which
            if not sel.any():
                continue
            rows, s = rest[sel], mm[sel]
            j, k = (which + 1) % 3, (which + 2) % 3
            t = np.sqrt(s[:, which, which] - s[:, j, j] - s[:, k, k] + 1.)
            q[rows, which] = .5 * t
            t = .5 / t
            q[rows, 3] = (s[:, k, j] - s[:, j, k]) * t
            q[rows, j] = (s[:, j, which] + s[:, which, j]) * t
            q[rows, k] = (s[:, k, which] + s[:, which, k]) * t
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q[:, [3, 0, 1, 2]].reshape(shape + (4,))


def angle_axis_matrix(angle, axis):
    """Eigen AngleAxisd(angle, axis).toRotationMatrix() for (n,) angles about one unit axis."""
    axis = np.asarray(axis, np.float64)
    sin_axis = np.sin(angle)[:, None] * axis
    c = np.cos(angle)
    cos1_axis = (1. - c)[:, None] * axis
    res = np.empty((len(angle), 3, 3))
    tmp = cos1_axis[:, 0] * axis[1]
    res[:, 0, 1] = tmp - sin_axis[:, 2]
    res[:, 1, 0] = tmp + sin_axis[:, 2]
    tmp = cos1_axis[:, 0] * axis[2]
    res[:, 0, 2] = tmp + sin_axis[:, 1]
    res[:, 2, 0] = tmp - sin_axis[:, 1]
    tmp = cos1_axis[:, 1] * axis[2]
    res[:, 1, 2] = tmp - sin_axis[:, 0]
    res[:, 2, 1] = tmp + sin_axis[:, 0]
    for d in range(3):
        res[:, d, d] = cos1_axis[:, d] * axis[d] + c
    return res


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-10, v / np.where(n > 1e-10, n, 1.), np.array([0., 1., 0.]))


def align(a, b):
    """RGBMoCap::Align, vectorised: proper shortest rotation taking (n, 3) a onto b."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    d = np.clip((a * b).sum(-1), -1., 1.)
    skew = np.zeros((len(a), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2] = -v[:, 2], v[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = v[:, 2], -v[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -v[:, 1], v[:, 0]
    out = np.eye(3) + skew + skew @ skew / np.maximum(1. + d, 1e-10)[:, None, None]
    for n in np.flatnonzero(d < -1. + 1e-8):
        i = int(np.argmin(np.abs(a[n])))
        axis = _unit(np.cross(a[n], np.eye(3)[i]))
        out[n] = 2. * np.outer(axis, axis) - np.eye(3)
    return out


def solve_legs(q, roots, source, targets, contacts, parents, offsets, axes, left_ankle, right_ankle, threshold):
    """RGBMoCap::SolveLegs for all frames at once.

    q: (T, J, 4) float32 output rotations (scalar-first), written in place on the solved hip/knee/ankle entries.
    roots (T, 3), source (T, J, 4) source rotations, targets (T, 2, 3) ankle goals (left, right), contacts (T, 4)
    (columns 0 and 2: left / right foot), parents (J,), offsets (J, 3) rest offsets to the parent, axes (2, 3) unit
    knee axes in the femur frame. Returns {'max_delta', 'max_flex'} in radians.
    """
    frames, joints = q.shape[:2]
    src = np.asarray(source, np.float64).reshape(frames, joints, 4)
    norm = np.linalg.norm(src, axis=-1)
    if not np.isfinite(src).all() or (norm < 1e-8).any():
        raise ValueError('Invalid anatomical source quaternion')
    local = quat_to_matrix(src / norm[..., None])
    offsets = np.asarray(offsets, np.float64)
    roots = np.asarray(roots, np.float64).reshape(frames, 3)
    targets = np.asarray(targets, np.float64).reshape(frames, 2, 3)
    contacts = np.asarray(contacts, np.float64).reshape(frames, 4)
    world = np.empty_like(local)
    pos = np.empty((frames, joints, 3))
    for j in range(joints):
        p = parents[j]
        if p < 0:
            world[:, j], pos[:, j] = local[:, j], roots
        else:
            world[:, j] = world[:, p] @ local[:, j]
            pos[:, j] = pos[:, p] + world[:, p] @ offsets[j]
    stats = dict(max_delta=0., max_flex=0.)
    for foot in range(2):
        ids = np.flatnonzero(contacts[:, 2 * foot] > threshold)
        if not len(ids):
            continue
        ankle = left_ankle if foot == 0 else right_ankle
        knee = parents[ankle]
        hip = parents[knee]
        parent = parents[hip]
        upper, lower, axis = offsets[knee], offsets[ankle], np.asarray(axes[foot], np.float64)
        v = local[ids, knee] @ lower
        dot = v @ axis
        a = (v - axis * dot[:, None]) @ upper
        b = np.cross(axis, v) @ upper
        target = targets[ids, foot]
        if not np.isfinite(target).all():
            raise ValueError('Non-finite anatomical contact target')
        delta = target - pos[ids, hip]
        desired = .5 * ((delta * delta).sum(1) - upper @ upper - lower @ lower) - (upper @ axis) * dot
        flex = np.minimum(np.arccos(np.clip(desired / np.maximum(np.hypot(a, b), 1e-12), -1., 1.)), FLEX_LIMIT)
        increment = np.arctan2(b, a) + flex
        knee_local = angle_axis_matrix(increment, axis) @ local[ids, knee]
        end = upper + knee_local @ lower
        hip_world = align(np.einsum('tij,tj->ti', world[ids, hip], end), delta) @ world[ids, hip]
        result = (world[ids, parent].swapaxes(-1, -2) @ hip_world, knee_local,
                  (hip_world @ knee_local).swapaxes(-1, -2) @ world[ids, ankle])
        for joint, matrix in zip((hip, knee, ankle), result):
            value = matrix_to_quat(matrix)
            if not np.isfinite(value).all():
                raise ValueError('Non-finite anatomical IK output')
            q[ids, joint] = value.astype(np.float32)
        stats['max_delta'] = max(stats['max_delta'], float(np.abs(increment).max()))
        stats['max_flex'] = max(stats['max_flex'], float(flex.max()))
    return stats


def correct_motion(rootTranslations, jointRotations, rootTranslationsTarget, jointRotationsTarget,
                   fullPoseMask, leftHandMask, rightHandMask, leftFootMask, rightFootMask, rootMask,
                   contacts, joint_parents, joint_ref_translations, joint_ref_rotations,
                   left_hand_idx, right_hand_idx, left_foot_idx, right_foot_idx, contact_threshold,
                   root_margin, has_double_ankle_joints, contact_targets=None, anatomical_axes=None):
    """The native binding's anatomical mode. ``jointRotations`` (flat float32, scalar-first) is updated in place;
    ``rootTranslations`` stays as given (the generic stage has no constraints in this mode)."""
    parents = [int(p) for p in joint_parents]
    joints = len(parents)
    if len(joint_ref_translations) != joints or len(joint_ref_rotations) != joints:
        raise ValueError('correct_motion: joint_parents and joint_ref_* must have the same size')
    if min(left_hand_idx, right_hand_idx, left_foot_idx, right_foot_idx) < 0 or max(
            left_hand_idx, right_hand_idx, left_foot_idx, right_foot_idx) >= joints:
        raise ValueError('correct_motion: hand / foot indices out of range')
    masks = [np.asarray(m, np.float32).reshape(-1) for m in
             (fullPoseMask, leftHandMask, rightHandMask, leftFootMask, rightFootMask, rootMask)]
    frames = masks[0].size
    contacts = np.asarray(contacts, np.float32).reshape(-1)
    if frames < 2 or contacts.size != 4 * frames:
        raise ValueError('Expected at least two frames and four contacts per frame')
    if anatomical_axes is None or np.asarray(anatomical_axes).size == 0:
        raise NotImplementedError('Only the RGB MoCap anatomical mode of correct_motion is ported.')
    targets = np.asarray(contact_targets, np.float32).reshape(-1) if contact_targets is not None else np.zeros(0)
    axes = np.asarray(anatomical_axes, np.float64).reshape(-1)
    if axes.size != 6 or targets.size != 6 * frames or has_double_ankle_joints:
        raise ValueError('Anatomical contacts require two axes, explicit targets and a single ankle chain')
    if any(m.size != frames for m in masks):
        raise ValueError('correct_motion: all masks must have the same size')
    # Reference offsets pass through float like the native default pose.
    offsets = np.asarray(joint_ref_translations, np.float32).astype(np.float64)
    for j, p in enumerate(parents):
        if (j == 0 and p != -1) or (j > 0 and not 0 <= p < j):
            raise ValueError('Anatomical parents must be topologically ordered with one root')
    if not np.isfinite(offsets).all():
        raise ValueError('Non-finite anatomical rest offset')
    axes = axes.reshape(2, 3)
    for foot in range(2):
        ankle = left_foot_idx if foot == 0 else right_foot_idx
        knee = parents[ankle]
        hip = parents[knee] if knee > 0 else -1
        if (not np.isfinite(axes[foot]).all() or abs(np.linalg.norm(axes[foot]) - 1.) > 1e-5 or hip <= 0
                or np.linalg.norm(offsets[knee]) < 1e-6 or np.linalg.norm(offsets[ankle]) < 1e-6):
            raise ValueError('Invalid anatomical knee axis or leg chain')
    pairs = contacts.reshape(frames, 4)
    if any(m.any() for m in masks) or pairs[:, 1].any() or pairs[:, 3].any():
        raise ValueError('Anatomical contacts cannot silently override generic keyframe or toe constraints')
    rotations = np.asarray(jointRotations)
    if rotations.dtype != np.float32 or rotations.size != 4 * joints * frames:
        raise ValueError('correct_motion: jointRotations must be float32 with 4 values per joint and frame')
    source = rotations.reshape(frames, joints, 4).astype(np.float64)
    if not np.isfinite(source).all() or (np.sum(source * source, axis=-1) < 1e-16).any():
        raise ValueError('Non-finite or zero anatomical source rotation')
    roots = np.asarray(rootTranslations, np.float32).reshape(-1)
    if roots.size != 3 * frames or not np.isfinite(roots).all():
        raise ValueError('correct_motion: rootTranslations has the wrong size or non-finite values')
    if not np.isfinite(targets).all():
        raise ValueError('Non-finite anatomical contact target')
    if not np.isfinite(contacts).all() or (contacts < 0).any() or (contacts > 1).any():
        raise ValueError('Invalid anatomical contact probability')
    output = rotations.reshape(frames, joints, 4)
    if not np.shares_memory(output, rotations):
        raise ValueError('correct_motion: jointRotations must be a writable contiguous array')
    result = solve_legs(output, roots, source, targets, contacts, parents, offsets, axes,
                        left_foot_idx, right_foot_idx, float(np.float32(contact_threshold)))
    return {'max_added_knee_off_axis_deg': 0.,
            'max_added_knee_rotation_deg': result['max_delta'] * 180. / math.pi,
            'max_corrected_knee_flex_deg': result['max_flex'] * 180. / math.pi}
