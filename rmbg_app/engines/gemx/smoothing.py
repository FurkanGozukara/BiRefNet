# Vendored from toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/gemx_smoothing.py (smooth_parameters; its filters live in mocap/smoothing.py).
"""Optional temporal smoothing of GEM-X body motion.

Runs on the native SOMA parameters after GEM-X inference and before the bones and surface are
evaluated. Rotations are filtered on SO(3), not as Euler angles or joint positions; the per-frame shape
and bone lengths are kept.

- Leg chains, pelvis orientation and horizontal root travel: zero-phase One Euro (forward and backward
  passes, SO(3) midpoint). Slow or still limbs get strong smoothing, fast motion little.
- Spine, neck, head, arms and hands: a light Gaussian so arm accents remain.
- Root height is not filtered.
"""
from __future__ import annotations

import numpy as np

from ...mocap.smoothing import (BETA, LEG, LEVELS, MIN_CUTOFF, ROOT_AXES, UPPER_SIGMA, _exp, _log, gaussian, one_euro,
                                one_euro_vector)

__all__ = ["LEVELS", "smooth_parameters"]


def smooth_parameters(parameters, names, level, fps):
    """Smoothed copies of global_orient, body_pose and transl.

    ``names`` are the 77 native SOMA joints with Hips first; body_pose holds the 76 joints after Hips in
    the same order. Other parameters are not used.
    """
    strength = LEVELS[level]
    names = list(names)
    if len(names) < 2 or names[0] != "Hips":
        raise ValueError("Unsupported native SOMA hierarchy for smoothing.")
    orient = np.asarray(parameters["global_orient"], np.float64)
    pose = np.asarray(parameters["body_pose"], np.float64)
    transl = np.asarray(parameters["transl"], np.float64)
    n = len(orient)
    if pose.shape != (n, 3 * (len(names) - 1)) or orient.shape != (n, 3) or transl.shape != (n, 3):
        raise ValueError("Unexpected native SOMA parameters for smoothing.")
    lower = [names.index(side + part) - 1 for side in ("Left", "Right") for part in LEG]
    upper = [j for j in range(len(names) - 1) if j not in lower]
    local = _exp(pose.reshape(n, -1, 3))
    smoothed = local.copy()
    min_cutoff, beta = MIN_CUTOFF / strength, BETA / strength
    smoothed[:, upper] = gaussian(local[:, upper], UPPER_SIGMA * strength)
    smoothed[:, lower] = one_euro(local[:, lower], fps, min_cutoff, beta)
    orient = one_euro(_exp(orient), fps, min_cutoff, beta)
    transl = transl.copy()
    transl[:, ROOT_AXES] = one_euro_vector(transl[:, ROOT_AXES], fps, min_cutoff, beta)
    return {"global_orient": _log(orient).astype(np.float32),
            "body_pose": _log(smoothed).reshape(n, -1).astype(np.float32),
            "transl": transl.astype(np.float32)}
