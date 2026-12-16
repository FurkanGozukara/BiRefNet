# Vendored from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1: mocap/gemx_retarget.py (BODY), mocap/gemx_contact_solver.py (PARENTS, SOLVED_ROLES, surface_report), mocap/gemx_correct.py (sole_groups, sample_surface); project I/O, GPU baking and Body Contact plans dropped.
"""SOMA Native77 <-> the shared solver's 22 semantic roles, and the SOMA sole probes."""

import numpy as np

# Native SOMA names in the app's humanoid role order (mocap/gemx_retarget.py).
BODY = (
    'Hips', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftShin', 'RightShin', 'Spine2',
    'LeftFoot', 'RightFoot', 'Chest', 'LeftToeBase', 'RightToeBase', 'Neck1',
    'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm',
    'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand',
)

# Semantic role order in gemx_retarget.BODY, shared with the contact solver (mocap/gemx_contact_solver.py).
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
SOLVED_ROLES = (1, 2, 4, 5, 7, 8, 13, 14, 16, 17, 18, 19, 20, 21)


def sole_groups(vertices, rest):
    groups = []
    for ankle, toe, other in ((7, 10, 8), (8, 11, 7)):
        foot = vertices - rest[ankle]
        heading = rest[toe] - rest[ankle]
        heading[1] = 0
        length = np.linalg.norm(heading)
        if length < .02:
            raise ValueError('SOMA forefoot has no usable neutral direction.')
        heading /= length
        along = foot @ heading
        lateral = foot @ np.cross([0., 1., 0.], heading)
        other_foot = vertices - rest[other]
        mask = ((np.abs(lateral) < .65 * length) & (along > -.65 * length) & (along < 1.75 * length)
                & (foot[:, 1] < .1 * length)
                & (np.linalg.norm(foot[:, [0, 2]], axis=1) < np.linalg.norm(other_foot[:, [0, 2]], axis=1)))
        for region in (along <= .52 * length, along > .52 * length):
            ids = np.flatnonzero(mask & region)
            if len(ids) < 8:
                raise ValueError('SOMA sole surface could not be identified.')
            bottom = ids[np.argsort(vertices[ids, 1])[:max(8, len(ids)//3)]]
            groups.append((ids, bottom[:24]))
    return groups


def sample_surface(surface, groups):
    samples = np.empty((len(surface), 4, 3), np.float32)
    for start in range(0, len(surface), 32):
        stop = min(len(surface), start + 32)
        for k, (region, bottom) in enumerate(groups):
            samples[start:stop, k] = surface[start:stop, bottom].mean(1)
            samples[start:stop, k, 1] = surface[start:stop, region, 1].min(1)
    return samples


def surface_report(before, after, report, fps):
    # Evaluate the baked SOMA surface over the solver's applied intervals.
    active = np.zeros((len(before), 2), dtype=bool)
    for segment in report['segments']:
        active[segment['start']:segment['end'], segment['foot']] = True
    adjacent = active[1:] & active[:-1]
    if not adjacent.any():
        return {}
    from .contact_trajectory import support_samples, support_weights
    weights = support_weights(before, active, fps)
    result = {}
    for label, points in (('before', before), ('after', after)):
        xy = support_samples(points, weights)[..., [0, 2]]
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=2)[adjacent] * fps
        result[f'sole_speed_{label}_p95_mps'] = float(np.percentile(speed, 95))
    return result
