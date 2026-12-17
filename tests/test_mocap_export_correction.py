"""Motion Correction (rmbg_app.mocap.correction), fast CPU tests on small synthetic SOMA-like motions.

The numpy SolveLegs port is checked on its own (reachable goals are met, the knee only turns about its anatomical
axis, the ankle keeps its world rotation); correct() is checked on a sliding stance (joints-only and surface sole
probes, Flat Ground / Multi Level, palm lock, Stay in Place): stance sliding drops, the output is rigid and finite,
the input is untouched and the report is JSON-safe. The upstream (native module) reference check runs on auk.
"""
import copy
import json
import math

import numpy as np
import pytest

from rmbg_app.mocap.correction import solve_legs as SL
from rmbg_app.mocap.correction.soma_contacts import BODY, PARENTS
from rmbg_app.mocap.result import MotionResult, SomaRig

# Rest positions (metres, Y-up, facing +Z) of the 22 solver roles of a small humanoid.
REST = {
    'Hips': (0, .95, 0), 'LeftLeg': (.09, .9, 0), 'RightLeg': (-.09, .9, 0), 'Spine1': (0, 1.05, 0),
    'LeftShin': (.09, .5, .01), 'RightShin': (-.09, .5, .01), 'Spine2': (0, 1.18, 0),
    'LeftFoot': (.09, .08, 0), 'RightFoot': (-.09, .08, 0), 'Chest': (0, 1.3, 0),
    'LeftToeBase': (.1, .025, .13), 'RightToeBase': (-.1, .025, .13), 'Neck1': (0, 1.5, 0),
    'LeftShoulder': (.05, 1.45, 0), 'RightShoulder': (-.05, 1.45, 0), 'Head': (0, 1.62, 0),
    'LeftArm': (.18, 1.45, 0), 'RightArm': (-.18, 1.45, 0), 'LeftForeArm': (.45, 1.45, 0),
    'RightForeArm': (-.45, 1.45, 0), 'LeftHand': (.7, 1.45, 0), 'RightHand': (-.7, 1.45, 0),
}


def _rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    angle = np.asarray(angle, float)[..., None, None]
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _random_rotations(rng, n):
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return SL.quat_to_matrix(q)


def _foot_mesh(rest_pos):
    """A sole slab per foot (heel half on the ankle, front half on the toe) plus a few hip vertices."""
    points, joints = [], []
    for ankle, toe in ((7, 10), (8, 11)):
        a, t = rest_pos[ankle], rest_pos[toe]
        for along in np.linspace(-.04, .2, 13):
            for lateral in np.linspace(-.04, .04, 5):
                for y in (0., .03):
                    points.append([a[0] + lateral, y, a[2] + along])
                    joints.append(ankle if along <= .52 * (t[2] - a[2]) else toe)
    for x in np.linspace(-.15, .15, 7):
        points.append([x, .95, 0.])
        joints.append(0)
    return np.asarray(points, np.float32), np.asarray(joints, np.int16)[:, None]


def make_result(frames=90, fps=30., speed=.025, skin=True, seed=0):
    """Standing actor with slightly bent, wobbling knees whose root drifts forward: both soles skate (net drift below
    the 0.12 m anchor split, so the solver sees one stance per foot rather than travel)."""
    rng = np.random.default_rng(seed)
    names = list(BODY)
    parents = np.array(PARENTS, np.int32)
    rest_pos = np.array([REST[n] for n in names], np.float64)
    orient = _random_rotations(rng, len(names))  # non-trivial rest orientations, like SOMA's bind frames
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    rest[:, :3, :3], rest[:, :3, 3] = orient, rest_pos
    t = np.arange(frames) / fps
    delta = np.broadcast_to(np.eye(3), (frames, len(names), 3, 3)).copy()
    for side, s in ((1, 1), (2, -1)):
        delta[:, side] = _rot([1, 0, 0], -.2 + .02 * np.sin(2 * np.pi * t))   # hip flexion
        delta[:, side + 3] = _rot([1, 0, 0], .4 + .03 * np.sin(2 * np.pi * t))  # knee bend
        delta[:, side + 6] = _rot([1, 0, 0], -.2)                              # ankle
        delta[:, 16 + side - 1] = _rot([0, 0, 1], -s * 1.1)                    # arms down
    root = np.stack([.01 * np.sin(np.pi * t), rest_pos[0, 1] - .06 + .01 * np.cos(2 * np.pi * t), speed * t], 1)
    glob = np.empty_like(delta)
    pos = np.empty((frames, len(names), 3))
    for j, p in enumerate(parents):
        if p < 0:
            glob[:, j], pos[:, j] = delta[:, j], root
        else:
            glob[:, j] = glob[:, p] @ delta[:, j]
            pos[:, j] = pos[:, p] + np.einsum('tij,j->ti', glob[:, p], rest_pos[j] - rest_pos[p])
    world = np.zeros((frames, len(names), 4, 4))
    world[..., :3, :3], world[..., :3, 3], world[..., 3, 3] = glob @ orient, pos, 1
    ends = np.zeros((len(names), 3), np.float32)
    ends[[10, 11]] = (0, -.01, .05)
    vertices = skin_joints = skin_weights = None
    faces = np.zeros((0, 3), np.uint32)
    if skin:
        points, skin_joints = _foot_mesh(rest_pos)
        skin_weights = np.ones(skin_joints.shape, np.float32)
        delta_world = world @ np.linalg.inv(rest)
        m = delta_world[:, skin_joints[:, 0].astype(int)]
        vertices = (np.einsum('tvij,vj->tvi', m[..., :3, :3], points) + m[..., :3, 3]).astype(np.float32)
    rig = SomaRig(np.array(names), parents, rest.astype(np.float32), ends, faces, skin_joints, skin_weights)
    result = MotionResult(rig=rig, world=world.astype(np.float32), fps=fps, vertices=vertices,
                          frame_index=np.arange(frames), params={'transl': np.zeros((frames, 3), np.float32)},
                          meta={'engine': 'synthetic'})
    result.validate()
    return result


# ---- SolveLegs (pure numpy) -----------------------------------------------------------------------------------------

def _leg_setup(rng, frames):
    SOLVER_PARENTS = PARENTS  # == correction.PARENTS (checked in test_solver_layouts_agree), without importing scipy
    rest = np.array([REST[n] for n in BODY], np.float64)
    offsets = rest.copy()
    for j in range(1, 22):
        offsets[j] -= rest[SOLVER_PARENTS[j]]
    axes = np.stack([SL.align(np.array([[0., -1, 0]]), (rest[k] - rest[h])[None])[0] @ np.array([1., 0, 0])
                     for h, k in ((1, 4), (2, 5))])
    q = rng.standard_normal((frames, 22, 4)) * [1, .15, .15, .15] + [3, 0, 0, 0]
    q[:, [4, 5]] = np.c_[np.cos(.3 * np.ones(frames)), np.sin(.3 * np.ones(frames)), np.zeros(frames), np.zeros(frames)][:, None]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    roots = rng.standard_normal((frames, 3)) * .1 + rest[0]
    return np.array(SOLVER_PARENTS), offsets, axes, q.astype(np.float32), roots.astype(np.float32)


def _fk(parents, offsets, roots, q):
    q = np.asarray(q, np.float64)
    local = SL.quat_to_matrix(q / np.linalg.norm(q, axis=-1, keepdims=True))
    world = np.empty_like(local)
    pos = np.empty(q.shape[:2] + (3,))
    for j, p in enumerate(parents):
        if p < 0:
            world[:, j], pos[:, j] = local[:, j], roots
        else:
            world[:, j] = world[:, p] @ local[:, j]
            pos[:, j] = pos[:, p] + world[:, p] @ offsets[j]
    return pos, world, local


def _angle(a, b):
    """Rotation angle (rad) between two stacks of rotation matrices (chordal form: exact enough for small angles)."""
    chord = np.linalg.norm(a - b, axis=(-2, -1)) / (2 * math.sqrt(2))
    return 2 * np.arcsin(np.clip(chord, 0, 1))


def test_solve_legs_reaches_reachable_targets_about_the_knee_axis():
    rng = np.random.default_rng(1)
    frames = 64
    parents, offsets, axes, q, roots = _leg_setup(rng, frames)
    pos, world, local = _fk(parents, offsets, roots, q)
    targets = np.empty((frames, 2, 3))
    for foot, (hip, knee) in enumerate(((1, 4), (2, 5))):
        # A reachable goal: the leg with another knee angle about the axis, swung by a random hip rotation.
        bend = np.stack([SL.angle_axis_matrix(np.array([a]), axes[foot])[0] for a in rng.uniform(-.3, .9, frames)])
        swing = np.stack([SL.angle_axis_matrix(np.array([a]), v / np.linalg.norm(v))[0]
                          for a, v in zip(rng.uniform(0, .5, frames), rng.standard_normal((frames, 3)))])
        knee_local = bend @ local[:, knee]
        end = offsets[knee] + knee_local @ offsets[knee + 3]
        targets[:, foot] = pos[:, hip] + np.einsum('tij,tj->ti', swing @ world[:, hip], end)
    contacts = np.zeros((frames, 4), np.float32)
    contacts[::2, 0] = 1
    contacts[:, 2] = 1
    out = q.copy()
    stats = SL.solve_legs(out, roots, q, targets.astype(np.float32), contacts, parents, offsets, axes, 7, 8, .5)
    new_pos, new_world, new_local = _fk(parents, offsets, roots, out)
    for foot, (knee, ankle) in enumerate(((4, 7), (5, 8))):
        on = contacts[:, 2 * foot] > .5
        assert np.abs(new_pos[on, ankle] - targets[on, foot].astype(np.float32)).max() < 2e-5
        # The added knee rotation turns about the anatomical axis only.
        added = new_local[on, knee] @ local[on, knee].swapaxes(-1, -2)
        assert np.abs(added @ axes[foot] - axes[foot]).max() < 1e-5
        # The ankle keeps its world rotation.
        assert _angle(new_world[on, ankle], world[on, ankle]).max() < 1e-5
    # Frames without a contact and every other joint keep the exact source values.
    assert np.array_equal(out[1::2, [1, 4, 7]], q[1::2, [1, 4, 7]])
    untouched = [j for j in range(22) if j not in (1, 2, 4, 5, 7, 8)]
    assert np.array_equal(out[:, untouched], q[:, untouched])
    assert 0 < stats['max_flex'] <= SL.FLEX_LIMIT + 1e-12


def test_solve_legs_quaternion_helpers_round_trip():
    rng = np.random.default_rng(2)
    m = _random_rotations(rng, 500)
    m[:4] = [np.diag([1., -1, -1]), np.diag([-1., 1, -1]), np.diag([-1., -1, 1]), np.eye(3)]  # every Shepperd branch
    q = SL.matrix_to_quat(m)
    assert np.abs(np.linalg.norm(q, axis=1) - 1).max() < 1e-12
    assert np.abs(SL.quat_to_matrix(q) - m).max() < 1e-12
    a = rng.standard_normal((200, 3))
    b = rng.standard_normal((200, 3))
    b[0] = -a[0]  # antiparallel singularity
    r = SL.align(a, b)
    got = np.einsum('tij,tj->ti', r, a / np.linalg.norm(a, axis=1, keepdims=True))
    assert np.abs(got - b / np.linalg.norm(b, axis=1, keepdims=True)).max() < 1e-9
    assert np.abs(np.linalg.det(r) - 1).max() < 1e-9


def test_correct_motion_dropin_rejects_generic_constraints():
    rng = np.random.default_rng(3)
    parents, offsets, axes, q, roots = _leg_setup(rng, 4)
    zero = np.zeros(4, np.float32)
    contacts = np.zeros((4, 4), np.float32)
    args = (roots.reshape(-1), q.reshape(-1), roots.reshape(-1), q.reshape(-1), zero, zero, zero, zero, zero, zero)
    tail = (list(parents), offsets.tolist(), [[0., 0., 0., 1.]] * 22, 20, 21, 7, 8, .5, .04, False,
            np.zeros(24, np.float32), axes.reshape(-1))
    flat = q.reshape(-1).copy()
    metrics = SL.correct_motion(roots.reshape(-1), flat, *args[2:], contacts.reshape(-1), *tail)
    assert np.array_equal(flat, q.reshape(-1)) and metrics['max_added_knee_off_axis_deg'] == 0.
    pinned = zero.copy()
    pinned[1] = 1
    with pytest.raises(ValueError):
        SL.correct_motion(*args[:4], pinned, *args[5:], contacts.reshape(-1), *tail)
    with pytest.raises(NotImplementedError):
        SL.correct_motion(*args, contacts.reshape(-1), *tail[:-1], None)


# ---- correct() (needs scipy) ----------------------------------------------------------------------------------------

def test_solver_layouts_agree():
    pytest.importorskip('scipy')
    from rmbg_app.mocap.correction import correction
    assert tuple(correction.PARENTS) == PARENTS  # gemx_contact_solver's own guard
    assert correction.backend().rgb_mocap_anatomical_version == 1


def _rigid_and_finite(source: MotionResult, out: MotionResult):
    assert out.world.shape == source.world.shape and np.isfinite(out.world).all()
    rot = out.world[..., :3, :3].astype(np.float64)
    assert np.abs(rot.swapaxes(-1, -2) @ rot - np.eye(3)).max() < 1e-4
    parents = source.rig.parents
    bone = lambda w: np.linalg.norm(w[:, 1:, :3, 3] - w[:, parents[1:]][..., :3, 3], axis=-1)  # noqa: E731
    assert np.abs(bone(out.world.astype(np.float64)) - bone(source.world.astype(np.float64))).max() < 1e-4
    out.validate()


@pytest.mark.parametrize('skin', [True, False])
def test_correct_reduces_stance_sliding_and_keeps_the_input(skin):
    pytest.importorskip('scipy')
    from rmbg_app.mocap.correction import correct
    result = make_result(skin=skin)
    before = copy.deepcopy(result)
    calls = []
    out = correct(result, progress=lambda message, fraction: calls.append(fraction))
    # Input untouched.
    assert np.array_equal(result.world, before.world)
    assert (result.vertices is None) == (before.vertices is None)
    if skin:
        assert np.array_equal(result.vertices, before.vertices)
    assert result.meta == before.meta and 'correction' not in result.meta
    assert out is not result and out.world is not result.world
    _rigid_and_finite(result, out)
    report = out.meta['correction']
    json.dumps(out.meta)
    assert report['probe_source'] == ('surface' if skin else 'joints')
    assert report['contacts'] > 0
    assert report['sole_speed_before_p95_mps'] > .04
    assert report['sole_speed_after_p95_mps'] < .3 * report['sole_speed_before_p95_mps']
    assert report['locked_stance_frames'] > 0
    assert report['stance_slide_after_p95_mps'] < .1 * report['stance_slide_before_p95_mps']
    assert out.params == {} and calls and calls[-1] == 1.
    if skin:
        assert out.vertices is not None and out.vertices.shape == result.vertices.shape
        assert np.isfinite(out.vertices).all()
        # Delta skinning of the corrected bones: vertices bound to one joint move rigidly with it.
        ankle = 7
        on = result.rig.skin_joints[:, 0] == ankle
        moved = out.world[:, ankle].astype(np.float64) @ np.linalg.inv(result.world[:, ankle].astype(np.float64))
        expect = np.einsum('tij,tvj->tvi', moved[:, :3, :3], result.vertices[:, on]) + moved[:, None, :3, 3]
        assert np.abs(out.vertices[:, on] - expect).max() < 1e-4
    else:
        assert out.vertices is None


def test_correct_options_run_and_stay_rigid():
    pytest.importorskip('scipy')
    from rmbg_app.mocap.correction import correct
    result = make_result(frames=60, skin=False)
    for kwargs in (dict(flat_ground=False), dict(hand=True), dict(stay_in_place=True), dict(preset='strong'),
                   dict(preset='weak', floor=0., pelvis_offset=.02), dict(foot=False)):
        out = correct(result, **kwargs)
        _rigid_and_finite(result, out)
        report = out.meta['correction']
        json.dumps(report)
        assert report['options']['mode'] == ('multi_level' if kwargs.get('flat_ground') is False else 'flat')
        if kwargs.get('foot') is False:
            assert report['contacts'] == 0
            assert np.abs(out.world - result.world).max() < 1e-5
    with pytest.raises(ValueError):
        correct(result, preset='extreme')
    with pytest.raises(ValueError):
        correct(result, pelvis_offset=.5)


def _uv(camera, points):
    """Pixels of world points (T, N, 3) through a MotionResult camera (per-frame or static world_to_cam)."""
    K = np.asarray(camera['K'], np.float64)
    w2c = np.asarray(camera['world_to_cam'], np.float64)
    w2c = np.broadcast_to(w2c, (len(points), 4, 4)) if w2c.ndim == 2 else w2c
    cam = np.einsum('tij,tnj->tni', w2c[:, :3, :3], points) + w2c[:, None, :3, 3]
    return cam[..., :2] / cam[..., 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


@pytest.mark.parametrize('per_frame', [True, False])
def test_correct_keeps_the_overlay_on_the_person(per_frame):
    """Foot lock regrounds a world that rises off the floor (GEM-X drift); the overlay camera must move with the
    root, or the corrected body is drawn below the person (V1.0: up to 100 px of 960 on the home-workout clip)."""
    pytest.importorskip('scipy')
    from rmbg_app.mocap.correction import correct
    result = make_result(frames=90, skin=True)
    rise = np.linspace(0., .3, result.frames)  # the reconstructed world drifts up 0.3 m over the clip
    result.world[:, :, 1, 3] += rise[:, None].astype(np.float32)
    result.vertices[..., 1] += rise[:, None].astype(np.float32)
    base = np.eye(4)
    base[:3, :3] = np.diag([1., -1., 1.])  # OpenCV: y down, looking along +Z from z = -3, 1 m up
    base[:3, 3] = -base[:3, :3] @ np.array([0., 1., -3.])
    if per_frame:  # GEM-X fits a camera per frame that follows the drifting world
        w2c = np.repeat(base[None], result.frames, 0)
        w2c[:, :3, 3] -= np.einsum('ij,tj->ti', base[:3, :3], np.c_[np.zeros_like(rise), rise, np.zeros_like(rise)])
    else:
        w2c = base
    K = np.array([[800., 0, 480], [0, 800, 270], [0, 0, 1]])
    result.camera = {'mode': 'static', 'K': K.astype(np.float32), 'world_to_cam': w2c.astype(np.float32),
                     'width': 960, 'height': 540}
    before = copy.deepcopy(result.camera)
    out = correct(result)
    assert out.meta['correction']['max_root_y_offset_m'] > .1  # the solver really moved the body down
    for k, v in before.items():  # the input camera is untouched
        assert np.array_equal(np.asarray(result.camera[k]), np.asarray(v))
    upper = [BODY.index(n) for n in ('Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Head', 'LeftArm', 'RightArm')]
    want = _uv(result.camera, result.joints[:, upper].astype(np.float64))
    got = _uv(out.camera, out.joints[:, upper].astype(np.float64))
    assert np.abs(got - want).max() < .05  # pixels: the upper body stays on the person
    stale = _uv(result.camera, out.joints[:, upper].astype(np.float64))
    assert np.abs(stale - want).max() > 20  # the old camera put the corrected body far off
    assert np.asarray(out.camera['world_to_cam']).shape == (result.frames, 4, 4)
    # Foot lock off moves nothing, so the engine's camera stays as it was
    same = correct(result, foot=False)
    assert np.abs(np.asarray(same.camera['world_to_cam'], np.float64)
                  - np.asarray(result.camera['world_to_cam'], np.float64)).max() < 1e-4


def test_correct_splits_runs_at_frame_gaps():
    pytest.importorskip('scipy')
    from rmbg_app.mocap.correction import correct
    result = make_result(frames=80, skin=False)
    result.frame_index = np.r_[np.arange(40), np.arange(60, 100)]
    out = correct(result)
    runs = out.meta['correction']['runs']
    assert [r['range'] for r in runs] == [[0, 40], [40, 80]]
    assert all(s['end'] <= 40 for s in runs[0]['segments'])
    assert math.isfinite(out.meta['correction']['sole_speed_after_p95_mps'])
