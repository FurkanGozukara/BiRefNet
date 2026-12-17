"""Motion Capture with a person who leaves the shot (V1.0 screening: two men, the left one walks out at 8.5 s).

GEM-X's fixed camera for that man averaged in the frames he was out of the shot (filled-in boxes give per-frame
cameras 100-200 m away), so the scene put him about 60 m from the other man and the preview's 3D view, the orbit
viewer and the exports framed a scene 76 m wide. Now the camera is fitted on the frames he was seen (and near the
median camera), and the framing only uses the frames each person was seen."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_static_camera_uses_only_the_frames_the_person_was_seen():
    from rmbg_app.engines.gemx.engine import fit_static_camera

    rng = np.random.default_rng(0)
    T = 60
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = _rot_y(20) @ np.diag([1., -1., -1.]), [0.3, 1.2, 5.0]
    Hw = np.tile(np.eye(4), (T, 1, 1))
    Hw[:, :3, 3] = np.c_[np.linspace(0, 2, T), np.full(T, 0.95), np.zeros(T)]
    w2c = np.tile(S, (T, 1, 1))
    w2c[:, :3, 3] += rng.normal(0, 0.01, (T, 3))
    observed = np.ones(T, bool)
    observed[40:] = False                                  # out of the shot: filled boxes, wild cameras
    w2c[40:, :3, 3] += rng.uniform(-150, 150, (20, 3))
    w2c[30, :3, 3] += [8., -5., 25.]                        # half out of the frame: seen, but a wild camera
    Hc = w2c @ Hw
    static, used = fit_static_camera(*(torch.from_numpy(x) for x in (w2c, Hc, Hw)), observed)
    eye = -static[:3, :3].T @ static[:3, 3]
    true_eye = -S[:3, :3].T @ S[:3, 3]
    assert used == 39 and float(np.linalg.norm(eye.numpy() - true_eye)) < 0.05
    # the V1.0 fit (every frame) lands metres away
    old = (Hc[:, :3, 3] - (S[:3, :3] @ Hw[:, :3, 3].T).T).mean(0)
    assert float(np.linalg.norm(old - S[:3, 3])) > 5.0
    # no observed flags: the median filter alone still drops the minority of wild frames
    static2, used2 = fit_static_camera(*(torch.from_numpy(x) for x in (w2c, Hc, Hw)), None)
    assert used2 == 39 and torch.allclose(static2, static)


def _person(T, x, seen=None, far_from=None, far=70.0):
    from rmbg_app.mocap.result import MotionResult, SomaRig

    world = np.tile(np.eye(4, dtype=np.float32), (T, 77, 1, 1))
    world[:, :, 0, 3], world[:, :, 1, 3] = x, np.linspace(0, 1.7, 77)
    if far_from is not None:
        world[far_from:, :, 0, 3] += far  # filled-in frames drift far away
        world[far_from:, :, 2, 3] += far
    rig = SomaRig(names=np.array([f"j{i}" for i in range(77)]), parents=np.arange(-1, 76, dtype=np.int32),
                  rest=np.tile(np.eye(4, dtype=np.float32), (77, 1, 1)), ends=np.zeros((77, 3), np.float32),
                  faces=np.zeros((0, 3), np.uint32))
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = np.diag([1., -1., -1.]), [0., 1., 5.]
    person = {"id": 1} if seen is None else {"id": 2, "observed": seen}
    return MotionResult(rig=rig, world=world, fps=30.0, vertices=None, frame_index=np.arange(T),
                        camera={"mode": "static", "K": np.array([[500., 0, 320], [0, 500., 180], [0, 0, 1]]),
                                "world_to_cam": np.tile(w2c.astype(np.float32), (T, 1, 1)), "width": 640,
                                "height": 360},
                        person=person, meta={"world_to_cam_static": w2c.tolist()})


def test_viewer_framing_ignores_frames_a_person_was_not_seen():
    from rmbg_app.mocap import scene

    T = 40
    seen = np.arange(T) < 25
    people = [_person(T, 0.5), _person(T, -0.5, seen=seen, far_from=25)]
    assert scene.observed(people[0]).all() and scene.observed(people[1]).sum() == 25
    assert scene.view_radius(people) < 6.0                  # V1.0: about 120 m for this scene
    alpha, beta, radius = scene.view_camera(people)
    assert 55.0 <= beta <= 85.0 and radius < 6.0
    pts = scene.valid_points(people)
    assert np.abs(pts[:, [0, 2]]).max() < 1.0
    # boxes with NaN rows (FlowHMR) say the same; a result that says nothing counts every frame
    flow = _person(T, 0.0)
    flow.person = {"boxes": np.where(seen[:, None], 1.0, np.nan) * np.ones((T, 4))}
    assert scene.observed(flow).sum() == 25
    flow.person = {}
    assert scene.observed(flow).all()


def test_preview_side_view_frames_the_people_not_the_filled_in_frames():
    from rmbg_app.mocap.preview import render_preview

    T = 12
    seen = np.arange(T) < 6
    people = [_person(T, 0.5), _person(T, -0.5, seen=seen, far_from=6)]
    frames = [np.zeros((360, 640, 3), np.uint8) for _ in range(T)]
    out = list(render_preview(frames, people, mode="side_by_side", mesh=False, start=0, device="cpu"))
    for t in (0, 9):  # the man in the shot keeps a readable size, also while the other is out of it
        side = out[t][:, 640:]
        ys, xs = np.nonzero((side.max(2) > 120))
        assert len(ys) and ys.max() - ys.min() > 120, t
