"""Motion Capture job helpers (worker/mocap_job.py) and the tab's refresh: no GPU, no model files."""
import numpy as np
import pytest

from rmbg_app.worker import mocap_job as mj


@pytest.mark.parametrize("src_fps,a,b,expect_n", [(30.0, 0, 90, 90), (25.0, 0, 100, 120), (60.0, 30, 150, 60),
                                                   (29.97, 0, 300, 300)])
def test_frame_map_rate_and_range(src_fps, a, b, expect_n):
    idx = mj.frame_map(src_fps, a, b)
    assert abs(len(idx) - expect_n) <= 1
    assert idx[0] == a and idx[-1] < b
    assert np.all(np.diff(idx) >= 0)
    # each working frame takes the nearest source frame at k / 30 s
    k = np.arange(len(idx))
    assert np.all(np.abs(idx - (a + k * src_fps / mj.WORK_FPS)) <= 0.5 + 1e-6)


def test_resampled_frames_repeats_and_skips(monkeypatch):
    import rmbg_app.processing.video as pv

    def fake_iter(path, start=0, end=None, step=1):
        for i in range(start, end):
            yield np.full((2, 2, 3), i, np.uint8)
    monkeypatch.setattr(pv, "iter_frames", fake_iter)
    idx = np.array([3, 3, 4, 6, 9])
    got = [int(f[0, 0, 0]) for f in mj.resampled_frames("x.mp4", idx)]
    assert got == [3, 3, 4, 6, 9]


class _FakeSam:
    """Three tracks: id 1 small (all frames), id 2 large (frames 0-2), id 3 medium (frames 1-3)."""

    def track_video(self, frames, prompts, **kw):
        assert kw["mode"] == "all_instances" and prompts[0]["text"] == "person" and kw["detect_every"] >= 1
        for i, _f in frames:
            m = {}
            z = np.zeros((40, 40), np.float32)
            a = z.copy(); a[0:4, 0:4] = 1; m[1] = a
            if i <= 2:
                b = z.copy(); b[10:30, 10:30] = 1; m[2] = b
            if i >= 1:
                c = z.copy(); c[0:10, 20:30] = 1; m[3] = c
            yield i, m


def test_people_boxes_keeps_largest_tracks_with_gaps():
    from rmbg_app.engines.gemx.boxes import MASK_BOX_SCALE, sam3_people_boxes

    frames = [np.zeros((40, 40, 3), np.uint8)] * 4
    out = sam3_people_boxes(_FakeSam(), frames, 4, "person", 2, mj.DETECT_EVERY)
    assert len(out) == 2
    big, mid = out
    k = MASK_BOX_SCALE
    np.testing.assert_allclose(big[0], [20 - 10 * k, 20 - 10 * k, 20 + 10 * k, 20 + 10 * k], rtol=1e-6)
    assert np.isnan(big[3]).all()           # the largest person left after frame 2
    assert np.isnan(mid[0]).all()           # the second appeared on frame 1
    np.testing.assert_allclose(mid[1], [25 - 5 * k, 5 - 5 * k, 25 + 5 * k, 5 + 5 * k], rtol=1e-6)
    assert len(sam3_people_boxes(_FakeSam(), frames, 4, "person", 1)) == 1


def test_refresh_run_picks_glb_and_preview(tmp_path):
    from rmbg_app.ui import mocap

    glb, mp4, fbx = tmp_path / "a.glb", tmp_path / "a_preview.mp4", tmp_path / "a.fbx"
    for p in (glb, mp4, fbx):
        p.write_bytes(b"x")
    job = {"status": "done", "items": [{"outputs": {"fbx": str(fbx), "glb": str(glb), "preview": str(mp4)}}],
           "summary": {"people": [{"person": 1, "frames": 90}], "fps": 30.0, "output_dir": str(tmp_path),
                       "seconds_total": 12.5, "notes": []}}
    model, vid, files, info = mocap.refresh_run(job)
    assert model["value"] == str(glb) and model["camera_position"] == (None, 75, 4.0)
    assert vid == str(mp4) and len(files) == 3
    assert "90" in info and "animation" in info
    job["summary"]["view"] = [np.float64(-102.7), np.float32(62.8), np.float64(3.44)]  # as pickled from the worker
    cam = mocap.refresh_run(job)[0]["camera_position"]
    assert all(type(x) is float for x in cam) and abs(cam[2] - 3.44) < 1e-9
    model, vid, files, info = mocap.refresh_run({"status": "error", "error": "boom", "items": []})
    assert "boom" in info


def test_viewer_undo_resets_to_the_start_view():
    """V1.0: the 3D viewer's Undo button was disabled (Gradio arms it only after an upload) and would have reset to
    Babylon's default framing. The tab arms it and its click asks the server for the run's start view."""
    import gradio as gr

    from rmbg_app.settings import AppSettings
    from rmbg_app.ui import mocap

    class Queue:
        def get(self, jid):
            return {"summary": {"view": [np.float64(-102.7), np.float32(62.5), 3.44]}} if jid == "j1" else None

    S = {}
    with gr.Blocks() as demo:
        S["output_dir"] = gr.Textbox()  # the shared Output folder (📂 Open output folder reads it)
        st = gr.State()
        c = mocap.build(S, AppSettings(), lambda *a: None)
        mocap.wire(c, S, Queue(), lambda vals: AppSettings(), list(S.values()), st, lambda v: {})
    assert c.model3d.elem_id == "rm-mc-3d" and '#rm-mc-3d button[aria-label="Undo"]' in mocap.VIEW_RESET_JS
    assert "trigger('click')" in mocap.VIEW_RESET_JS and "rm-hide" in c.view_reset.elem_classes
    dep = next(f for f in demo.fns.values() if any(t[0] == c.view_reset._id and t[1] == "click" for t in f.targets))
    assert [b._id for b in dep.inputs] == [st._id] and [b._id for b in dep.outputs] == [c.model3d._id]
    cam = dep.fn("j1")["camera_position"]
    assert cam == (-102.7, 62.5, 3.44) and all(type(x) is float for x in cam)
    assert dep.fn(None)["camera_position"] == mocap.DEFAULT_VIEW == (None, 75, 4.0)


def _result(T=6, x0=0.0, z0=0.0, w2c=None):
    from rmbg_app.mocap.result import MotionResult, SomaRig

    world = np.tile(np.eye(4, dtype=np.float32), (T, 77, 1, 1))
    world[:, :, 0, 3], world[:, :, 1, 3], world[:, :, 2, 3] = x0, np.linspace(0, 1.5, 77), z0
    verts = np.zeros((T, 10, 3), np.float32)
    verts[..., 0], verts[..., 2] = x0, z0
    verts[:, :, 1] = np.linspace(0, 1.6, 10)
    rig = SomaRig(names=np.array([f"j{i}" for i in range(77)]), parents=np.arange(-1, 76, dtype=np.int32),
                  rest=np.tile(np.eye(4, dtype=np.float32), (77, 1, 1)), ends=np.zeros((77, 3), np.float32),
                  faces=np.zeros((0, 3), np.uint32))
    w2c = np.eye(4) if w2c is None else w2c
    return MotionResult(rig=rig, world=world, fps=30.0, vertices=verts,
                        camera={"mode": "static", "K": np.eye(3, dtype=np.float32),
                                "world_to_cam": np.tile(w2c.astype(np.float32), (T, 1, 1))},
                        meta={"world_to_cam_static": w2c.tolist()})


def test_shared_world_places_people_by_the_shared_camera():
    from rmbg_app.mocap import scene

    cam1 = np.eye(4); cam1[2, 3] = 4.0          # person 1 stands 4 m in front of the camera
    cam2 = np.eye(4); cam2[:3, 3] = [1.0, 0.0, 2.0]  # person 2: 1 m right, 2 m from the camera
    a, b = _result(w2c=cam1), _result(w2c=cam2)
    b.world[:, :, 1, 3] += 0.3                   # a floor mismatch the re-grounding removes
    b.vertices[..., 1] += 0.3
    out = scene.shared_world([a, b])
    root2 = out[1].world[0, 0, :3, 3]
    np.testing.assert_allclose(root2[[0, 2]], [1.0, -2.0], atol=1e-5)   # in person 1's world
    assert abs(out[1].vertices[..., 1].min()) < 1e-5                     # back on the floor
    # the moved person still projects where they were seen: cam' @ new == cam2 @ old
    old = np.append(b.world[0, 0, :3, 3], 1.0)
    new = np.append(out[1].world[0, 0, :3, 3], 1.0)
    np.testing.assert_allclose(out[1].camera["world_to_cam"][0] @ new, cam2 @ old, atol=1e-4)
    moved = scene.to_origin(out)
    np.testing.assert_allclose(moved[0].world[0, 0, [0, 2], 3], [0, 0], atol=1e-6)
    np.testing.assert_allclose(moved[1].world[0, 0, [0, 2], 3] - moved[0].world[0, 0, [0, 2], 3],
                               out[1].world[0, 0, [0, 2], 3] - out[0].world[0, 0, [0, 2], 3], atol=1e-5)
    assert scene.view_radius(out) >= 2.0
    alpha, beta, radius = scene.view_camera(out)
    assert 55 <= beta <= 85 and radius >= 2.0 and -180 <= alpha <= 180
    assert all(type(x) is float for x in (alpha, beta, radius))  # numpy floats reach the browser as strings


def test_engine_follows_the_setting():
    """The Engine radio picks GEM-X or FlowHMR; an unknown saved value falls back to GEM-X."""
    from rmbg_app.worker.mocap_job import MocapJob

    class R:
        def __init__(self):
            self.calls = []

        def free_for_video(self, keep, s):
            self.calls.append(("free", tuple(keep)))

        def get_video_engine(self, jid, key, s):
            self.calls.append(("load", key))
            return key

    for value, key in (("gemx", "gemx"), ("flowhmr", "flowhmr"), ("old", "gemx")):
        r = R()
        job = MocapJob(r, {"id": "j", "settings": {"mc_engine": value}})
        assert job.engine() == key and r.calls == [("free", (key,)), ("load", key)]


def test_flowhmr_skin_weights_reproduce_its_surface():
    """FlowHMR's dense skin weights become the rig's influences without dropping any; linear blend skinning with
    world @ inv(rest) then gives back the engine's surface, so bind_mesh / re-skinning / GLB work as for GEM-X."""
    from rmbg_app.engines.flowhmr.engine import FlowHmrEngine
    from rmbg_app.mocap.export import bind_mesh
    from rmbg_app.mocap.result import MotionResult, SomaRig
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    J, V, T = 6, 40, 3
    dense = np.where(rng.random((V, J)) < 0.5, rng.random((V, J)), 0.0)
    dense[np.arange(V), rng.integers(0, J, V)] += 0.5
    dense /= dense.sum(1, keepdims=True)
    joints, weights = FlowHmrEngine._sparse_skin(dense)
    back = np.zeros_like(dense)
    np.add.at(back, (np.arange(V)[:, None], joints.astype(np.int64)), weights)
    np.testing.assert_allclose(back, dense, atol=1e-6)
    # the engine's skinning: p = sum_j w_j (R_j (skin - bind_j) + pos_j) with world = [R_j basis | pos_j]
    basis = Rotation.random(J, random_state=1).as_matrix()
    bind = rng.normal(size=(J, 3))
    rest = np.tile(np.eye(4), (J, 1, 1))
    rest[:, :3, :3], rest[:, :3, 3] = basis, bind
    rot = Rotation.random(T * J, random_state=2).as_matrix().reshape(T, J, 3, 3)
    pos = rng.normal(size=(T, J, 3))
    world = np.tile(np.eye(4), (T, J, 1, 1))
    world[..., :3, :3], world[..., :3, 3] = rot @ basis, pos
    skin = rng.normal(size=(V, 3))
    verts = np.einsum("vj,tjvi->tvi", dense, np.einsum("tjab,vjb->tjva", rot, skin[:, None] - bind[None]) + pos[:, :, None])
    rig = SomaRig(names=np.array(["Hips"] + [f"j{k}" for k in range(1, J)]), parents=np.array([-1, 0, 1, 2, 3, 4]),
                  rest=rest.astype(np.float32), ends=np.zeros((J, 3), np.float32),
                  faces=np.array([[0, 1, 2]], np.uint32), skin_joints=joints, skin_weights=weights)
    res = MotionResult(rig=rig, world=world.astype(np.float32), fps=30.0, vertices=verts.astype(np.float32))
    np.testing.assert_allclose(bind_mesh(res, 1)["vertices"], skin, atol=2e-4)
