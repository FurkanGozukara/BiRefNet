"""FlowHMR engine CPU tests: box filling, options, MHR maths, hand sampling, sampler, placement, SOMA-X conversion
(the conversion test needs flowhmr_soma_calibration.npz in RMBG_MODELS_DIR/flowhmr or dev_work/hosted; else skipped)."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rmbg_app.engines.flowhmr import FlowHmrEngine, fill_boxes
from rmbg_app.engines.flowhmr.engine import _options

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "dev_work"


def _calibration():
    dirs = []
    try:
        from rmbg_app.config import MODELS_DIR
        dirs.append(Path(MODELS_DIR) / "flowhmr")
    except Exception:
        pass
    if os.environ.get("RMBG_FLOWHMR_DIR"):
        dirs.insert(0, Path(os.environ["RMBG_FLOWHMR_DIR"]))
    dirs.append(DEV / "hosted/RMBG_BiRefNet/flowhmr")
    for d in dirs:
        if (d / "flowhmr_soma_calibration.npz").is_file():
            return d / "flowhmr_soma_calibration.npz"
    return None


def test_fill_boxes_interpolates_and_clamps():
    b = np.array([[10, 20, 110, 220], [np.nan] * 4, [30, 40, 130, 240], [np.nan] * 4, [-5, -5, 700, 500]], np.float32)
    out = fill_boxes(b, 640, 360)
    assert np.allclose(out[1], [20, 30, 120, 230])
    assert np.allclose(out[3], [12.5, 17.5, 415, 360])  # interpolated, then clamped to the frame
    assert np.allclose(out[4], [0, 0, 640, 360])
    with pytest.raises(ValueError):
        fill_boxes(np.full((3, 4), np.nan), 640, 360)


def test_options_and_working_fps():
    o = _options(None)
    assert o["camera"] == "static" and o["hand_sampling"] == 4 and not o["low_memory"] and not o["original_fps"]
    assert o["vertices"] and not _options({"vertices": False})["vertices"]
    for bad in ({"camera": "orbit"}, {"hand_sampling": 2}, {"camera_every": 3}, {"batch": 3}):
        with pytest.raises(ValueError):
            _options(bad)
    assert FlowHmrEngine.working_fps(59.94) == 30.0
    assert FlowHmrEngine.working_fps(59.94, {"original_fps": True}) == pytest.approx(59.94)
    assert FlowHmrEngine.working_fps(240.0, {"original_fps": True}) == 120.0


def test_no_extra_packages_imported():
    code = ("import sys; import rmbg_app.engines.flowhmr.engine, rmbg_app.engines.flowhmr.sam_3d_body, "
            "rmbg_app.engines.flowhmr.flow_net.raw_flow, rmbg_app.engines.flowhmr.soma.assets; "
            "bad = sorted({m.split('.')[0] for m in sys.modules} & {'yacs', 'omegaconf', 'roma', 'timm', 'torchdiffeq', "
            "'pytorch_lightning', 'lightning', 'yaml', 'braceexpand', 'termcolor', 'scipy', 'psutil', 'smplx'}); "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == ""


def test_mhr_quaternion_and_state_maths():
    from rmbg_app.engines.flowhmr import mhr_model as m
    g = torch.Generator().manual_seed(0)
    e = torch.randn(5, 3, generator=g, dtype=torch.float64)
    q = m._euler_xyz_to_q(e)
    assert torch.allclose(q.norm(dim=-1), torch.ones(5, dtype=torch.float64))
    # rotating a vector by q equals the XYZ Euler matrix Rz @ Ry @ Rx
    v = torch.randn(5, 3, generator=g, dtype=torch.float64)
    cx, cy, cz = torch.cos(e).unbind(-1)
    sx, sy, sz = torch.sin(e).unbind(-1)
    rows = torch.stack([torch.stack([cy * cz, -cx * sz + sx * sy * cz, sx * sz + cx * sy * cz], -1),
                        torch.stack([cy * sz, cx * cz + sx * sy * sz, -sx * cz + cx * sy * sz], -1),
                        torch.stack([-sy, sx * cy, cx * cy], -1)], -2)
    assert torch.allclose(m._q_rotate(q, v), (rows @ v[..., None])[..., 0], atol=1e-12)
    # the 6D pose feature is the first two columns of the same matrix
    assert torch.allclose(m._batch_6d_from_xyz(e), torch.cat([rows[..., :, 0], rows[..., :, 1]], -1), atol=1e-12)
    # skeleton-state product: (t1, q1, s1) * (t2, q2, s2) applied to p == state1(state2(p))
    s1 = torch.cat([torch.randn(3, generator=g, dtype=torch.float64), q[0], torch.tensor([1.3], dtype=torch.float64)])
    s2 = torch.cat([torch.randn(3, generator=g, dtype=torch.float64), q[1], torch.tensor([0.7], dtype=torch.float64)])
    p = torch.randn(4, 3, generator=g, dtype=torch.float64)
    both = m._transform_points(m._state_multiply(s1, s2), p)
    assert torch.allclose(both, m._transform_points(s1, m._transform_points(s2, p)), atol=1e-12)


def test_mhr_tiny_rig_identity_skinning():
    """Two-joint chain, zero pose, no correctives: the skinned mesh is the rest mesh."""
    from rmbg_app.engines.flowhmr.mhr_model import MHRModel
    V, J = 3, 2
    rest = torch.tensor([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]])
    eye_q = torch.tensor([0., 0., 0., 1.])
    tensors = {
        "blend_shape.shape_vectors": torch.zeros(1, V, 3), "blend_shape.base_shape": rest,
        "parameter_transform": torch.zeros(J * 7, 2),  # 1 model parameter + 1 identity coefficient
        "skeleton.joint_translation_offsets": torch.tensor([[0., 0., 0.], [0., 1., 0.]]),
        "skeleton.joint_prerotations": eye_q.repeat(J, 1), "skeleton.pmi": torch.tensor([[1], [0]]),
        "face_expressions.shape_vectors": torch.zeros(1, V, 3),
        "correctives.sparse_indices": torch.zeros(2, 0, dtype=torch.long), "correctives.sparse_weight": torch.zeros(0),
        "correctives.linear_weight": torch.zeros(V * 3, 1),
        "lbs.inverse_bind_pose": torch.tensor([[0., 0., 0., 0., 0., 0., 1., 1.], [0., -1., 0., 0., 0., 0., 1., 1.]]),
        "lbs.skin_indices": torch.tensor([0, 1, 1]), "lbs.skin_weights": torch.ones(3), "lbs.vert_indices": torch.tensor([0, 1, 2]),
    }
    mhr = MHRModel.from_tensors(tensors, [1], (1, 0))
    verts, state = mhr(torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 1), False)
    assert torch.allclose(verts[0], rest, atol=1e-6)
    assert torch.allclose(state[0, 1, :3], torch.tensor([0., 1., 0.]))


def test_hand_sampling_and_interpolation():
    from rmbg_app.engines.flowhmr.hand_sampling import interpolate_hands, sample_indices
    idx = sample_indices(10, True)
    assert idx.tolist() == [0, 4, 8, 9]
    assert sample_indices(5, False).tolist() == [0, 1, 2, 3, 4]
    tokens = torch.zeros(10, 3072)
    tokens[idx, 1024:] = torch.tensor([0., 4., 8., 9.])[:, None]
    tokens[:, :1024] = 7
    interpolate_hands(tokens, idx)
    assert torch.allclose(tokens[:, 1024], torch.arange(10.))
    assert (tokens[:, :1024] == 7).all()


def test_euler_sampler_is_fixed_grid_euler():
    from rmbg_app.engines.flowhmr.flow_net.sampling import odeint_euler
    t = torch.linspace(0, 1, 21, dtype=torch.float64)
    y = odeint_euler(lambda ti, y: -y, torch.ones(1, dtype=torch.float64), t)
    assert float(y) == pytest.approx((1 - 0.05) ** 20, rel=1e-12)


def test_placement_fit_recovers_offset():
    from rmbg_app.engines.flowhmr.camera import static_camera
    from rmbg_app.engines.flowhmr.placement import placement_fit, wv_rotation
    n = 40
    cams = static_camera(n, 1920, 1080)["camera_RT_yup"]
    rng = np.random.default_rng(1)
    pelvis = np.c_[rng.normal(0, .2, n), np.full(n, .95), rng.normal(0, .2, n)]
    offset, height = np.array([.3, 0., 2.5]), 1.4  # in front of the camera (positive depth)
    world = pelvis + offset
    R = cams[0, :3, :3] @ wv_rotation(cams[0, :3, :3]).T  # camera rotation in the WV world
    cam_pts = (world - [0, height, 0]) @ R.T
    anchors = np.c_[np.arange(30), cam_pts[:30]]
    fit = placement_fit(pelvis, anchors, cams, cams[0, :3, :3], 30)
    assert np.allclose(fit["offset"], offset, atol=1e-9)
    assert fit["camera_height"] == pytest.approx(height)
    assert fit["anchor_residual_m"]["maximum"] < 1e-9


def test_soma_conversion_rest_pose():
    calib = _calibration()
    if calib is None:
        pytest.skip("flowhmr_soma_calibration.npz not found")
    from rmbg_app.engines.flowhmr.soma import assets
    assets.configure(calib)
    from rmbg_app.engines.flowhmr.soma.motion import convert, display_tails
    T = 3
    rot6d = np.tile(np.array([1., 0., 0., 1., 0., 0.]), (T, 52, 1))  # identity: columns (1,0,0), (0,1,0)
    pose = convert(rot6d, np.zeros((1, 16)), np.tile([0., .9, 0.], (T, 1)))
    assert pose["positions"].shape == (T, 77, 3) and pose["rotations"].shape == (T, 77, 3, 3)
    assert list(pose["names"][:1]) == ["Hips"] and pose["parents"][0] == -1
    assert np.allclose(pose["positions"][:, 0], [0., .9, 0.])
    # identity pose: every joint sits at its bind offset from the hips
    assert np.allclose(pose["positions"][0] - pose["positions"][0, :1], pose["bind"] - pose["bind"][:1], atol=1e-9)
    assert display_tails(pose["bind"], pose["parents"]).shape == (77, 3)
    assert assets.extra("soma_faces").shape == (36108, 3)


def test_surface_rbf_is_a_thin_plate_spline():
    from rmbg_app.engines.flowhmr.soma.surface import rbf
    rng = np.random.default_rng(0)
    src = rng.normal(size=(40, 3))
    vals = rng.normal(size=(40, 3))
    assert np.allclose(rbf(src, vals, 0.0)(src), vals, atol=1e-8)  # interpolates without smoothing
    A, c = rng.normal(size=(3, 3)), rng.normal(size=3)
    x = rng.normal(size=(100, 3))
    assert np.allclose(rbf(src, src @ A + c, 0.01)(x), x @ A + c, atol=1e-8)  # affine part reproduced exactly
    smoothed = rbf(src, vals, 1.0)(src)
    assert np.abs(smoothed - vals).max() > 1e-3  # smoothing relaxes the fit


def test_surface_skinning_rest_pose_is_identity():
    calib = _calibration()
    if calib is None:
        pytest.skip("flowhmr_soma_calibration.npz not found")
    from rmbg_app.engines.flowhmr.soma import assets
    assets.configure(calib)
    from rmbg_app.engines.flowhmr.soma import skeleton as sk
    from rmbg_app.engines.flowhmr.soma.surface import skin_frames
    rng = np.random.default_rng(1)
    skin = rng.normal(size=(50, 3))
    w = rng.random((50, 77))
    w /= w.sum(1, keepdims=True)
    bind = np.asarray(sk.B, float)
    pos = np.repeat(bind[None], 3, 0)
    rot = np.repeat(np.eye(3)[None, None], 77, 1).repeat(3, 0)
    out = skin_frames(skin, w, bind, pos, rot, block=2)
    assert out.shape == (3, 50, 3) and np.allclose(out, skin[None], atol=1e-5)
    pos = pos + np.array([0.1, 0.2, -0.3])  # a rigid translation of every joint moves every point the same
    assert np.allclose(skin_frames(skin, w, bind, pos, rot), skin[None] + [0.1, 0.2, -0.3], atol=1e-5)
