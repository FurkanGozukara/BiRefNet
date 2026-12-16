"""GEM-X engine, CPU tests: person boxes, heatmap decode, checkpoint conversions (BatchNorm and timestep folds),
rotation helpers, motion network shapes and attention window, world rollout, smoothing, frame sources, option
checks, and the pure-torch SOMA body against the official SOMA-X test vectors (skipped without the asset)."""
import math
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmbg_app.engines.gemx import boxes as B
from rmbg_app.engines.gemx import detector as D
from rmbg_app.engines.gemx import motion as M
from rmbg_app.engines.gemx import smoothing as S
from rmbg_app.engines.gemx.engine import Cancelled, GemxEngine, _FrameSource, _prefetch
from rmbg_app.engines.gemx.vit import HIDDEN, convert_native

DEV = Path(__file__).resolve().parents[2] / "dev_work"


def _soma_paths():
    cands = []
    try:
        from rmbg_app.config import MODELS_DIR
        cands.append(Path(MODELS_DIR) / "gemx" / "soma_mid.safetensors")
    except Exception:
        pass
    cands += [DEV / "hosted/RMBG_BiRefNet/gemx/soma_mid.safetensors",
              DEV / "mocap_gemx/compiled/soma_mid_compiled_fp32.safetensors"]
    asset = next((p for p in cands if p.is_file()), None)
    vec = DEV / "mocap_gemx/compiled/soma_testvec.npz"
    return asset, (vec if vec.is_file() else None)


# ------------------------------------------------------------------------------------------------ boxes
def test_fill_boxes_ends_gaps_and_clamp():
    b = np.full((7, 4), np.nan, np.float32)
    b[2] = [10, 20, 50, 100]
    b[4] = [30, 20, 70, 100]
    b[5] = [-5, 0, 2000, 2000]
    filled, observed = B.fill_boxes(b, 640, 480)
    assert observed.tolist() == [False, False, True, False, True, True, False]
    np.testing.assert_allclose(filled[0], [10, 20, 50, 100])  # leading frames copy the first box
    np.testing.assert_allclose(filled[3], [20, 20, 60, 100])  # linear in the gap
    np.testing.assert_allclose(filled[5], [0, 0, 639, 479])   # clamped to the image
    np.testing.assert_allclose(filled[6], filled[5])          # trailing frames copy the last box
    with pytest.raises(ValueError):
        B.fill_boxes(np.full((3, 4), np.nan), 10, 10)


def test_smooth_and_square_crops():
    short = np.arange(20, dtype=np.float32).reshape(5, 4)
    assert B.smooth_boxes(short) is short  # T <= window: unchanged
    x = np.zeros((9, 4), np.float32)
    x[4] = 5
    sm = B.smooth_boxes(x)
    np.testing.assert_allclose(sm[2:7, 0], [1, 1, 1, 1, 1])  # 5-tap moving average
    sq = B.square_crops(np.array([[0, 0, 30, 40]], np.float32))
    np.testing.assert_allclose(sq, [[15, 20, 1.2 * 40]])
    sq = B.square_crops(np.array([[0, 0, 60, 40]], np.float32))
    np.testing.assert_allclose(sq[0, 2], 1.2 * 60 / 0.75, rtol=1e-6)


# ------------------------------------------------------------------------------------------------ detector
def _decode_upstream(maps, boxes):
    """Literal port of the upstream per-joint loop (gem/common/pose2d/native77.py)."""
    batch, joints, height, width = maps.shape
    flat = maps.reshape(batch, joints, -1)
    idx = flat.argmax(-1)
    x, y = (idx % width).astype(np.float32), (idx // width).astype(np.float32)
    for n in range(batch):
        for k in range(joints):
            ix, iy = int(x[n, k]), int(y[n, k])
            if 1 < ix < width - 1:
                x[n, k] += np.sign(maps[n, k, iy, ix + 1] - maps[n, k, iy, ix - 1]) * 0.25
            if 1 < iy < height - 1:
                y[n, k] += np.sign(maps[n, k, iy + 1, ix] - maps[n, k, iy - 1, ix]) * 0.25
    pts = np.stack((x, y), -1)
    b = torch.as_tensor(boxes)
    center = b[:, :2].numpy()
    scale = (torch.cat((b[:, [2]] * 24 / 32, b[:, [2]]), 1) / 200).numpy()
    pts[..., 0] = pts[..., 0] / (width - 1) * (scale[:, [0]] * 200) + center[:, [0]] - scale[:, [0]] * 100
    pts[..., 1] = pts[..., 1] / (height - 1) * (scale[:, [1]] * 200) + center[:, [1]] - scale[:, [1]] * 100
    return np.concatenate((pts, flat.max(-1, keepdims=True)), -1)


def test_decode_matches_upstream_loop():
    rng = np.random.default_rng(0)
    maps = rng.random((3, 77, 64, 48), dtype=np.float32)
    maps[0, 0] = 0
    maps[0, 0, 0, 0] = 1  # peak on the border: no refinement
    boxes = np.array([[500, 400, 300], [960.5, 540.25, 812.0], [10, 10, 33]], np.float32)
    np.testing.assert_allclose(D.decode_heatmaps(maps, boxes), _decode_upstream(maps, boxes), rtol=0, atol=1e-4)


def test_flip_table_is_an_involution():
    f = np.array(D.SOMA77_FLIP)
    assert (f[f] == np.arange(77)).all() and f[9] == 10 and f[11] == 39 and f[67] == 72


def test_crop_native77_centre_pixel():
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[100, 150] = 255
    crop = D.crop_native77(frame, (150, 100, 64))
    assert crop.shape == (3, 256, 192)
    # the box centre maps to crop pixel (127.5, 127.5) -> column 95.5 after the 32-column trim
    peak = np.unravel_index(crop[0].argmax(), crop[0].shape)
    assert abs(peak[0] - 127.5) <= 2 and abs(peak[1] - 95.5) <= 2


def _tiny_backbone_state(prefix):
    g = torch.Generator().manual_seed(0)
    sd = {f"{prefix}cls_token": torch.randn(1, 1, 8, generator=g), f"{prefix}storage_tokens": torch.randn(1, 4, 8),
          f"{prefix}mask_token": torch.randn(1, 8), f"{prefix}rope_embed.periods": torch.ones(16),
          f"{prefix}patch_embed.proj.weight": torch.randn(8, 3, 16, 16), f"{prefix}patch_embed.proj.bias": torch.randn(8),
          f"{prefix}norm.weight": torch.ones(8), f"{prefix}norm.bias": torch.zeros(8)}
    bias = torch.randn(3 * HIDDEN, generator=g)
    mask = torch.ones(3 * HIDDEN)
    mask[HIDDEN:2 * HIDDEN] = 0
    sd.update({f"{prefix}blocks.0.attn.qkv.bias": bias, f"{prefix}blocks.0.attn.qkv.bias_mask": mask,
               f"{prefix}blocks.0.mlp.w1.weight": torch.full((5, 8), 1.0), f"{prefix}blocks.0.mlp.w2.weight": torch.full((5, 8), 2.0),
               f"{prefix}blocks.0.mlp.w1.bias": torch.zeros(5), f"{prefix}blocks.0.mlp.w2.bias": torch.ones(5),
               f"{prefix}blocks.0.ls1.gamma": torch.ones(8)})
    return sd


def test_convert_native_masks_key_bias_and_fuses_swiglu():
    out = convert_native(_tiny_backbone_state("backbone."), "backbone.")
    assert "mask_token" not in out and not any(k.endswith("bias_mask") for k in out)
    assert torch.count_nonzero(out["blocks.0.attn.qkv.bias"][HIDDEN:2 * HIDDEN]) == 0
    w12 = out["blocks.0.mlp.w12.weight"]
    assert w12.shape == (10, 8) and (w12[:5] == 1).all() and (w12[5:] == 2).all()  # gate rows, then up rows
    bad = _tiny_backbone_state("backbone.")
    bad["backbone.blocks.0.attn.qkv.bias_mask"][HIDDEN] = 1
    bad["backbone.blocks.0.attn.qkv.bias"][HIDDEN] = 0.5
    with pytest.raises(ValueError):
        convert_native(bad, "backbone.")


def test_batchnorm_fold_is_exact():
    g = torch.Generator().manual_seed(1)
    sd = _tiny_backbone_state("backbone.")
    for conv, bn, cin in ((0, 1, 6), (3, 4, 4)):
        sd[f"keypoint_head.deconv_layers.{conv}.weight"] = torch.randn(cin, 4, 4, 4, generator=g)
        sd[f"keypoint_head.deconv_layers.{bn}.weight"] = torch.rand(4, generator=g) + 0.5
        sd[f"keypoint_head.deconv_layers.{bn}.bias"] = torch.randn(4, generator=g)
        sd[f"keypoint_head.deconv_layers.{bn}.running_mean"] = torch.randn(4, generator=g)
        sd[f"keypoint_head.deconv_layers.{bn}.running_var"] = torch.rand(4, generator=g) + 0.1
        sd[f"keypoint_head.deconv_layers.{bn}.num_batches_tracked"] = torch.tensor(5)
    sd["keypoint_head.final_layer.weight"] = torch.randn(77, 4, 1, 1)
    sd["keypoint_head.final_layer.bias"] = torch.randn(77)
    out = D.convert_checkpoint(sd)
    x = torch.randn(2, 6, 5, 5, generator=g)
    ref = F.conv_transpose2d(x, sd["keypoint_head.deconv_layers.0.weight"], stride=2, padding=1)
    ref = F.batch_norm(ref, sd["keypoint_head.deconv_layers.1.running_mean"], sd["keypoint_head.deconv_layers.1.running_var"],
                       sd["keypoint_head.deconv_layers.1.weight"], sd["keypoint_head.deconv_layers.1.bias"], eps=1e-5)
    got = F.conv_transpose2d(x, out["keypoint_head.deconv1.weight"], out["keypoint_head.deconv1.bias"], stride=2, padding=1)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------------------------------------ motion
def test_timestep_fold_is_exact():
    g = torch.Generator().manual_seed(2)
    L, O = M.LATENT, M.OUT
    wa, ba = torch.randn(L, L + O, generator=g) * 0.05, torch.randn(L, generator=g)
    w0, b0, w2, b2 = (torch.randn(L, L, generator=g) * 0.05, torch.randn(L, generator=g),
                      torch.randn(L, L, generator=g) * 0.05, torch.randn(L, generator=g))
    pe = torch.randn(L, generator=g)
    W, b = M.fold_timestep(wa, ba, w0, b0, w2, b2, pe)
    x = torch.randn(3, L, generator=g)
    temb = (w2 @ F.silu(w0 @ pe + b0) + b2)
    ref = F.linear(torch.cat((x + temb, torch.zeros(3, O)), -1), wa, ba)
    torch.testing.assert_close(F.linear(x, W, b), ref, rtol=1e-4, atol=1e-4)


def test_rotation_helpers_roundtrip():
    g = torch.Generator().manual_seed(3)
    aa = torch.randn(200, 3, generator=g)
    aa = aa / aa.norm(dim=-1, keepdim=True) * torch.rand(200, 1, generator=g) * 3.0
    aa[:5] *= 1e-8
    R = M.axis_angle_to_matrix(aa)
    torch.testing.assert_close(R @ R.mT, torch.eye(3).expand(200, 3, 3), atol=1e-5, rtol=0)
    torch.testing.assert_close(M.matrix_to_axis_angle(R), aa, atol=1e-4, rtol=0)
    torch.testing.assert_close(M.rotation_6d_to_matrix(R[..., :2, :].reshape(200, 6)), R, atol=1e-5, rtol=0)


def test_gaussian_kernel_matches_definition():
    k = M.gaussian_kernel(3.0)
    assert len(k) == 25 and abs(k.sum() - 1) < 1e-12
    x = np.arange(-12, 13)
    ref = np.exp(-0.5 * x ** 2 / 9)
    np.testing.assert_allclose(k, ref / ref.sum())
    const = torch.ones(1, 40, 3) * 2.5
    torch.testing.assert_close(M.gaussian_smooth_time(const), const)


def test_window_mask_matches_upstream_loop():
    assert M.window_mask(120, "cpu") is None
    T = 300
    keep = M.window_mask(T, "cpu")
    ref = torch.ones(T, T, dtype=torch.bool)
    for i in range(T):
        s = min(T - 120, max(0, i - 60))
        e = max(120, min(T, i + 60))
        ref[i, s:e] = False
    assert torch.equal(keep, ~ref) and (keep.sum(1) == 120).all()


@pytest.mark.parametrize("T", [6, 130])
def test_motion_net_shapes_and_static_fields(T):
    torch.manual_seed(0)
    net = M.MotionNet().eval()
    for p in net.parameters():
        p.data.normal_(0, 0.02)
    obs = torch.rand(1, T, 77, 3)
    with torch.no_grad():
        sample, cam, conf = net(obs, torch.rand(1, T, 3), torch.tensor([1., 0, 0, 0, 1, 0]).expand(1, T, 6),
                                torch.randn(1, T, 1024), torch.arange(T, dtype=torch.float32)[None])
    assert sample.shape == (1, T, 655) and cam.shape == (1, T, 3) and conf.shape == (1, T, 6)
    assert torch.allclose(sample[0, :, 456:640], sample[0, :1, 456:640].expand(T, -1))  # identity/scale per clip
    assert (cam[..., 0] >= 0.25).all()
    d = M.decode(sample, torch.zeros(655), torch.ones(655))
    assert d["body_pose"].shape == (1, T, 228) and d["scale_params"].shape == (1, T, 57)
    assert torch.all(d["scale_params"][..., 0] == 1)


def test_rollout_static_camera_zero_velocity():
    T = 10
    gv = torch.zeros(1, T, 3)
    gv[..., 1] = 0.3
    orient, transl = M.rollout_world(gv, torch.zeros(1, T, 3), torch.zeros(1, T, 3),
                                     torch.tensor([1., 0, 0, 0, 1, 0]).expand(1, T, 6))
    assert torch.allclose(transl, torch.zeros_like(transl))
    expect = M.axis_angle_to_matrix(torch.tensor([0, 0, math.pi])) @ M.axis_angle_to_matrix(gv[0, 0])
    torch.testing.assert_close(M.axis_angle_to_matrix(orient[0]), expect.expand(T, 3, 3), atol=1e-5, rtol=0)


# ------------------------------------------------------------------------------------------------ smoothing
def test_so3_log_exp_roundtrip():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(500, 3))
    v = v / np.linalg.norm(v, axis=-1, keepdims=True) * rng.uniform(0, 3.0, size=(500, 1))
    v[:5] *= 1e-7
    R = S._exp(v)
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
    np.testing.assert_allclose(S._log(R), v, atol=1e-9)


def _names():
    sides = ["Left", "Right"]
    names = ["Hips"] + [s + p for s in sides for p in S.LEG]
    return names + [f"J{i}" for i in range(77 - len(names))]


def test_smoothing_keeps_constant_motion_and_shapes():
    n = 40
    rng = np.random.default_rng(5)
    p = {"global_orient": np.tile(rng.normal(size=3) * 0.3, (n, 1)), "body_pose": np.tile(rng.normal(size=228) * 0.2, (n, 1)),
         "transl": np.tile([0.1, 0.9, -0.2], (n, 1))}
    for level in ("weak", "normal", "strong"):
        out = S.smooth_parameters(p, _names(), level, 30)
        for k in out:
            assert out[k].shape == p[k].shape and out[k].dtype == np.float32
            np.testing.assert_allclose(out[k], p[k], atol=1e-5)
    noisy = {k: v + rng.normal(size=v.shape) * 0.02 for k, v in p.items()}
    out = S.smooth_parameters(noisy, _names(), "strong", 30)
    jitter = lambda a: np.abs(np.diff(a, axis=0)).mean()  # noqa: E731
    assert jitter(out["body_pose"]) < jitter(noisy["body_pose"])
    np.testing.assert_allclose(out["transl"][:, 1], noisy["transl"][:, 1], atol=1e-6)  # root height kept


# ------------------------------------------------------------------------------------------------ engine plumbing
def test_frame_source_kinds():
    frames = [np.zeros((4, 4, 3), np.uint8)] * 3
    src = _FrameSource(frames)
    assert len(list(src.open())) == 3 and len(list(src.open())) == 3
    src = _FrameSource(lambda: iter(frames))
    assert len(list(src.open())) == 3 and len(list(src.open())) == 3
    src = _FrameSource(iter(frames))
    list(src.open())
    with pytest.raises(ValueError):
        src.open()


def test_prefetch_chunks_errors_and_cancel():
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(10)]
    got = list(_prefetch(iter(frames), 7, 3, lambda t, f: int(f[0, 0, 0]), None))
    assert [s for s, _ in got] == [0, 3, 6] and sum((x for _, x in got), []) == list(range(7))

    def bad(t, f):
        if t == 4:
            raise RuntimeError("boom")
        return t
    with pytest.raises(RuntimeError, match="boom"):
        list(_prefetch(iter(frames), 10, 2, bad, None))
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        list(_prefetch(iter(frames), 10, 2, lambda t, f: t, ev))


def test_reconstruct_option_checks():
    eng = GemxEngine("cpu", log=lambda m: None)
    with pytest.raises(RuntimeError):
        eng.reconstruct([], 30.0, boxes=np.zeros((5, 4)))
    eng.detector = object()  # pretend loaded: the checks run before any model call
    with pytest.raises(ValueError):
        eng.reconstruct([], 30.0, boxes=np.zeros((5, 4)), options={"smoothing": "max"})
    with pytest.raises(ValueError):
        eng.reconstruct([], 25.0, boxes=np.zeros((5, 4)))
    with pytest.raises(ValueError):
        eng.reconstruct([], 30.0, boxes=np.zeros((3, 4)))
    with pytest.raises(ValueError):
        eng.reconstruct([], 30.0, boxes=np.zeros((1801, 4)))
    with pytest.raises(ValueError):
        eng.reconstruct(iter([]), 30.0, boxes=None)  # no boxes, no SAM 3.1


# ------------------------------------------------------------------------------------------------ SOMA
def _rot_deg(a, b):
    r = np.swapaxes(a[..., :3, :3], -1, -2) @ b[..., :3, :3]
    return np.degrees(np.arccos(np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def test_soma_matches_official_vectors():
    asset, vec = _soma_paths()
    if asset is None or vec is None:
        pytest.skip("SOMA asset or test vectors not available")
    from rmbg_app.engines.gemx.soma import SomaBody
    body = SomaBody.load(str(asset), "cpu")
    z = np.load(vec)
    for tag in ("rand", "clip"):
        p = {k: torch.from_numpy(z[f"{tag}_in_{k}"]) for k in
             ("global_orient", "body_pose", "identity_coeffs", "scale_params", "transl")}
        ident = body.prepare(p["identity_coeffs"][0], p["scale_params"][0])
        tr, v = body.pose(ident, p["global_orient"], p["body_pose"], p["transl"])
        assert np.abs(tr.numpy()[..., :3, 3] - z[f"{tag}_transforms"][..., :3, 3]).max() < 2e-5  # metres
        assert _rot_deg(tr.numpy(), z[f"{tag}_transforms"]).max() < 0.5
        assert np.abs(v.numpy() - z[f"{tag}_vertices"]).max() < 2e-5


def test_rollout_moving_camera_path_runs():
    T = 12
    turn = M.axis_angle_to_matrix(torch.tensor([0.0, 0.01, 0.0]))
    ang = turn[:2, :].reshape(6).expand(1, T, 6)  # 6D of a small per-frame yaw
    orient, transl = M.rollout_world(torch.zeros(1, T, 3), torch.ones(1, T, 3) * 0.01, torch.zeros(1, T, 3), ang)
    assert torch.isfinite(orient).all() and torch.isfinite(transl).all()
    assert not torch.allclose(orient[0, 0], orient[0, -1])  # yaw accumulates with the camera turn


def test_exact_fp32_restores_tf32_flags():
    from rmbg_app.engines.gemx.engine import _exact_fp32
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        with _exact_fp32():
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
