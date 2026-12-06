"""CorridorKey engine tests: fast CPU unit tests with tiny random models + one GPU smoke test with real weights."""
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmbg_app.engines.corridorkey import (CorridorKeyEngine, Cancelled, auto_screen, chroma_hint,
                                          default_hint_params, prepare_hint, shape_hint)
from rmbg_app.engines.corridorkey import color, fast_ops, hiera
from rmbg_app.engines.corridorkey.engine import _wh, aspect_size, estimate_vram_gb, int8_selector
from rmbg_app.engines.corridorkey.model import GreenFormer

HAS_CUDA = torch.cuda.is_available()
ROOT = Path(__file__).resolve().parents[1]


def _weights():
    for p in (ROOT / "pretrained_models" / "corridorkey" / "corridorkey_green_fp16.safetensors",
              ROOT.parent / "dev_work" / "hosted" / "RMBG_BiRefNet" / "corridorkey" / "corridorkey_green_fp16.safetensors"):
        if p.is_file():
            return str(p)
    return None


def _green_frame(h=96, w=128, screen=(30, 170, 50)):
    img = np.empty((h, w, 3), np.uint8)
    img[:] = screen
    yy, xx = np.mgrid[0:h, 0:w]
    disk = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (min(h, w) * 0.3) ** 2
    img[disk] = (200, 120, 90)
    return img, disk


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    """Random GreenFormer at 256 px saved as safetensors (keys match the real checkpoint)."""
    from safetensors.torch import save_file

    torch.manual_seed(0)
    m = GreenFormer(img_size=(256, 256))
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    p = tmp_path_factory.mktemp("ck") / "tiny.safetensors"
    save_file(sd, str(p))
    return str(p)


def test_unroll_reroll_roundtrip():
    h = hiera.Hiera(img_size=(256, 320), in_chans=4)
    x = torch.randn(2, (256 // 4) * (320 // 4), 112)
    u = h.unroll(x)
    r = h.reroll(u, 0)  # stage-0 reroll undoes the whole unroll
    assert r.shape == (2, 64, 80, 112)
    assert torch.equal(r.reshape(2, -1, 112), x)


def test_model_shapes_and_range():
    m = GreenFormer(img_size=(256, 256)).eval()
    with torch.inference_mode():
        out = m(torch.randn(1, 4, 256, 256))
    assert out["alpha"].shape == (1, 1, 256, 256) and out["fg"].shape == (1, 3, 256, 256)
    assert 0 <= float(out["alpha"].min()) and float(out["alpha"].max()) <= 1


def test_fast_path_matches_reference():
    torch.manual_seed(0)
    m = GreenFormer(img_size=(256, 256)).eval()
    for bn in (m.alpha_decoder.bn, m.fg_decoder.bn):  # non-trivial BatchNorm stats to exercise the fold
        bn.running_mean.uniform_(-0.5, 0.5)
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.data.uniform_(0.5, 1.5)
        bn.bias.data.uniform_(-0.2, 0.2)
    x = torch.randn(1, 4, 256, 256)
    with torch.inference_mode():
        ref = m(x)
        m.enable_fast()
        out = m(x)
    assert m.alpha_decoder is None and m.refiner.channels_last
    for k in ("alpha", "fg"):
        assert out[k].shape == ref[k].shape
        assert float((out[k] - ref[k]).abs().max()) < 1e-4


def test_int8_selector_scopes():
    lin = torch.nn.Linear(112, 448)
    wide = torch.nn.Linear(448, 1792)
    cls = torch.nn.Linear(256, 1)
    assert int8_selector("blocks")("encoder.model.blocks.0.mlp.fc1", lin)
    assert not int8_selector("blocks")("fast.lin_c1", lin)
    assert int8_selector("all")("fast.lin_c1", lin) and not int8_selector("all")("fast.cls_a", cls)
    assert not int8_selector("wide")("encoder.model.blocks.0.mlp.fc1", lin)
    assert int8_selector("wide")("encoder.model.blocks.5.mlp.fc1", wide)
    with pytest.raises(ValueError):
        int8_selector("nope")


def test_pos_embed_resize_identity_and_shape():
    p = torch.randn(1, 64 * 64, 8)
    assert torch.equal(hiera.resize_pos_embed(p, (64, 64), (64, 64)), p)
    assert hiera.resize_pos_embed(p, (64, 64), (32, 48)).shape == (1, 32 * 48, 8)


def test_working_size_validation():
    assert _wh(2048) == (2048, 2048)
    assert _wh((1536, 1024)) == (1536, 1024)
    with pytest.raises(ValueError):
        _wh(1000)
    assert aspect_size(3840, 2160) == (2048, 1152)
    assert estimate_vram_gb(1024) < estimate_vram_gb(2048)
    assert abs(estimate_vram_gb(2048) - 6.43) < 0.3 and abs(estimate_vram_gb(1536, cuda_graphs=False) - 3.50) < 0.3


def test_engine_cpu_key(tiny_ckpt):
    eng = CorridorKeyEngine("cpu", log=lambda m: None)
    eng.load({"weights": tiny_ckpt}, precision="fp16", screen="green", working_size=256)  # falls back to fp32 on CPU
    assert eng.precision == "fp32" and eng.size == (256, 256)
    rgb, disk = _green_frame()
    fg, a = eng.key(rgb, disk.astype(np.float32))
    assert fg.shape == (96, 128, 3) and fg.dtype == np.uint8
    assert a.shape == (96, 128) and a.dtype == np.float32 and 0 <= a.min() and a.max() <= 1
    # working-size change rebuilds the token layout and the position table
    fg2, a2 = eng.key(rgb, disk.astype(np.float32), working_size=320)
    assert eng.size == (320, 320) and eng.model.encoder.model.pos_embed.shape[1] == 80 * 80
    assert a2.shape == (96, 128)
    out = eng.key_batch([(rgb, disk), (rgb[:64, :80], disk[:64, :80].astype(np.uint8) * 255)], working_size=256)
    assert out[1][1].shape == (64, 80)
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        eng.key(rgb, disk, cancel=ev)
    frames = list(eng.key_video(iter([rgb, rgb]), iter([disk, disk]), total=2))
    assert len(frames) == 2
    eng.unload()
    assert eng.model is None


def test_engine_bad_screen(tiny_ckpt):
    with pytest.raises(ValueError):
        CorridorKeyEngine("cpu").load({"weights": tiny_ckpt}, screen="red")


def test_despill_limits_screen_channel():
    fg = torch.tensor([0.2, 0.9, 0.3]).view(1, 3, 1, 1)
    g = color.despill(fg, 1.0, 1)
    assert abs(float(g[0, 1]) - 0.25) < 1e-6
    assert abs(float(g.sum()) - float(fg.sum())) < 1e-6  # energy redistributed
    b = color.despill(torch.tensor([0.2, 0.3, 0.9]).view(1, 3, 1, 1), 1.0, 2)
    assert abs(float(b[0, 2]) - 0.25) < 1e-6
    assert torch.equal(color.despill(fg, 0.0, 1), fg)


def test_despeckle_removes_small_islands():
    a = torch.zeros(1, 1, 200, 200)
    a[:, :, 50:150, 50:150] = 1.0   # big subject
    a[:, :, 5:9, 5:9] = 1.0         # tracking marker (16 px)
    safe = color.despeckle_mask(a, area_px=100, dilation_px=3, blur_px=1)
    out = a * safe
    assert float(out[0, 0, 5:9, 5:9].max()) == 0.0
    assert float(out[0, 0, 60:140, 60:140].min()) > 1.0 - 1e-5  # blur rounding differs by build (0.9999999 on Linux)


def test_shape_hint_morphology():
    m = np.zeros((101, 101), np.float32)
    m[30:71, 30:71] = 1
    er = shape_hint(m, erode_px=5)
    di = shape_hint(m, dilate_px=5)
    assert er.sum() < m.sum() < di.sum()
    assert er[50, 50] == 1 and er[31, 31] == 0 and di[27, 50] == 1
    bl = shape_hint(m, blur_px=3)
    assert 0 < bl[30, 50] < 1
    t = shape_hint((m * 255).astype(np.uint8), threshold=0.5, as_numpy=False)
    assert isinstance(t, torch.Tensor)
    p = default_hint_params(2160, 3840, "coarse")
    assert p["erode_px"] == round(2160 * 0.004)
    assert default_hint_params(2160, 3840)["threshold"] is None
    assert np.allclose(prepare_hint(m), m)
    assert prepare_hint(m, preset="coarse").shape == m.shape
    with pytest.raises(ValueError):
        default_hint_params(10, 10, "nope")


def test_chroma_hint_and_auto_screen():
    rgb, disk = _green_frame(120, 160)
    h = chroma_hint(rgb, "green")
    assert h[disk].mean() > 0.95 and h[~disk].mean() < 0.05
    assert auto_screen(rgb) == "green"
    blue, _ = _green_frame(120, 160, screen=(25, 60, 190))
    assert auto_screen(blue) == "blue"
    gray, _ = _green_frame(120, 160, screen=(128, 128, 128))
    assert auto_screen(gray) is None
    assert CorridorKeyEngine.auto_screen(rgb) == "green"
    flat, fdisk = _green_frame(120, 160, screen=(102, 112, 67))  # flat / log-graded screen (uniform fallback)
    assert auto_screen(flat) == "green"
    assert auto_screen(flat, fdisk.astype(np.float32)) == "green"


def test_fast_group_norm_cpu_fallback():
    x = torch.randn(1, 16, 8, 8)
    w, b = torch.randn(16), torch.randn(16)
    assert torch.allclose(fast_ops.group_norm(x, 4, w, b, 1e-5, relu=True), F.relu(F.group_norm(x, 4, w, b, 1e-5)))


@pytest.mark.skipif(not HAS_CUDA or _weights() is None, reason="needs CUDA and the CorridorKey fp16 weights")
def test_gpu_smoke_real_weights():
    # Triton GroupNorm (NCHW + NHWC) matches PyTorch on a large map
    x = torch.randn(1, 64, 512, 512, device="cuda", dtype=torch.float16)
    w, b = torch.randn(64, device="cuda", dtype=torch.float16), torch.randn(64, device="cuda", dtype=torch.float16)
    ref = F.group_norm(x.float(), 8, w.float(), b.float(), 1e-5)
    assert float((fast_ops.group_norm(x, 8, w, b, 1e-5).float() - ref).abs().max()) < 0.02
    xc = x.contiguous(memory_format=torch.channels_last)
    assert float((fast_ops.group_norm(xc, 8, w, b, 1e-5).float() - ref).abs().max()) < 0.02
    eng = CorridorKeyEngine("cuda", log=lambda m: None)
    t0 = time.time()
    eng.load({"weights": _weights()}, precision="fp16", screen="green", working_size=1024)
    rgb, disk = _green_frame(540, 960)
    fg, a = eng.key(rgb, prepare_hint(disk.astype(np.float32)))
    assert fg.shape == (540, 960, 3) and a.shape == (540, 960)
    assert a[disk].mean() > 0.9 and a[~disk].mean() < 0.05, (a[disk].mean(), a[~disk].mean())
    # fused Triton post-processing == torch post-processing (uint8 rounding may differ by one level)
    eng.fused_post = False
    fg0, a0 = eng.key(rgb, prepare_hint(disk.astype(np.float32)))
    assert np.abs(fg.astype(int) - fg0.astype(int)).max() <= 1 and np.abs(a - a0).max() < 1e-6
    # fast path (channels-last decoders + refiner) gives the same key
    eng.load({"weights": _weights()}, precision="fp16", screen="green", working_size=1024, fast=True)
    fg2, a2 = eng.key(rgb, prepare_hint(disk.astype(np.float32)))
    assert np.abs(a2 - a0).mean() < 2e-3
    # pipelined video (GPU of frame i+1 overlapped with CPU despeckle of frame i) == per-frame key()
    eng.fused_post = True
    h = prepare_hint(disk.astype(np.float32))
    single = [eng.key(rgb, h), eng.key(rgb[::-1].copy(), h[::-1].copy())]
    piped = list(eng.key_video(iter([rgb, rgb[::-1].copy()]), iter([h, h[::-1].copy()]), total=2))
    for (f_s, a_s), (f_p, a_p) in zip(single, piped):
        assert np.array_equal(f_s, f_p) and np.array_equal(a_s, a_p)
    assert time.time() - t0 < 120
    eng.unload()


def test_chroma_hint_keeps_dark_clothes_on_a_dull_screen():
    """A dark, weakly saturated (teal) screen: a black shirt keys as subject, a shadow on the screen stays screen."""
    from rmbg_app.engines.corridorkey.hints import chroma_hint

    h, w = 240, 320
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (22, 112, 92)                    # dull teal screen (as in a real studio clip)
    img[:, 230:] = (14, 70, 58)               # the screen in shadow: same hue, darker
    img[80:200, 100:180] = (16, 20, 18)       # black T-shirt with a little green spill
    a = chroma_hint(img, "green")
    assert float(a[100:180, 115:165].mean()) > 0.9, float(a[100:180, 115:165].mean())
    assert float(a[10:60, 10:80].mean()) < 0.05
    assert float(a[20:220, 250:310].mean()) < 0.3, float(a[20:220, 250:310].mean())
