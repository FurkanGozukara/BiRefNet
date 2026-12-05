"""VRMBG-3.0: 6-channel BiRefNet build, engine temporal-state logic (stub model, CPU), scene-cut detector, and one
GPU smoke test with real weights (skipped without CUDA or weights)."""
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from rmbg_app.engines import birefnet_arch as arch
from rmbg_app.engines import vrmbg3_engine as ve
from rmbg_app.engines.vrmbg3_engine import SceneCutDetector, VRMBG3Engine, detect_scene_cut

HAS_CUDA = torch.cuda.is_available()


def _weights():
    cands = [os.environ.get("RMBG_VRMBG3_WEIGHTS", "")]
    try:
        from rmbg_app.config import MODELS_DIR

        cands += [os.path.join(MODELS_DIR, "vrmbg3", f) for f in ("vrmbg3_int8_convrot.safetensors", "vrmbg3_fp16.safetensors")]
    except Exception:
        pass
    dev = Path(__file__).resolve().parents[2] / "dev_work"
    cands += [str(dev / "hosted/RMBG_BiRefNet/vrmbg3/vrmbg3_int8_convrot.safetensors"),
              str(dev / "sources/vrmbg3/model.safetensors")]
    return next((c for c in cands if c and os.path.isfile(c)), None)


# ------------------------------------------------------------------------------------------------ architecture
def test_build_default_is_3_channels_and_6_channel_variant():
    m3 = arch.build_birefnet("swin_v1_t")
    m6 = arch.build_birefnet("swin_v1_t", in_channels=6)
    assert m3.in_channels == 3 and m6.in_channels == 6
    assert tuple(m3.bb.patch_embed.proj.weight.shape) == (96, 3, 4, 4)
    assert tuple(m6.bb.patch_embed.proj.weight.shape) == (96, 6, 4, 4)
    k3 = {k: tuple(v.shape) for k, v in m3.state_dict().items()}
    k6 = {k: tuple(v.shape) for k, v in m6.state_dict().items()}
    assert k3.keys() == k6.keys()
    assert [k for k in k3 if k3[k] != k6[k]] == ["bb.patch_embed.proj.weight"]


def test_6_channel_forward_uses_rgb_for_decoder_and_prior_for_backbone():
    torch.manual_seed(0)
    m = arch.build_birefnet("swin_v1_t", in_channels=6).eval()
    arch.DCN["impl"] = "torchvision"
    x = torch.randn(1, 6, 128, 128)
    with torch.inference_mode():
        y = m(x)[-1]
        assert tuple(y.shape) == (1, 1, 128, 128)
        x2 = x.clone()
        x2[:, 3:] = 0
        y2 = m(x2)[-1]
    assert not torch.allclose(y, y2)  # the prior channels reach the backbone


def test_vrmbg3_state_dict_layout_matches_weights():
    w = _weights()
    if w is None:
        pytest.skip("VRMBG-3.0 weights not found")
    from safetensors import safe_open

    m = arch.build_birefnet("swin_v1_l", in_channels=6)
    with safe_open(w, "pt") as f:
        keys = set(f.keys())
        if any(k.endswith(".comfy_quant") for k in keys):
            keys = {k for k in keys if not k.endswith((".comfy_quant", ".weight_scale"))}
        assert keys == set(m.state_dict().keys())
        assert tuple(f.get_slice("bb.patch_embed.proj.weight").get_shape()) == (192, 6, 4, 4)


# ------------------------------------------------------------------------------------------------ engine logic
class _Stub(nn.Module):
    """logit = 4 * mean(prior channels) + 0.1 * mean(rgb channels): checks the prior wiring without a real model."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.detach().clone())
        return [4.0 * x[:, 3:].mean(1, keepdim=True) + 0.1 * x[:, :3].mean(1, keepdim=True)]


def _stub_engine(size=256):
    e = VRMBG3Engine("cpu", log=lambda m: None)
    e.model, e.precision, e._dt, e.cuda_graphs = _Stub(), "fp32", torch.float32, False
    e.size = 0
    e.set_size(size)
    return e


def _frame(seed, h=120, w=200):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_engine_prior_is_previous_normalized_rgb_times_alpha():
    e = _stub_engine()
    a0 = e.step(_frame(0))
    assert a0.shape == (120, 200) and a0.dtype == np.float32 and 0 <= a0.min() and a0.max() <= 1
    x0 = e.model.calls[0]
    assert x0.shape == (1, 6, 256, 256)
    assert torch.count_nonzero(x0[:, 3:]) == 0  # first frame: zero prior
    alpha0 = torch.sigmoid(e.model(x0)[-1])
    e.step(_frame(1))
    x1 = e.model.calls[-1]
    torch.testing.assert_close(x1[:, 3:], x0[:, :3] * alpha0, rtol=1e-5, atol=1e-5)
    e.reset()
    e.step(_frame(2))
    assert torch.count_nonzero(e.model.calls[-1][:, 3:]) == 0


def test_engine_card_preprocessing_matches_cv2_and_normalize():
    import cv2

    e = _stub_engine(256)
    f = _frame(3, 300, 500)
    e.step(f)
    ref = cv2.resize(f, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    ref = (ref - np.array(ve.MEAN, np.float32)) / np.array(ve.STD, np.float32)
    got = e.model.calls[0][0, :3].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-5)


def test_process_streams_resets_on_cut_and_cancels():
    e = _stub_engine()
    a, b = _frame(10), np.full((120, 200, 3), 255, np.uint8)
    frames = [a, a, a, b, b]
    out = list(e.process(iter(frames)))
    assert len(out) == 5 and all(o.shape == (120, 200) for o in out)
    assert e.scene_cuts == [3]
    assert torch.count_nonzero(e.model.calls[3][:, 3:]) == 0  # the cut frame got the zero prior
    assert torch.count_nonzero(e.model.calls[4][:, 3:]) > 0
    ev = threading.Event()
    gen = e.process(iter(frames), cancel=ev, scene_cut=None)
    next(gen)
    ev.set()
    with pytest.raises(ve.Cancelled):
        list(gen)


def test_predict_image_keeps_video_state():
    e = _stub_engine()
    e.step(_frame(0))
    prev = e._state["prev"].clone(), e._state["pa"].clone()
    img = e.predict_image(_frame(5))
    assert img.shape == (120, 200)
    assert torch.count_nonzero(e.model.calls[-1][:, 3:]) == 0
    torch.testing.assert_close(e._state["prev"], prev[0])
    torch.testing.assert_close(e._state["pa"], prev[1])
    e.predict_image(_frame(5), passes=2)
    assert torch.count_nonzero(e.model.calls[-1][:, 3:]) > 0  # second pass uses the first pass as prior


# ------------------------------------------------------------------------------------------------ scene cuts
def test_scene_cut_detector():
    rng = np.random.default_rng(0)
    base = (np.linspace(0, 255, 640)[None, :, None] * np.ones((360, 1, 3))).astype(np.uint8)
    noisy = np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    shifted = np.roll(base, 12, axis=1)
    other = (255 - base[:, ::-1] // 3).astype(np.uint8)
    d = SceneCutDetector()
    assert d(base) is False  # first frame
    assert d(noisy) is False
    assert d(shifted) is False  # motion keeps the histogram
    assert d(other) is True
    assert detect_scene_cut(base, other) and not detect_scene_cut(base, noisy)


# ------------------------------------------------------------------------------------------------ GPU smoke
@pytest.mark.skipif(not HAS_CUDA or _weights() is None, reason="needs CUDA and VRMBG-3.0 weights")
def test_gpu_smoke_real_weights():
    w = _weights()
    e = VRMBG3Engine("cuda", log=lambda m: None)
    e.load({"weights": w}, precision="int8" if "int8" in os.path.basename(w) else "fp16", size=768)
    h, w_ = 360, 640
    yy, xx = np.mgrid[0:h, 0:w_]
    frames = []
    for t in range(4):
        f = np.full((h, w_, 3), 40, np.uint8)
        f[(yy - 180) ** 2 + (xx - 260 - 10 * t) ** 2 < 90 ** 2] = (230, 180, 140)
        frames.append(f)
    out = list(e.process(iter(frames)))
    assert len(out) == 4
    for a in out:
        assert a.shape == (h, w_) and a.dtype == np.float32 and np.isfinite(a).all()
        assert 0.0 <= a.min() and a.max() <= 1.0
    t = e.step(frames[0], as_tensor=True)
    assert t.is_cuda and tuple(t.shape) == (h, w_)
    img = e.predict_image(frames[0])
    e.reset()
    first = e.step(frames[0])
    np.testing.assert_allclose(img, first, atol=1e-4)
    e.unload()


def test_peak_vram_estimate_monotonic():
    est = VRMBG3Engine.peak_vram_estimate_gb
    assert est("int8", 1024) == pytest.approx(3.04)
    vals = [est("int8", s) for s in (512, 768, 896, 1024, 1280, 1536, 2048)]
    assert vals == sorted(vals)
    assert est("fp32", 1024) > est("fp16", 1024) > est("int8", 1024)
