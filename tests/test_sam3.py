"""SAM 3.1 engine tests: fast CPU unit tests (no weights needed) + one GPU smoke test with the hosted weights."""
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from rmbg_app.engines.sam3 import Cancelled, SAM3Engine, SAM31Model
from rmbg_app.engines.sam3.common import apply_rotary_enc, compute_axial_cis, get_1d_sine_pe
from rmbg_app.engines.sam3.tracker import (MULTIPLEX, TrackGroup, apply_non_overlap, limit_points,
                                           select_closest_cond_frames)

HAS_CUDA = torch.cuda.is_available()
ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT.parent / "dev_work" / "demo_images" / "generated" / "44_five_men_arms_over_shoulders_street.png"


def _find(name):
    for d in (ROOT / "pretrained_models" / "sam3", ROOT.parent / "dev_work" / "hosted" / "RMBG_BiRefNet" / "sam3"):
        if (d / name).is_file():
            return str(d / name)
    return None


WEIGHTS = _find("sam3.1_multiplex_fp16.safetensors")
TOKENIZER = _find("tokenizer.json")


# ----------------------------------------------------------------------------- CPU unit tests

@pytest.mark.skipif(TOKENIZER is None, reason="tokenizer.json not available")
def test_tokenizer_matches_upstream_ids():
    from rmbg_app.engines.sam3.text import ClipTokenizer
    tok = ClipTokenizer(TOKENIZER, 32)
    ids = tok(["person", "a dancer in a red dress", "&amp; html entity", "coffee cup with   extra   spaces"])
    assert ids.shape == (4, 32)
    assert ids[0, :4].tolist() == [49406, 2533, 49407, 0]
    assert ids[1, :9].tolist() == [49406, 320, 11400, 530, 320, 736, 2595, 49407, 0]
    assert ids[2, :6].tolist() == [49406, 261, 18231, 28455, 49407, 0]
    assert ids[3, :8].tolist() == [49406, 2453, 1937, 593, 4231, 9006, 49407, 0]
    long = tok(["word " * 60])[0]
    assert long[-1].item() == 49407 and (long != 0).all()


def test_non_overlap_keeps_argmax_object():
    m = torch.tensor([[[[5.0, -1.0]]], [[[3.0, 2.0]]]])
    out = apply_non_overlap(m)
    assert out[0, 0, 0, 0] == 5.0 and out[1, 0, 0, 0] == -10.0
    assert out[0, 0, 0, 1] == -10.0 and out[1, 0, 0, 1] == 2.0
    single = torch.randn(1, 1, 4, 4)
    assert torch.equal(apply_non_overlap(single), single)


def test_limit_points_first_and_last_half():
    c = torch.arange(20, dtype=torch.float32).view(1, 20, 1).repeat(1, 1, 2)
    lab = torch.arange(20).view(1, 20)
    c2, l2 = limit_points(c, lab, 16)
    assert c2.shape[1] == 16
    assert l2[0].tolist() == list(range(8)) + list(range(12, 20))
    c3, l3 = limit_points(c[:, :5], lab[:, :5], 16)
    assert c3.shape[1] == 5


def test_select_closest_cond_frames():
    cond = {t: t for t in (0, 10, 20, 30, 40, 50)}
    sel, unsel = select_closest_cond_frames(26, cond, 4)
    assert set(sel) == {20, 30, 10, 40}
    assert set(unsel) == {0, 50}
    sel, unsel = select_closest_cond_frames(5, {0: 0, 9: 9}, 4)
    assert set(sel) == {0, 9} and not unsel


def test_track_group_mux_demux_and_trim():
    ids = list(range(MULTIPLEX + 3))
    g = TrackGroup(ids, "cpu")
    assert g.num_buckets == 2
    x = torch.randn(len(ids), 5)
    mx = g.mux(x)
    assert mx.shape == (2, MULTIPLEX, 5)
    assert torch.equal(g.demux(mx), x)
    assert g.valid_mask().sum().item() == len(ids)
    g.store(0, {"maskmem": 1, "obj_ptr": 2}, True)
    for t in range(1, 40):
        g.store(t, {"maskmem": 1, "obj_ptr": 2}, False)
    assert 0 in g.cond                                  # conditioning memory is never trimmed
    assert max(g.noncond) == 39 and min(g.noncond) >= 39 - 15
    assert all("maskmem" not in g.noncond[t] for t in g.noncond if 39 - t > 6)
    r = g.clone_for_direction(True)
    assert r.reverse and r.cond.keys() == g.cond.keys() and not r.noncond


def test_rope_and_sine_helpers():
    cis = compute_axial_cis(64, 4, 4, 10000.0)
    assert cis.shape == (16, 32) and cis.is_complex()
    q = torch.randn(1, 2, 16, 64)
    qo, ko = apply_rotary_enc(q, q.clone(), cis)
    assert torch.allclose(qo.norm(dim=-1), q.norm(dim=-1), atol=1e-4)  # a rotation keeps norms
    pe = get_1d_sine_pe(torch.tensor([0.0, 0.5]), 256)
    assert pe.shape == (2, 256)


def test_model_builds_on_meta_and_matches_hosted_keys():
    with torch.device("meta"):
        model = SAM31Model()
    keys = set(model.state_dict().keys())
    assert any(k.startswith("detector.backbone.vision_backbone.") for k in keys)
    assert any(k.startswith("tracker.model.") for k in keys)
    if WEIGHTS is None:
        pytest.skip("hosted weights not available")
    from safetensors import safe_open
    with safe_open(WEIGHTS, "pt") as f:
        file_keys = set(f.keys())
    assert keys == file_keys, (sorted(keys - file_keys)[:5], sorted(file_keys - keys)[:5])


def test_engine_requires_load():
    eng = SAM3Engine("cpu")
    with pytest.raises(RuntimeError):
        eng.segment_image(np.zeros((8, 8, 3), np.uint8), text="x")


# ----------------------------------------------------------------------------- GPU smoke (one test)

@pytest.mark.skipif(not HAS_CUDA or WEIGHTS is None or TOKENIZER is None or not DEMO.is_file(),
                    reason="needs CUDA, the hosted SAM 3.1 weights and the demo image")
def test_gpu_smoke_detect_click_track():
    from PIL import Image
    eng = SAM3Engine("cuda")
    eng.load({"model": WEIGHTS, "tokenizer": TOKENIZER}, "fp16")
    try:
        rgb = np.array(Image.open(DEMO).convert("RGB"))
        H, W = rgb.shape[:2]
        dets = eng.segment_image(rgb, text="person")
        assert len(dets) >= 3
        assert dets[0]["mask"].shape == (H, W) and dets[0]["mask"].dtype == np.float32
        assert all(dets[i]["score"] >= dets[i + 1]["score"] for i in range(len(dets) - 1))
        x0, y0, x1, y1 = dets[0]["box"]
        cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
        clicks = eng.segment_image(rgb, points=[[cx, cy]], point_labels=[1])
        assert len(clicks) == 3 and clicks[0]["mask"].shape == (H, W)
        # 4-frame clip (the image shifted by a few pixels per frame), mask prompt on frame 2 -> backward + forward
        small = np.array(Image.fromarray(rgb).resize((W // 2, H // 2)))
        frames = [(i, np.roll(small, 4 * i, axis=1)) for i in range(4)]
        prompt_mask = np.array(Image.fromarray((dets[0]["mask"] > 0.5).astype(np.uint8) * 255).resize((W // 2, H // 2))) > 127
        prompt_mask = np.roll(prompt_mask, 8, axis=1)
        got = list(eng.track_video(iter(frames), [{"frame_index": 2, "obj_id": 7, "mask": prompt_mask}], num_frames=4))
        assert [f for f, _ in got] == [0, 1, 2, 3]
        for f, masks in got:
            m = masks[7]
            assert m.shape == (H // 2, W // 2) and m.dtype == np.float32
            ref = np.roll(prompt_mask, 4 * (f - 2), axis=1)
            inter = np.logical_and(m > 0.5, ref).sum()
            union = np.logical_or(m > 0.5, ref).sum()
            assert inter / union > 0.7, (f, inter / union)
        ev = threading.Event()
        ev.set()
        with pytest.raises(Cancelled):
            list(eng.track_video(iter(frames), [{"frame_index": 0, "obj_id": 1, "mask": prompt_mask}], cancel=ev))
    finally:
        eng.unload()
        torch.cuda.empty_cache()


def test_despeckle_drops_islands_keeps_attached_parts():
    from rmbg_app.engines.sam3.sam3_engine import despeckle_logits

    t = torch.full((1, 1, 64, 64), -5.0)
    t[..., 10:40, 10:40] = 5.0        # the object
    t[..., 20:22, 40:60] = 5.0        # a thin strap joined to it: stays
    t[..., 55, 5] = 5.0               # stray specks: go
    t[..., 50, 50] = 5.0
    other = torch.full((1, 1, 64, 64), -5.0)
    other[..., 0:8, 0:8] = 5.0        # a small object on its own: one piece, stays
    out = despeckle_logits({1: t, 2: other})
    assert out[1][..., 55, 5].item() < 0 and out[1][..., 50, 50].item() < 0
    assert out[1][..., 25, 25].item() > 0 and out[1][..., 21, 58].item() > 0
    assert torch.equal(out[2], other) and t[..., 55, 5].item() > 0  # the tracker's own logits are untouched
