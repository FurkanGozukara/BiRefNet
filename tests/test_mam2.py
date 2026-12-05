"""Matting Anything 2: converter (LoRA merge), prompt validation, trimap sampling, frame/alpha spools, state-dict
layout vs the hosted files, cancel, and one GPU smoke test with real weights (skipped without CUDA or weights)."""
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmbg_app.engines.mam2 import convert
from rmbg_app.engines.mam2.engine import (Cancelled, MAM2Engine, _AlphaSpool, _FrameSource, matter_size)

HAS_CUDA = torch.cuda.is_available()
DEV = Path(__file__).resolve().parents[2] / "dev_work"
HOST = DEV / "hosted/RMBG_BiRefNet/mam2"


def _weights():
    cands = []
    env_main, env_matter = os.environ.get("RMBG_MAM2_MAIN", ""), os.environ.get("RMBG_MAM2_MATTER", "")
    if env_main and env_matter:
        cands.append({"main": env_main, "matter": env_matter})
    try:
        from rmbg_app.config import MODELS_DIR

        d = os.path.join(MODELS_DIR, "mam2")
        cands.append({"main": os.path.join(d, "mam2_main_bf16.safetensors"),
                      "matter": os.path.join(d, "mam2_matter_bf16.safetensors")})
    except Exception:
        pass
    cands.append({"main": str(HOST / "mam2_main_bf16.safetensors"), "matter": str(HOST / "mam2_matter_bf16.safetensors")})
    return next((c for c in cands if all(os.path.isfile(p) for p in c.values())), None)


# ------------------------------------------------------------------------------------------------ converter
def test_lora_merge_is_exact_for_linear_and_conv():
    g = torch.Generator().manual_seed(0)
    p = convert.TRUNK_PREFIX
    sd = {
        f"{p}blocks.0.attn.qkv.base_layer.weight": torch.randn(432, 144, generator=g),
        f"{p}blocks.0.attn.qkv.base_layer.bias": torch.randn(432, generator=g),
        f"{p}blocks.0.attn.qkv.lora_A.default.weight": torch.randn(16, 144, generator=g),
        f"{p}blocks.0.attn.qkv.lora_B.default.weight": torch.randn(432, 16, generator=g),
        f"{p}patch_embed.proj.base_layer.weight": torch.randn(144, 3, 7, 7, generator=g),
        f"{p}patch_embed.proj.lora_A.default.weight": torch.randn(16, 3, 7, 7, generator=g),
        f"{p}patch_embed.proj.lora_B.default.weight": torch.randn(144, 16, 1, 1, generator=g),
        "sam_mask_decoder.iou_token.weight": torch.randn(1, 256, generator=g),
    }
    out = convert.canonical_main_state({"model": sd})
    assert set(out) == {"image_encoder.trunk.blocks.0.attn.qkv.weight", "image_encoder.trunk.blocks.0.attn.qkv.bias",
                        "image_encoder.trunk.patch_embed.proj.weight", "pdd.iou_token.weight"}
    w = sd[f"{p}blocks.0.attn.qkv.base_layer.weight"].double()
    a = sd[f"{p}blocks.0.attn.qkv.lora_A.default.weight"].double()
    b = sd[f"{p}blocks.0.attn.qkv.lora_B.default.weight"].double()
    ref = (w + b @ a).float()  # alpha 16 / rank 16 = 1
    assert torch.equal(out["image_encoder.trunk.blocks.0.attn.qkv.weight"], ref)
    # conv LoRA: conv(x, W) + conv1x1(conv(x, A), B) == conv(x, merged)
    x = torch.randn(1, 3, 32, 32, generator=g, dtype=torch.float64)
    wc = sd[f"{p}patch_embed.proj.base_layer.weight"].double()
    ac = sd[f"{p}patch_embed.proj.lora_A.default.weight"].double()
    bc = sd[f"{p}patch_embed.proj.lora_B.default.weight"].double()
    y_ref = F.conv2d(x, wc, stride=4, padding=3) + F.conv2d(F.conv2d(x, ac, stride=4, padding=3), bc)
    y = F.conv2d(x, out["image_encoder.trunk.patch_embed.proj.weight"].double(), stride=4, padding=3)
    assert (y - y_ref).abs().max().item() < 1e-4


def test_half_state_keeps_norms_fp32():
    from rmbg_app.engines.mam2.mematte import build_matter

    with torch.device("meta"):
        m = build_matter()
    names = convert.matmul_param_names(m)
    assert "backbone.blocks.0.attn.qkv.weight" in names
    norm_params = {f"{mn}.{pn}" for mn, mod in m.named_modules()
                   if isinstance(mod, (torch.nn.LayerNorm, torch.nn.BatchNorm2d)) for pn, _ in mod.named_parameters()}
    assert norm_params and not (norm_params & names)


def test_hosted_files_match_model_layout():
    """Hosted safetensors load strictly into the vendored modules (all keys, no extras)."""
    from safetensors import safe_open

    from rmbg_app.engines.mam2.mematte import build_matter
    from rmbg_app.engines.mam2.tracker import MAM2Tracker

    files = {"main": HOST / "mam2_main_bf16.safetensors", "matter": HOST / "mam2_matter_bf16.safetensors"}
    if not all(f.is_file() for f in files.values()):
        pytest.skip("hosted MAM2 files not built")
    with torch.device("meta"):
        models = {"main": MAM2Tracker(), "matter": build_matter()}
    for k, f in files.items():
        with safe_open(str(f), "pt") as h:
            keys = set(h.keys())
            dtypes = {n: h.get_slice(n).get_dtype() for n in keys}
        want = set(models[k].state_dict())
        assert keys == want, (k, sorted(keys ^ want)[:10])
        half = convert.matmul_param_names(models[k])
        assert all(dtypes[n] == "BF16" for n in half)
        assert all(dtypes[n] in ("F32", "I64") for n in keys - half)


def test_batchnorm_folding_is_exact():
    from rmbg_app.engines.mam2 import mematte as mm

    torch.manual_seed(0)
    dec = mm.DetailCapture().eval()
    for m in dec.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    feats = torch.randn(1, 384, 4, 6)
    img = torch.randn(1, 4, 64, 96)
    with torch.inference_mode():
        ref = dec(feats, img)
        n = mm.fold_batchnorm(dec)
        got = dec(feats, img)
    assert n >= 4 and not any(isinstance(m, torch.nn.BatchNorm2d) for m in dec.modules())
    assert (ref - got).abs().max().item() < 1e-5


# ------------------------------------------------------------------------------------------------ engine helpers
def test_matter_size_caps_long_edge_and_never_upscales():
    assert matter_size(1080, 1920, None) == (1080, 1920)
    assert matter_size(1080, 1920, 0) == (1080, 1920)
    assert matter_size(2160, 3840, 1920) == (1080, 1920)
    assert matter_size(4096, 2160, 2048) == (2048, 1080)
    assert matter_size(720, 1280, 4096) == (720, 1280)


def test_prompt_validation():
    norm = MAM2Engine._norm_prompts
    by = norm([{"frame_index": 5, "obj_id": 2, "box": [0, 0, 10, 10]}, {"points": [[1, 2]]},
               {"frame_index": 5, "object_id": 3, "mask": np.zeros((4, 4), bool)}])
    assert list(by) == [0, 5] and [p["obj_id"] for p in by[5]] == [2, 3] and by[0][0]["obj_id"] == 1
    with pytest.raises(ValueError):
        norm([])
    with pytest.raises(ValueError):
        norm([{"frame_index": 0}])
    with pytest.raises(ValueError):
        norm([{"box": [0, 0, 1, 1], "mask": np.ones((2, 2))}])
    with pytest.raises(ValueError):
        norm([{"points": [[1, 1]], "labels": [2]}])
    with pytest.raises(ValueError):
        norm([{"box": [0, 0, 1, 1]}, {"points": [[1, 1]]}])  # same (frame, object) twice
    with pytest.raises(ValueError):
        norm([{"frame_index": -1, "box": [0, 0, 1, 1]}])


@pytest.mark.parametrize("video_hw,out_hw", [((1080, 2048), (1080, 2048)), ((1080, 2048), (540, 1024)),
                                             ((2160, 3840), (1080, 1920)), ((1000, 700), (613, 429))])
def test_trimap_sampling_matches_full_resize(video_hw, out_hw):
    """_trimap_at == upstream bilinear 1024 -> video size, argmax, *128/255, nearest -> matter size."""
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(1, 3, 64, 64, generator=g)
    tri = F.interpolate(logits, size=(1024, 1024), mode="bilinear", align_corners=False)
    full = F.interpolate(tri, size=video_hw, mode="bilinear", align_corners=False)
    ref = (full.argmax(1, keepdim=True) * 128).clamp(max=255).float() / 255
    if out_hw != video_hw:
        ref = F.interpolate(ref, size=out_hw, mode="nearest")
    got = MAM2Engine._trimap_at(tri, video_hw, out_hw)
    assert got.shape == ref.shape
    assert (got != ref).float().mean().item() < 1e-4  # ties at exact class boundaries only


def _frames(n, h=6, w=8):
    return [(i, np.full((h, w, 3), i, np.uint8)) for i in range(n)]


def test_frame_source_iterator_spools_and_reads_backward(tmp_path):
    src = _FrameSource(iter(_frames(10)), str(tmp_path))
    assert src.get(4)[0, 0, 0] == 4           # frames 0..4 spooled
    src.protect_upto = 4
    fwd = src.forward(4)
    got = [next(fwd)[0] for _ in range(3)]     # 4 (spooled), 5, 6 (live)
    assert got == [4, 5, 6]
    back = [(i, int(rgb[0, 0, 0])) for i, rgb in src.backward(4)]
    assert back == [(4, 4), (3, 3), (2, 2), (1, 1), (0, 0)]
    assert [i for i, _ in fwd] == [7, 8, 9]
    assert src.ended_at == 10
    src.close()
    assert not any(tmp_path.iterdir())


def test_frame_source_callable_backward_in_chunks():
    data = _frames(23)
    calls = []

    def fn(s, e):
        calls.append((s, e))
        e = len(data) if e is None else min(e, len(data))
        yield from data[s:e]

    src = _FrameSource(fn)
    nbytes = data[0][1].nbytes
    back = [i for i, _ in src.backward(20, chunk_bytes=5 * nbytes)]
    assert back == list(range(20, -1, -1))
    assert max(e - s for s, e in calls if e is not None) <= 5
    with pytest.raises(IndexError):
        src.get(50)


def test_frame_source_rejects_gaps():
    src = _FrameSource(iter([(0, np.zeros((2, 2, 3), np.uint8)), (2, np.zeros((2, 2, 3), np.uint8))]))
    with pytest.raises(ValueError):
        src.get(1)


def test_alpha_spool_roundtrip(tmp_path):
    sp = _AlphaSpool(str(tmp_path))
    a = np.random.default_rng(0).random((37, 53), dtype=np.float32)
    sp.put(3, 1, a)
    sp.put(3, 2, 1 - a)
    sp.flush()
    assert np.abs(sp.get(3, 1) - a).max() <= 0.5 / 65535 + 1e-7
    assert np.abs(sp.get(3, 2) - (1 - a)).max() <= 0.5 / 65535 + 1e-7
    sp.close()
    assert not any(tmp_path.iterdir())


def test_precision_resolution_on_cpu():
    eng = MAM2Engine("cpu", log=lambda m: None)
    assert eng._resolve_precision("bf16") == "fp32"
    assert eng._resolve_precision("auto") == "fp32"
    with pytest.raises(ValueError):
        eng._resolve_precision("int4")


def test_track_video_honours_cancel_and_requires_model():
    eng = MAM2Engine("cpu", log=lambda m: None)
    with pytest.raises(RuntimeError):
        next(eng.track_video(iter(_frames(3)), [{"box": [0, 0, 4, 4]}]))
    eng.tracker = object()  # cancel is checked before any model call
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        next(eng.track_video(iter(_frames(3)), [{"box": [0, 0, 4, 4]}], cancel=ev))


# ------------------------------------------------------------------------------------------------ GPU smoke test
@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_gpu_smoke_tracks_box_prompt_on_later_frame(out_dir):
    paths = _weights()
    if paths is None:
        pytest.skip("MAM2 weights not found")
    h, w = 360, 640
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for i in range(6):  # a bright disc moving right on a textured background
        img = ((xx * 3 + yy * 5) % 64 + 40).astype(np.uint8)[..., None].repeat(3, 2)
        disc = (xx - (200 + 20 * i)) ** 2 + (yy - 180) ** 2 < 70 ** 2
        img[disc] = (230, 60, 50)
        frames.append((i, img))
    eng = MAM2Engine("cuda", log=lambda m: None)
    eng.load(paths, "bf16")
    prog = []
    got = list(eng.track_video(lambda s, e: iter(frames[s:e]), [{"frame_index": 2, "obj_id": 1,
                                                                   "box": [150, 100, 330, 260]}],
                               matter_max_size=512, progress=lambda m, f: prog.append(f)))
    assert [i for i, _ in got] == list(range(6))
    for i, al in got:
        a = al[1]
        assert a.shape == (h, w) and a.dtype == np.float32 and 0 <= a.min() and a.max() <= 1
        disc = (xx - (200 + 20 * i)) ** 2 + (yy - 180) ** 2 < 60 ** 2
        assert a[disc].mean() > 0.8 and a[~((xx - (200 + 20 * i)) ** 2 + (yy - 180) ** 2 < 85 ** 2)].mean() < 0.1
    assert prog and prog[-1] == pytest.approx(1.0, abs=0.2)
    alpha = eng.matte_image(frames[0][1], {"points": [[200, 180]]})
    assert alpha.shape == (h, w)
    eng.unload()
