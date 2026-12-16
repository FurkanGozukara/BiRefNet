"""BEN3 + the shared DINOv3 ViT: RoPE tables and the ViT blocks against transformers' DINOv3 (random tiny weights),
key conversion, exact BatchNorm folding, the cv2-matching Lanczos resize, the engine contract on CPU (shapes, cancel,
progress, precision rules) and one GPU smoke test with real weights (skipped without CUDA or weights)."""
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmbg_app.engines import ben3_arch
from rmbg_app.engines import dinov3_vit as vit
from rmbg_app.engines.dino_engine import BEN3Engine, BiRefNetOptions, Cancelled, lanczos4_resize

HAS_CUDA = torch.cuda.is_available()
DEV = Path(__file__).resolve().parents[2] / "dev_work"


def _weights():
    cands = [os.environ.get("RMBG_BEN3_WEIGHTS", "")]
    try:
        from rmbg_app.config import MODELS_DIR

        cands.append(os.path.join(MODELS_DIR, "ben3", "ben3_fp16.safetensors"))
    except Exception:
        pass
    cands.append(str(DEV / "hosted/RMBG_BiRefNet/ben3/ben3_fp16.safetensors"))
    return next((c for c in cands if c and os.path.isfile(c)), None)


# ------------------------------------------------------------------------------------------------ RoPE / ViT
def test_rope_prefix_rows_leave_tokens_unchanged():
    cos, sin = vit.rope_tables(3, 5, 32, 100.0, 5, "cpu")
    assert cos.shape == sin.shape == (5 + 15, 32)
    assert torch.equal(cos[:5], torch.ones(5, 32)) and torch.equal(sin[:5], torch.zeros(5, 32))
    x = torch.randn(2, 4, 20, 32)
    y = vit.apply_rope(x, cos, sin)
    assert torch.equal(y[:, :, :5], x[:, :, :5])


def test_rope_tables_match_transformers():
    tr = pytest.importorskip("transformers.models.dinov3_vit.modeling_dinov3_vit")
    cfg = tr.DINOv3ViTConfig(hidden_size=128, num_attention_heads=2, rope_theta=100.0, patch_size=16)
    rope = getattr(tr, "DINOv3ViTRotaryEmbedding", None) or getattr(tr, "DINOv3ViTRopePositionEmbedding")
    ref_cos, ref_sin = rope(cfg).eval()(torch.zeros(1, 3, 16 * 6, 16 * 9))
    cos, sin = vit.rope_tables(6, 9, 64, 100.0, 0, "cpu")
    assert torch.allclose(cos, ref_cos, atol=1e-6) and torch.allclose(sin, ref_sin, atol=1e-6)


@pytest.mark.parametrize("gated", [False, True])
def test_vit_blocks_match_transformers_dinov3(gated):
    tr = pytest.importorskip("transformers.models.dinov3_vit.modeling_dinov3_vit")
    torch.manual_seed(0)
    cfg = tr.DINOv3ViTConfig(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                             num_register_tokens=4, patch_size=16, image_size=64, layerscale_value=0.5,
                             use_gated_mlp=gated, hidden_act="silu" if gated else "gelu")
    ref = tr.DINOv3ViTModel(cfg).eval()
    with torch.no_grad():  # LayerScale and tokens away from their init values
        for n, p in ref.named_parameters():
            if "lambda1" in n or "token" in n or "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    sd = vit.convert_hf({"encoder." + k: v for k, v in ref.state_dict().items()}, "encoder.", "enc.")
    mine = vit.DinoV3ViT(vit.ViTConfig(64, 3, 4, 96, swiglu=gated, qkv_bias=True)).eval()
    missing, unexpected = mine.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("enc.")}, strict=False)
    assert not missing and not unexpected
    x = torch.randn(2, 3, 64, 80)
    with torch.no_grad():
        hs = ref(pixel_values=x, output_hidden_states=True).hidden_states
        feats = mine(x, (0, 1, 2))
    for i, f in enumerate(feats):
        r = hs[i + 1][:, 1 + 4:].transpose(1, 2).reshape(2, 64, 4, 5)
        assert torch.allclose(f, r, atol=2e-5), (i, (f - r).abs().max())


def test_convert_hf_fuses_qkv_with_zero_k_bias():
    d = 8
    sd = {f"encoder.layer.0.attention.{n}_proj.weight": torch.full((d, d), float(i)) for i, n in enumerate("qkv")}
    sd["encoder.layer.0.attention.q_proj.bias"] = torch.ones(d)
    sd["encoder.layer.0.attention.v_proj.bias"] = torch.full((d,), 2.0)
    sd["encoder.layer.0.layer_scale1.lambda1"] = torch.ones(d)
    sd["encoder.embeddings.register_tokens"] = torch.zeros(1, 4, d)
    sd["encoder.embeddings.mask_token"] = torch.zeros(1, 1, d)
    sd["encoder.norm.weight"] = torch.ones(d)
    sd["seg_head.x"] = torch.ones(1)
    out = vit.convert_hf(sd, "encoder.", "encoder.")
    assert set(out) == {"encoder.blocks.0.attn.qkv.weight", "encoder.blocks.0.attn.qkv.bias", "encoder.blocks.0.ls1",
                        "encoder.reg_token", "seg_head.x"}
    assert torch.equal(out["encoder.blocks.0.attn.qkv.weight"][d:2 * d], torch.ones(d, d))
    assert torch.equal(out["encoder.blocks.0.attn.qkv.bias"], torch.cat([torch.ones(d), torch.zeros(d), torch.full((d,), 2.0)]))
    # transformers 5.x nests the layers under encoder.model.layer.N
    out5 = vit.convert_hf({k.replace("encoder.layer.", "encoder.model.layer."): v for k, v in sd.items()}, "encoder.", "encoder.")
    assert set(out5) == set(out)


# ------------------------------------------------------------------------------------------------ BEN3 head
def test_fold_batchnorm_is_exact():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(8, 8, 3, padding=1)
    bn = torch.nn.BatchNorm2d(8).eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.normal_()
        bn.bias.normal_()
    sd = {"u.conv1.weight": conv.weight.detach(), "u.conv1.bias": conv.bias.detach(),
          **{f"u.bn1.{k}": v for k, v in bn.state_dict().items()}}
    out = ben3_arch.fold_batchnorm(sd)
    assert set(out) == {"u.conv1.weight", "u.conv1.bias"}
    x = torch.randn(2, 8, 12, 12)
    with torch.no_grad():
        ref = bn(conv(x))
        got = F.conv2d(x, out["u.conv1.weight"], out["u.conv1.bias"], padding=1)
    assert torch.allclose(got, ref, atol=1e-5)


def test_convert_upstream_drops_unused_last_block():
    sd = {f"encoder.layer.{i}.norm1.weight": torch.ones(4) for i in range(12)}
    out = ben3_arch.convert_upstream(sd)
    assert sorted(int(k.split(".")[2]) for k in out) == list(range(11))
    assert ben3_arch.is_upstream(sd) and not ben3_arch.is_upstream(out)


def test_ben3_forward_shapes_and_hypothesis_pick():
    torch.manual_seed(0)
    m = ben3_arch.BEN3().eval()
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        masks, scores = m(x)
        picked = m.predict_logits(x)
    assert masks.shape == (1, 3, 64, 96) and scores.shape == (1, 3) and picked.shape == (1, 1, 64, 96)
    assert torch.equal(picked[0, 0], masks[0, int(scores[0].argmax())])


# ------------------------------------------------------------------------------------------------ preprocessing
@pytest.mark.parametrize("src,dst", [((300, 200), (128, 96)), ((70, 50), (112, 160)), ((1024, 1024), (1024, 512))])
def test_lanczos4_matches_cv2(src, dst):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (src[1], src[0], 3), dtype=np.uint8)
    img[: src[1] // 2] = (img[: src[1] // 2] // 64) * 64  # flat areas + hard edges, where ringing shows
    ref = cv2.resize(img, dst, interpolation=cv2.INTER_LANCZOS4).astype(np.int16)
    got = lanczos4_resize(torch.from_numpy(img).permute(2, 0, 1).float(), dst[1], dst[0])
    got = got.permute(1, 2, 0).numpy().astype(np.int16)
    d = np.abs(got - ref)
    assert d.max() <= 2 and d.mean() < 0.3, (d.max(), d.mean())


# ------------------------------------------------------------------------------------------------ engine contract
def _cpu_engine():
    eng = BEN3Engine("cpu", log=lambda m: None)
    torch.manual_seed(0)
    eng.model = ben3_arch.BEN3().eval()
    eng.precision = "fp32"
    return eng


def test_engine_contract_cpu():
    eng = _cpu_engine()
    imgs = [np.full((50, 70, 3), 128, np.uint8), np.zeros((40, 40, 3), np.uint8)]
    seen = []
    out = eng.predict(imgs, BiRefNetOptions(size=(64, 64), batch_size=2), progress=lambda m, f: seen.append(f))
    assert [o.shape for o in out] == [(50, 70), (40, 40)]
    assert all(o.dtype == np.float32 and 0 <= o.min() and o.max() <= 1 for o in out)
    assert seen and seen[-1] == 1.0
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        eng.predict(imgs, BiRefNetOptions(size=(64, 64)), cancel=ev)


def test_working_size_and_precision_rules():
    eng = BEN3Engine("cpu", log=lambda m: None)
    assert eng.working_size(1920, 1080, BiRefNetOptions(size=(1024, 1024))) == (1024, 1024)
    assert eng.working_size(4000, 3000, BiRefNetOptions(size=None, max_side=1000)) == (992, 736)
    assert eng.resolve_precision("int8") == "fp32"  # CPU
    if HAS_CUDA:
        gpu = BEN3Engine("cuda", log=lambda m: None)
        assert gpu.resolve_precision("bf16") == "fp16"  # BEN3 runs fp16 (bf16 flips hypotheses)
        assert gpu.resolve_precision("fp32") == "fp32"


# ------------------------------------------------------------------------------------------------ GPU smoke
@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_gpu_smoke_real_weights():
    w = _weights()
    if w is None:
        pytest.skip("BEN3 weights not found")
    h, wd = 540, 720
    yy, xx = np.mgrid[0:h, 0:wd]
    img = np.stack([200 - yy * 60 // h, 205 - yy * 50 // h, 210 - xx * 40 // wd], -1).astype(np.uint8)
    disk = (yy - 280) ** 2 + (xx - 360) ** 2 < 150 ** 2
    img[disk] = (190, 30, 40)
    eng = BEN3Engine("cuda", log=lambda m: None)
    opts = BiRefNetOptions(size=(1024, 1024), batch_size=1, cuda_graphs=True)
    eng.load(w, "fp16")
    a = eng.predict([img], opts)[0]
    assert a.shape == (h, wd) and a.dtype == np.float32
    inner = (yy - 280) ** 2 + (xx - 360) ** 2 < 130 ** 2
    outer = (yy - 280) ** 2 + (xx - 360) ** 2 > 175 ** 2
    assert a[inner].mean() > 0.95 and a[outer].mean() < 0.05
    from rmbg_app.engines import int8_convrot as q8

    if q8.int8_supported(eng.device)[0]:
        eng.load(w, "int8")
        b = eng.predict([img], opts)[0]
        assert np.abs(a - b).mean() < 0.01
    eng.unload()
