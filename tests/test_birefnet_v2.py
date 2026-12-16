"""BiRefNet-V2: timm DINOv3 key conversion (q/v bias, SwiGLU, dropped heads), backbone detection, the overlapping
patch split, a tiny CPU forward, the engine precision rules (bf16 only for half) and one GPU smoke test with real
weights (skipped without CUDA or weights)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rmbg_app.engines import birefnet_v2_arch as v2
from rmbg_app.engines import dinov3_vit as vit
from rmbg_app.engines.dino_engine import BiRefNetOptions, BiRefNetV2Engine

HAS_CUDA = torch.cuda.is_available()
DEV = Path(__file__).resolve().parents[2] / "dev_work"


def _weights(name="birefnet_v2_dis5k"):
    cands = [os.environ.get("RMBG_BIREFNET_V2_WEIGHTS", "")]
    try:
        from rmbg_app.config import MODELS_DIR

        cands.append(os.path.join(MODELS_DIR, "birefnet_v2", f"{name}_bf16.safetensors"))
    except Exception:
        pass
    cands.append(str(DEV / f"hosted/RMBG_BiRefNet/birefnet_v2/{name}_bf16.safetensors"))
    return next((c for c in cands if c and os.path.isfile(c)), None)


def test_convert_timm_layout():
    d = 6
    sd = {
        "bb.model.patch_embed.proj.weight": torch.zeros(d, 3, 16, 16),
        "bb.model.blocks.0.attn.qkv.weight": torch.zeros(3 * d, d),
        "bb.model.blocks.0.attn.q_bias": torch.ones(d),
        "bb.model.blocks.0.attn.k_bias": torch.full((d,), 9.0),
        "bb.model.blocks.0.attn.v_bias": torch.full((d,), 2.0),
        "bb.model.blocks.0.gamma_1": torch.ones(d),
        "bb.model.blocks.0.mlp.fc1_g.weight": torch.zeros(4, d),
        "bb.model.blocks.0.mlp.fc1_x.weight": torch.ones(4, d),
        "bb.model.rope.periods": torch.ones(2),
        "bb.model.norm.weight": torch.ones(d),
        "decoder.conv_ms_spvns.0.weight": torch.ones(1),
        "decoder.gdt.gdt_convs_pred.0.weight": torch.ones(1),
        "decoder.conv_out1.0.weight": torch.ones(1),
    }
    out = v2.convert_upstream(sd)
    assert set(out) == {"bb.patch_embed.weight", "bb.blocks.0.attn.qkv.weight", "bb.blocks.0.attn.qkv.bias",
                        "bb.blocks.0.ls1", "bb.blocks.0.mlp.fc1.weight", "decoder.conv_out1.0.weight"}
    assert torch.equal(out["bb.blocks.0.attn.qkv.bias"], torch.cat([torch.ones(d), torch.zeros(d), torch.full((d,), 2.0)]))
    assert torch.equal(out["bb.blocks.0.mlp.fc1.weight"], torch.cat([torch.zeros(4, d), torch.ones(4, d)]))
    assert v2.is_upstream(sd) and not v2.is_upstream(out)


def test_detect_backbone():
    assert v2.detect_backbone({"bb.patch_embed.weight": torch.zeros(1024, 3, 16, 16)}) == "dino_v3_l"
    assert v2.detect_backbone({"bb.model.patch_embed.proj.weight": torch.zeros(768, 3, 16, 16)}) == "dino_v3_b"
    s = {"bb.patch_embed.weight": torch.zeros(384, 3, 16, 16), "bb.blocks.0.mlp.fc1.weight": torch.zeros(3072, 384)}
    assert v2.detect_backbone(s) == "dino_v3_s_plus"
    s["bb.blocks.0.mlp.fc1.weight"] = torch.zeros(1536, 384)
    assert v2.detect_backbone(s) == "dino_v3_s"
    with pytest.raises(ValueError):
        v2.detect_backbone({"x": torch.zeros(1)})


def test_image2patches_overlap_layout():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).view(2, 3, 8, 8)
    plain = v2.image2patches(x, 2, 2)
    assert plain.shape == (2, 12, 4, 4)
    assert torch.equal(plain[0, :4, 1, 2], x[0, 0, 2:4, 4:6].reshape(-1))
    ov = v2.image2patches(x, 4, 4, overlap=0.25)  # 1 px of context around every 4x4 cell
    assert ov.shape == (2, 3 * 6 * 6, 2, 2) == (2, v2.get_patch_channels(3, 4, 4, 0.25), 2, 2)
    cell = ov[1, :36, 1, 1].view(6, 6)  # cell (1, 1) of channel 0: rows / cols 3..8 of the reflect-padded image
    padded = torch.nn.functional.pad(x[1:2, :1], (1, 1, 1, 1), mode="reflect")[0, 0]
    assert torch.equal(cell, padded[4:10, 4:10])


def test_tiny_forward_cpu():
    torch.manual_seed(0)
    m = v2.BiRefNetV2(v2.V2Config(bb="dino_v3_s")).eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, 256, 320))
    assert y.shape == (1, 1, 256, 320) and torch.isfinite(y).all()
    names = {n for n, _ in m.named_parameters()}
    assert not any(t in n for n in names for t in v2.TRAINING_ONLY)
    sel = vit.int8_select("bb.")
    lin = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and sel(n, mod)]
    assert lin and all(n.startswith("bb.blocks.") for n in lin)


def test_precision_rules():
    eng = BiRefNetV2Engine("cpu", log=lambda m: None)
    assert eng.resolve_precision("bf16") == "fp32"  # CPU
    assert eng.working_size(1000, 700, BiRefNetOptions(size=(1024, 1024))) == (1024, 1024)
    assert eng.working_size(1000, 700, BiRefNetOptions(size=None, max_side=2048)) == (992, 672)
    if HAS_CUDA and torch.cuda.is_bf16_supported():
        gpu = BiRefNetV2Engine("cuda", log=lambda m: None)
        assert gpu.resolve_precision("fp16") == "bf16"  # fp16 overflows in the DINOv3-L residual stream


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_gpu_smoke_real_weights():
    w = _weights()
    if w is None:
        pytest.skip("BiRefNet-V2 weights not found")
    h, wd = 540, 720
    yy, xx = np.mgrid[0:h, 0:wd]
    img = np.stack([200 - yy * 60 // h, 205 - yy * 50 // h, 210 - xx * 40 // wd], -1).astype(np.uint8)
    img[(yy - 280) ** 2 + (xx - 360) ** 2 < 150 ** 2] = (190, 30, 40)
    eng = BiRefNetV2Engine("cuda", log=lambda m: None)
    eng.load(w, "bf16")
    a = eng.predict([img], BiRefNetOptions(size=(1024, 1024), batch_size=1, cuda_graphs=True))[0]
    assert a.shape == (h, wd) and a.dtype == np.float32
    inner = (yy - 280) ** 2 + (xx - 360) ** 2 < 130 ** 2
    outer = (yy - 280) ** 2 + (xx - 360) ** 2 > 175 ** 2
    assert a[inner].mean() > 0.95 and a[outer].mean() < 0.05
    eng.unload()
