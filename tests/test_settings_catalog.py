"""Settings migration (V10 presets), catalog/manifest consistency and preset round trips."""
import json

import pytest

from rmbg_app import catalog, presets
from rmbg_app.settings import AppSettings


def test_v10_preset_migrates():
    old = {"resolution_preset": "Custom", "resolution_custom": "3072x2048",
           "weights_file": "BiRefNet_HR (High Resolution 2048x2048)", "precision_mode": "BFloat16 (BF16 - Recommended)",
           "background_color": "White Background", "add_metadata": False, "batch_folder": "D:/in",
           "output_folder": "D:/out", "display_images": True}
    s = AppSettings.from_dict(old)
    assert s.model == "birefnet_hr" and s.precision == "bf16"
    assert (s.resolution_mode, s.custom_width, s.custom_height) == ("Custom", 3072, 2048)
    assert s.background == "color" and s.bg_color == "#FFFFFF"
    assert s.organize_by_model is False and s.batch_input == "D:/in" and s.batch_output == "D:/out"


def test_v10_original_and_lite_label():
    s = AppSettings.from_dict({"resolution_preset": "Original (No Resize)", "weights_file": "General-Lite (BiRefNet_T)"})
    assert s.resolution_mode == "Original size" and s.model == "birefnet_lite"


def test_every_model_has_hashed_files():
    for m in catalog.ALL_MODELS:
        precs = ["int8"] + (["bf16"] if m.family == "rmbg3" else ["fp16"])
        for p in precs:
            for spec in catalog.files_for(m.id, p, "bf16" if p == "bf16" else "int8"):
                assert spec.size > 0 and len(spec.sha256) == 64, (m.id, p, spec.path)
                assert spec.path.startswith("RMBG_BiRefNet/")


def test_resolve_aliases():
    assert catalog.resolve("RMBG-3.0 (Bria, 8B)").id == "rmbg_3_0"
    assert catalog.resolve("COD (BiRefNet-COD)").id == "birefnet_cod"
    with pytest.raises(KeyError):
        catalog.resolve("nope")


def test_preset_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "USER_DIR", tmp_path)
    monkeypatch.setattr(presets, "BUILTIN_DIR", tmp_path / "builtin")
    monkeypatch.setattr(presets, "LAST_USED", tmp_path / "last_used.json")
    monkeypatch.setattr(presets, "LAST_SELECTED", tmp_path / "last_selected_preset.txt")
    s = AppSettings(model="toonout", bg_color="#123456", offset_px=-3, video_outputs=["mask_mp4"])
    name = presets.save_preset("My Anime/Set!", s)
    assert name == "My AnimeSet"
    back = presets.load_preset(name)
    assert back.model == "toonout" and back.bg_color == "#123456" and back.offset_px == -3
    assert back.video_outputs == ["mask_mp4"]
    presets.save_last_selected(name)
    assert presets.initial_settings().model == "toonout"
    assert presets.delete_preset(name) and name not in presets.list_presets()
    assert (tmp_path / "deleted" / f"{name}.json").exists()


def test_builtin_presets_load():
    names = [n for n in presets.list_presets() if n.startswith(presets.BUILTIN_PREFIX)]
    assert len(names) >= 8
    for n in names:
        s = presets.load_preset(n)
        assert s is not None and catalog.resolve(s.model)
    by = {n[len(presets.BUILTIN_PREFIX):].split(" ", 1)[0]: presets.load_preset(n) for n in names}
    assert by["07"].video_engine == "frame"  # the V11 BiRefNet Lite 2K video preset keeps its image model
    assert (by["10"].video_engine, by["11"].video_subject, by["12"].video_engine) == ("vrmbg3", "text", "mam2")
    assert by["13"].video_engine == "corridorkey" and by["13"].corridorkey_hint == "subject"
    assert (by["14"].sam_effect, by["15"].sam_effect, by["16"].sam_effect) == ("pixelate", "highlight", "cutout")


def test_video_outputs_problem(tmp_path):
    from rmbg_app.settings import BG_PICTURE_NEEDED, CK_BG_PICTURE_NEEDED, picture_missing, video_outputs_problem

    pic = tmp_path / "bg.png"
    pic.write_bytes(b"x")
    on_bg = ["webm_alpha", "cutout_mp4_on_bg_image"]
    assert video_outputs_problem(on_bg, "") == BG_PICTURE_NEEDED
    assert video_outputs_problem(on_bg, None) == BG_PICTURE_NEEDED
    assert video_outputs_problem(on_bg, "  ") == BG_PICTURE_NEEDED
    assert video_outputs_problem(on_bg, str(tmp_path / "gone.png")) == BG_PICTURE_NEEDED  # stale temp path
    assert video_outputs_problem(on_bg, str(pic)) is None
    assert video_outputs_problem(on_bg, "https://example.com/bg.jpg") is None
    assert video_outputs_problem(["webm_alpha", "greenscreen_mp4"], "") is None  # no picture needed
    assert video_outputs_problem(None, "") is None
    assert video_outputs_problem(on_bg, "", CK_BG_PICTURE_NEEDED) == CK_BG_PICTURE_NEEDED
    assert "Pictures tab" in BG_PICTURE_NEEDED and "untick" in BG_PICTURE_NEEDED
    assert picture_missing(tmp_path) is True  # a folder is not a picture


def test_builtin_presets_never_tick_an_output_without_its_picture():
    """A preset leaves the background pictures empty (they are not saved in built-in presets), so it must not tick
    an output that needs one: 'Cutout on background image MP4' would then fail on the next video run."""
    from rmbg_app.settings import video_outputs_problem

    names = [n for n in presets.list_presets() if n.startswith(presets.BUILTIN_PREFIX)]
    for n in names:
        s = presets.load_preset(n)
        assert video_outputs_problem(s.video_outputs, s.bg_image) is None, n
        assert video_outputs_problem(s.ck_video_outputs, s.ck_bg_image) is None, n
    ecom = presets.load_preset(presets.BUILTIN_PREFIX + "02 E-commerce White Background")
    assert ecom.bg_image == "" and ecom.video_outputs == ["webm_alpha", "greenscreen_mp4"]


def test_custom_models_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "custom_dir", lambda: str(tmp_path))
    (tmp_path / "my_finetune.pth").write_bytes(b"x")
    (tmp_path / "other.safetensors").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignored")
    ids = [m.id for m in catalog.custom_models()]
    assert ids == ["custom:my_finetune.pth", "custom:other.safetensors"]
    m = catalog.resolve("custom:my_finetune.pth")
    assert m.family == "birefnet" and m.label == "Custom: my_finetune" and not m.backbone
    assert catalog.files_for(m.id, "int8") == []
    assert catalog.resolve("Custom: other").id == "custom:other.safetensors"
    assert catalog.custom_path(m.id) == str(tmp_path / "my_finetune.pth")


def test_file_tag_is_path_safe():
    assert catalog.file_tag("rmbg_3_0") == "rmbg_3_0"
    assert catalog.file_tag("custom:my net:v2.pth") == "custom_my_net_v2"


def test_dino_models_run_their_own_half_precision():
    """BEN3 and BiRefNet-V2 have one half-precision file and no INT8: an INT8 (or other unsupported) setting
    runs them in their own half precision, on the CPU in FP32."""
    from types import SimpleNamespace

    from rmbg_app.worker.runner import Runner

    cuda, cpu = SimpleNamespace(device="cuda"), SimpleNamespace(device="cpu")
    for mid, half in (("ben3", "fp16"), ("birefnet_v2_dis5k", "bf16"), ("birefnet_v2_lite_dis5k", "bf16")):
        m = catalog.resolve(mid)
        for p in ("auto", "int8", "fp16", "bf16"):
            assert Runner.resolve_precision(cuda, AppSettings(precision=p), m) == (p if p in m.precisions else half)
        assert Runner.resolve_precision(cuda, AppSettings(precision="fp32"), m) == "fp32"
        assert Runner.resolve_precision(cpu, AppSettings(precision="int8"), m) == "fp32"
        assert catalog.files_for(mid, "int8") == catalog.files_for(mid, half)  # one file for every mode
