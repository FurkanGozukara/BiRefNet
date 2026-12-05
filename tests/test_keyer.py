"""Green Screen Keyer (CorridorKey): hint sources, hint shaping, picture outputs, preview, and the same settings in
video jobs. Fake engines (no GPU or model files)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_video import H, W, write_source  # noqa: E402
from test_video_job import LEFT, TOP, FakeRunner, _mask_frames  # noqa: E402

from rmbg_app.engines.corridorkey import hints  # noqa: E402
from rmbg_app.processing import video as vid  # noqa: E402
from rmbg_app.settings import AppSettings  # noqa: E402
from rmbg_app.worker import keyer_job as kj  # noqa: E402
from rmbg_app.worker import video_job as vj  # noqa: E402

BOTTOM = 1.0 - TOP


class FakeImageModel:
    family = "birefnet"


class KeyRunner(FakeRunner):
    """FakeRunner plus the image-model calls (AI-matte hints) and a record of the load order."""

    def __init__(self):
        super().__init__()
        self.predicted = 0

    def resolve_precision(self, s, model):
        return "fp16"

    @staticmethod
    def te_precision(s):
        return "int8"

    def ensure_files(self, *a, **k):
        pass

    def get_engine(self, job, s, model, precision):
        self.loaded.append("image_model")
        return object(), type("O", (), {"batch_size": 2})()

    def predict(self, eng, opts, pil_images, progress=None):
        self.predicted += len(pil_images)
        return [np.asarray(LEFT if im.size == (W, H) else np.ones((im.size[1], im.size[0])), np.float32)
                for im in pil_images]


@pytest.fixture(autouse=True)
def flat_chroma(monkeypatch):
    """The colour key gives the bottom half (so tests can tell it from the other hints)."""
    monkeypatch.setattr(hints, "chroma_hint", lambda rgb, screen="green", **k: np.asarray(
        Image.fromarray((BOTTOM * 255).astype(np.uint8)).resize((rgb.shape[1], rgb.shape[0])), np.float32) / 255)


def _pic(path: Path, w=W, h=H) -> str:
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    return str(path)


def _job(out_dir, kind, inputs, extra=None, input_dir="", **settings):
    s = AppSettings(output_dir=str(out_dir), **settings)
    return {"id": "k1", "kind": kind, "settings": s.to_dict(), "inputs": inputs, "input_dir": input_dir,
            "extra": extra or {}, "output_dir": str(out_dir)}


# ------------------------------------------------------------------------------------------------ helpers
def test_hint_params_and_shape():
    s = AppSettings(ck_hint_preset="coarse", ck_erode_px=7)
    p = kj.hint_params(s, 1000, 2000)
    assert p["threshold"] == 0.5 and p["erode_px"] == 7 and p["blur_px"] == 4.0
    soft = AppSettings()
    m = np.random.default_rng(0).random((H, W)).astype(np.float32)
    assert np.array_equal(kj.shape(soft, m), m)  # soft = as it is
    assert kj.shape(soft, (m * 255).astype(np.uint8)).max() <= 1.0
    grown = kj.shape(AppSettings(ck_dilate_px=4), TOP)
    assert (grown > 0.5).sum() > (TOP > 0.5).sum()


def test_sam_hint_is_binarised_and_coarse_by_default():
    probs = np.full((200, 300), 0.3, np.float32)  # SAM probabilities: background noise 0.3, subject 0.7
    probs[50:150, 100:200] = 0.7
    h = kj.shape(AppSettings(), probs, source="subject")
    assert h[0, 0] == 0.0 and h[100, 150] > 0.99  # hard at SAM's 0.5, then eroded + blurred (coarse)
    assert 0.0 < h[50, 150] < 1.0
    soft = kj.shape(AppSettings(), probs, source="ai")
    assert np.allclose(soft, probs)  # an AI matte stays as it is
    hard = kj.shape(AppSettings(ck_hint_preset="soft"), probs, source="subject")
    assert set(np.unique(hard)) == {0.0, 1.0}


def test_read_matte_alpha_or_grey(tmp_path):
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 3] = (LEFT * 255).astype(np.uint8)
    Image.fromarray(rgba).save(tmp_path / "a.png")
    Image.fromarray((TOP * 255).astype(np.uint8)).save(tmp_path / "g.png")
    assert np.allclose(kj.read_matte(str(tmp_path / "a.png"), (H, W)), LEFT)
    assert np.allclose(kj.read_matte(str(tmp_path / "g.png"), (H // 2, W // 2))[0], 1.0)


# ------------------------------------------------------------------------------------------------ pictures
def test_picture_every_output(out_dir):
    r = KeyRunner()
    src = _pic(out_dir / "shot.png")
    res = kj.KeyerJob(r, _job(out_dir, "ck_run", [src], corridorkey_hint="chroma",
                              ck_outputs=["rgba", "premult", "alpha", "fg", "comp", "hint"])).run()
    assert res["pictures"] == 1 and r.loaded == ["corridorkey_green"]
    outs = [e[1]["outputs"] for e in r.events if e[0] == "emit" and e[1].get("t") == "item"][0]
    assert set(outs) == {"rgba", "premult", "alpha", "fg", "comp", "hint"}
    rgba = np.asarray(Image.open(outs["rgba"]))
    assert rgba.shape == (H, W, 4) and rgba[0, 0, 3] == 0 and rgba[-1, 0, 3] == 255  # alpha = the chroma hint
    a16 = np.asarray(Image.open(outs["alpha"]))
    assert a16.dtype in (np.uint16, np.int32) and a16.max() == 65535
    pm = np.asarray(Image.open(outs["premult"]))
    assert pm[0, 0, :3].max() == 0  # premultiplied: no colour where alpha is 0
    assert Image.open(outs["comp"]).format == "JPEG"


def test_folder_ai_hints_before_keyer(out_dir):
    r = KeyRunner()
    folder = out_dir / "in"
    folder.mkdir()
    for k in range(3):
        _pic(folder / f"p{k}.png")
    res = kj.KeyerJob(r, _job(out_dir, "ck_run", [], input_dir=str(folder), corridorkey_hint="ai",
                              ck_outputs=["rgba"])).run()
    assert res["pictures"] == 3 and r.predicted == 3
    assert r.loaded.index("image_model") < r.loaded.index("corridorkey_green")  # all hints first, then the keyer
    a = np.asarray(Image.open(Path(res["output_dir"]) / "p0_keyed.png"))[..., 3]
    assert a[:, : W // 2 - 2].min() > 200 and a[:, W // 2 + 2:].max() < 50  # the AI matte (left half)


def test_subject_hint_falls_back_to_colour_key(out_dir):
    r = KeyRunner()
    r.engines["sam3"].segment_image = lambda rgb, text=None, **k: []
    src = _pic(out_dir / "x.png")
    kj.KeyerJob(r, _job(out_dir, "ck_run", [src], corridorkey_hint="subject", ck_subject_text="cat",
                        ck_outputs=["rgba"])).run()
    assert any("found no" in e[1] for e in r.events if e[0] == "log")
    a = np.asarray(Image.open(out_dir / "keyer" / "x_keyed.png"))[..., 3]
    assert a[-1].min() == 255 and a[0].max() == 0


def test_file_hint_folder_by_name(out_dir):
    r = KeyRunner()
    folder, mattes = out_dir / "in", out_dir / "mattes"
    folder.mkdir()
    mattes.mkdir()
    _pic(folder / "a.png")
    _pic(folder / "b.png")
    Image.fromarray((TOP * 255).astype(np.uint8)).save(mattes / "a.jpg")
    res = kj.KeyerJob(r, _job(out_dir, "ck_run", [], input_dir=str(folder), corridorkey_hint="file",
                              ck_hint_file=str(mattes), ck_outputs=["rgba"])).run()
    assert res["pictures"] == 2
    a = np.asarray(Image.open(Path(res["output_dir"]) / "a_keyed.png"))[..., 3]
    b = np.asarray(Image.open(Path(res["output_dir"]) / "b_keyed.png"))[..., 3]
    assert a[0].min() > 200 and a[-1].max() < 50  # its own matte (top half)
    assert b[-1].min() == 255  # no matte for b: the colour key
    assert any("no hint picture for b.png" in e[1] for e in r.events if e[0] == "log")


def test_preview_sheet_from_video_frame(out_dir):
    r = KeyRunner()
    src = write_source(out_dir / "clip.mp4")
    res = kj.KeyerJob(r, _job(out_dir, "ck_preview", [str(src)], {"time_s": 0.5}, corridorkey_hint="chroma")).run()
    sheet = Image.open(res["preview"])
    assert sheet.size[0] >= 2 * W and sheet.size[1] >= 2 * H
    assert res["screen"] == "green" and abs(res["coverage"] - 0.5) < 0.05


# ------------------------------------------------------------------------------------------------ videos
def _vjob(out_dir, src, **settings):
    s = AppSettings(video_outputs=["mask_mp4"], output_dir=str(out_dir), video_engine="corridorkey",
                    corridorkey_screen="green", **settings)
    return {"id": "v1", "kind": "video", "settings": s.to_dict(), "inputs": [str(src)], "extra": {"end_s": 0.5},
            "output_dir": str(out_dir)}


def test_video_hint_from_matte_video(out_dir):
    r = KeyRunner()
    src = write_source(out_dir / "clip.mp4")
    matte = out_dir / "matte.mp4"
    with vid.VideoOutputs(str(out_dir), "matte", 12, (W, H), ["mask_mp4"]) as wr:
        for _ in range(24):
            wr.write(np.zeros((H, W, 3), np.uint8), LEFT)
    matte = next(out_dir.glob("matte*.mp4"))
    res = vj.VideoJob(r, _vjob(out_dir, src, corridorkey_hint="file", ck_hint_file=str(matte))).run()
    fr = _mask_frames(res["outputs"]["mask_mp4"])
    assert len(fr) == 6 and fr[0][:, : W // 2 - 4].min() > 0.8 and fr[0][:, W // 2 + 4:].max() < 0.2


def test_video_ai_hint_pass_then_keyer(out_dir):
    r = KeyRunner()
    src = write_source(out_dir / "clip.mp4")
    res = vj.VideoJob(r, _vjob(out_dir, src, corridorkey_hint="ai")).run()
    assert r.predicted == 6 and r.loaded.index("image_model") < r.loaded.index("corridorkey_green")
    fr = _mask_frames(res["outputs"]["mask_mp4"])
    assert fr[0][:, : W // 2 - 4].min() > 0.8


def test_video_colour_key_limited_to_subject(out_dir):
    r = KeyRunner()
    src = write_source(out_dir / "clip.mp4")
    job = _vjob(out_dir, src, corridorkey_hint="chroma", video_subject="text", video_subject_text="person",
                subject_expand_px=0)
    res = vj.VideoJob(r, job).run()
    fr = _mask_frames(res["outputs"]["mask_mp4"])
    # colour key = bottom half, the SAM subject = top half: what is left is (almost) nothing
    assert fr[0].mean() < 0.1


def test_video_subject_hint_without_subject_uses_colour_key(out_dir):
    r = KeyRunner()
    src = write_source(out_dir / "clip.mp4")
    res = vj.VideoJob(r, _vjob(out_dir, src, corridorkey_hint="subject")).run()
    assert any("no subject is set" in e[1] for e in r.events if e[0] == "log")
    fr = _mask_frames(res["outputs"]["mask_mp4"])
    assert fr[0][-4:].min() > 0.8 and fr[0][:4].max() < 0.2
