"""Picture jobs after video work: the runner frees VRAM held by the video engines (SAM 3.1, GEM-X, VRMBG-3.0, ...)
before RMBG-3.0 or BiRefNet loads, when the headroom is short, and keeps them when it is ample. A queued RMBG-3.0
Pictures job after the Video, Keyer, Object Studio and Motion Capture tabs ran out of memory on a 32 GB RTX 5090
(28.8 GB held). Fake engines and a fake VRAM meter: no GPU."""
import pytest
import torch

from rmbg_app import catalog, vram
from rmbg_app.settings import AppSettings
from rmbg_app.worker.runner import Runner

RMBG3 = catalog.resolve("rmbg_3_0")
BIREFNET_HR = catalog.resolve("birefnet_hr")


class Card:
    """A GPU of ``total`` GB; each fake engine adds its size while loaded."""

    def __init__(self, total, base=0.0):
        self.total, self.used = total, base


class Eng:
    def __init__(self, card, gb, key="k"):
        self.card, self.gb, self.key, self.unloaded = card, gb, key, False
        card.used += gb

    def unload(self):
        if not self.unloaded:
            self.card.used -= self.gb
        self.unloaded, self.key = True, None

    def _held_on_gpu(self):  # RMBG3Engine's own measure
        return 0 if self.unloaded else int(self.gb * 2**30)


@pytest.fixture
def make(monkeypatch):
    def build(total, tier):
        card = Card(total)
        monkeypatch.setattr(vram, "effective_tier", lambda preset: tier)
        monkeypatch.setattr(Runner, "_free_vram_gb", lambda self: card.total - card.used)
        r = Runner(lambda e: None, None)
        r._device = "cuda"
        return r, card
    return build


def test_rmbg3_after_video_unloads_video_engines_when_headroom_is_short(make):
    r, card = make(32.0, 32)
    sam, gemx, v3 = Eng(card, 6.0), Eng(card, 8.0), Eng(card, 4.0)
    bir = Eng(card, 0.5)
    r.video = {"sam3": sam, "gemx": gemx, "vrmbg3": v3}
    r.video_keys = {k: ("x",) for k in r.video}
    r.birefnet = bir
    card.used += 10.3  # the rest of the 28.8 GB the app held
    s = AppSettings()
    need = r.image_headroom_gb(s, RMBG3, "int8")
    assert 19.0 < need < 22.0  # INT8 DiT + BF16 text encoder + VAE (16.4 GB) + activations
    r._free_other(s, RMBG3, "int8", picture=True)
    assert sam.unloaded and gemx.unloaded and v3.unloaded and r.video == {} and r.video_keys == {}
    assert card.total - card.used >= need
    assert not bir.unloaded  # the headroom was reached before the tiny BiRefNet mattered


def test_rmbg3_after_video_keeps_video_engines_when_headroom_is_ample(make):
    r, card = make(32.0, 32)
    sam = Eng(card, 6.0)
    sam._graphs = {(1,): object()}
    r.video, r.video_keys = {"sam3": sam}, {"sam3": ("x",)}
    r._free_other(AppSettings(), RMBG3, "int8", picture=True)  # 26 GB free
    assert not sam.unloaded and "sam3" in r.video and sam._graphs  # nothing unloaded: graphs kept too


def test_rmbg3_bf16_needs_more_headroom_than_int8(make):
    r, _card = make(32.0, 32)
    s = AppSettings()
    assert r.image_headroom_gb(s, RMBG3, "bf16") > r.image_headroom_gb(s, RMBG3, "int8") + 6.0


def test_loaded_rmbg3_needs_only_what_it_does_not_hold(make):
    """The same RMBG-3.0 stays loaded for the next job: SAM 3.1 next to it is not unloaded for its own weights."""
    r, card = make(32.0, 32)
    s = AppSettings(image_subject_text="person")
    rm3 = Eng(card, 17.0)
    r.rmbg3, r.rmbg3_key = rm3, ("int8", r.te_precision(s))
    sam = Eng(card, 6.0)
    r.video, r.video_keys = {"sam3": sam}, {"sam3": ("x",)}
    r._free_other(s, RMBG3, "int8", picture=True)  # 9 GB free: activations fit
    assert not sam.unloaded and not rm3.unloaded


def test_birefnet_after_video_unloads_video_engines_before_rmbg3(make):
    r, card = make(32.0, 32)
    rm3 = Eng(card, 17.0)
    r.rmbg3, r.rmbg3_key = rm3, ("int8", "bf16")
    sam, gemx = Eng(card, 6.0), Eng(card, 8.0)
    r.video, r.video_keys = {"sam3": sam, "gemx": gemx}, {"sam3": ("x",), "gemx": ("x",)}
    r._free_other(AppSettings(), BIREFNET_HR, "int8", picture=True)  # 1 GB free, needs 8
    assert sam.unloaded and gemx.unloaded and r.video == {}
    assert not rm3.unloaded and r.rmbg3 is rm3  # the next RMBG-3.0 job still finds it loaded


def test_birefnet_after_video_keeps_everything_when_headroom_is_ample(make):
    r, card = make(32.0, 32)
    rm3 = Eng(card, 17.0)
    r.rmbg3, r.rmbg3_key = rm3, ("int8", "bf16")
    gemx = Eng(card, 4.0)
    r.video, r.video_keys = {"gemx": gemx}, {"gemx": ("x",)}
    r._free_other(AppSettings(), BIREFNET_HR, "int8", picture=True)  # 11 GB free
    assert not gemx.unloaded and not rm3.unloaded


def test_keep_only_sam3_goes_last(make):
    r, card = make(32.0, 32)
    sam, gemx = Eng(card, 6.0), Eng(card, 8.0)
    r.video, r.video_keys = {"sam3": sam, "gemx": gemx}, {"sam3": ("x",), "gemx": ("x",)}
    card.used += 5.0  # 13 GB free: GEM-X alone gives the 20+ GB
    r._free_other(AppSettings(image_subject_text="person"), RMBG3, "int8", picture=True)
    assert gemx.unloaded and not sam.unloaded


def test_small_cards_always_unload_video_engines(make):
    r, card = make(16.0, 16)
    sam, flow = Eng(card, 3.0), Eng(card, 2.0)
    r.video, r.video_keys = {"sam3": sam, "flowhmr": flow}, {"sam3": ("x",), "flowhmr": ("x",)}
    r._free_other(AppSettings(), BIREFNET_HR, "int8", picture=True)  # 11 GB free, still unloaded below 24 GB
    assert sam.unloaded and flow.unloaded and r.video == {}
    sam2 = Eng(card, 3.0)
    r.video, r.video_keys = {"sam3": sam2}, {"sam3": ("x",)}
    bir = Eng(card, 0.5)
    r.birefnet = bir
    r._free_other(AppSettings(image_subject_text="cat"), RMBG3, "int8", picture=True)
    assert not sam2.unloaded and bir.unloaded  # "Keep only" uses SAM 3.1 next; BiRefNet goes as before


def test_video_jobs_keep_their_engines(make):
    """Video and Keyer jobs size the card with free_for_video first: their image model load leaves SAM 3.1 alone."""
    r, card = make(16.0, 16)
    sam = Eng(card, 3.0)
    r.video, r.video_keys = {"sam3": sam}, {"sam3": ("x",)}
    r._free_other(AppSettings(), BIREFNET_HR, "int8")
    assert not sam.unloaded


def test_get_engine_frees_for_pictures_only(make, monkeypatch):
    r, _card = make(32.0, 32)
    seen = []

    class Stop(Exception):
        pass

    def free(self, s, model, precision, picture=False):
        seen.append(picture)
        raise Stop()
    monkeypatch.setattr(Runner, "_free_other", free)
    for call in (r.load_image_engine, r.get_engine):
        with pytest.raises(Stop):
            call("j", AppSettings(), BIREFNET_HR, "int8")
    assert seen == [True, False]


def test_picture_predict_retries_once_after_unloading_the_others(make):
    r, card = make(32.0, 32)
    sam, gemx = Eng(card, 6.0), Eng(card, 8.0)
    r.video, r.video_keys = {"sam3": sam, "gemx": gemx}, {"sam3": ("x",), "gemx": ("x",)}

    class Img:
        calls = 0

        def predict(self, pil, opts, progress=None, cancel=None):
            Img.calls += 1
            if not sam.unloaded:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return ["matte"]

    class Opts:
        pass

    eng = Img()
    r.rmbg3 = eng
    assert r.predict(eng, Opts(), [None], release_others=True) == ["matte"]
    assert Img.calls == 2 and sam.unloaded and gemx.unloaded and r.video == {} and r.rmbg3 is eng


def test_video_predict_does_not_unload_the_others(make):
    r, card = make(32.0, 32)
    sam = Eng(card, 6.0)
    r.video, r.video_keys = {"sam3": sam}, {"sam3": ("x",)}

    class Img:
        def predict(self, pil, opts, progress=None, cancel=None):
            raise torch.OutOfMemoryError("CUDA out of memory")

    class Opts:
        pass

    with pytest.raises(torch.OutOfMemoryError):
        r.predict(Img(), Opts(), [None])
    assert not sam.unloaded and "sam3" in r.video


def test_load_retries_once_after_unloading_everything(make, monkeypatch):
    r, card = make(32.0, 32)
    sam = Eng(card, 6.0)
    r.video, r.video_keys = {"sam3": sam}, {"sam3": ("x",)}
    calls = []

    def get_engine(self, job, s, model, precision, picture=False):
        calls.append(picture)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "engine", "opts"
    monkeypatch.setattr(Runner, "get_engine", get_engine)
    assert r.load_image_engine("j", AppSettings(), RMBG3, "int8") == ("engine", "opts")
    assert calls == [True, True] and sam.unloaded and r.video == {}
