"""SAM 3.1 Studio: effects, exports and the find / run jobs with a fake SAM engine (no GPU or model files)."""
import json
import sys
import threading
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_video import H, N, W, write_source  # noqa: E402

from rmbg_app.processing import sam_fx as fx  # noqa: E402
from rmbg_app.processing import video as vid  # noqa: E402
from rmbg_app.settings import AppSettings  # noqa: E402
from rmbg_app.worker import studio_job as sj  # noqa: E402
from rmbg_app.worker.runner import JobCancelled  # noqa: E402

LEFT = np.zeros((H, W), np.float32)
LEFT[:, : W // 2] = 1.0
TOP = np.zeros((H, W), np.float32)
TOP[: H // 2] = 1.0
BOX = np.zeros((H, W), np.float32)
BOX[H // 4: H // 2, W // 4: W // 2] = 1.0


def _rgb(h=H, w=W):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


# ------------------------------------------------------------------------------------------------ effects
def test_parse_concepts():
    assert fx.parse_concepts(" person, Dog ;red   car\nperson,, ") == ["person", "Dog", "red car"]


@pytest.mark.parametrize("effect", list(fx.EFFECTS))
def test_every_effect_renders(effect):
    rgb = _rgb()
    opts = fx.FxOptions(effect=effect, strength=12, color=(255, 0, 0), hl_items=list(fx.HL_ITEMS))
    frame, alpha = fx.render(rgb, [LEFT, BOX], [1, 2], {1: "person", 2: "dog"}, opts, {1: 0.9, 2: 0.7}, device="cpu")
    if effect == "mask":
        assert frame.shape == (H, W) and frame[:, : W // 2].min() == 255 and frame[:, W // 2:].max() == 0
    else:
        assert frame.shape == (H, W, 3) and frame.dtype == np.uint8
    if effect in fx.ALPHA_EFFECTS:
        exp = 1.0 if effect == "cutout" else 0.0
        assert alpha is not None and abs(float(alpha[H // 2, 2]) - exp) < 1e-6
    else:
        assert alpha is None


def test_effects_change_only_the_right_side():
    rgb = _rgb()
    for eff, inside_same in (("blur", False), ("blur_bg", True), ("splash", True), ("spotlight", True),
                             ("pixelate", False), ("fill", False)):
        opts = fx.FxOptions(effect=eff, strength=40, color=(255, 0, 0))
        frame, _ = fx.render(rgb, [LEFT], [1], {}, opts, device="cpu")
        left_same = np.abs(frame[:, : W // 2 - 8].astype(int) - rgb[:, : W // 2 - 8]).max() <= 1
        right_same = np.abs(frame[:, W // 2 + 8:].astype(int) - rgb[:, W // 2 + 8:]).max() <= 1
        assert left_same == inside_same, eff
        assert right_same == (not inside_same), eff


def test_replace_bg_with_picture_and_grow():
    rgb = _rgb()
    bg = np.zeros((H, W, 3), np.uint8)
    bg[...] = (0, 0, 255)
    frame, _ = fx.render(rgb, [BOX], [1], {}, fx.FxOptions(effect="replace_bg", bg_image=bg), device="cpu")
    assert tuple(frame[2, 2]) == (0, 0, 255)
    assert (frame[H // 4 + 2, W // 4 + 2] == rgb[H // 4 + 2, W // 4 + 2]).all()
    grown, _ = fx.render(rgb, [BOX], [1], {}, fx.FxOptions(effect="mask", grow_px=4), device="cpu")
    shrunk, _ = fx.render(rgb, [BOX], [1], {}, fx.FxOptions(effect="mask", grow_px=-4), device="cpu")
    assert (grown > 127).sum() > (BOX > 0.5).sum() > (shrunk > 127).sum()


def test_id_map_and_polygons():
    mp = fx.id_map([LEFT, BOX], [3, 7], (H, W))
    assert mp.dtype == np.uint16 and mp[0, 0] == 3 and mp[0, W - 1] == 0
    polys = fx.polygons(BOX)
    assert len(polys) == 1 and len(polys[0]) >= 8


def test_exporter_pictures(tmp_path):
    ex = fx.Exporter(tmp_path, "set", ["json", "coco", "yolo", "csv", "id_map"])
    ex.add(0, {1: LEFT, 2: BOX}, {1: "person", 2: "dog"}, {1: 0.9, 2: 0.6}, file_name="a.png", size=(H, W))
    ex.add(1, {1: TOP}, {1: "dog"}, file_name="b.png", size=(H, W))
    paths = ex.close()
    coco = json.loads(Path(paths["coco"]).read_text())
    assert [c["name"] for c in coco["categories"]] == ["person", "dog"]
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 3
    assert coco["annotations"][0]["bbox"] == [0, 0, W // 2, H]
    yolo = Path(paths["yolo"])
    assert (yolo / "classes.txt").read_text().split() == ["person", "dog"]
    lines = (yolo / "a.txt").read_text().strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("0 ") and lines[1].startswith("1 ")
    rows = Path(paths["csv"]).read_text().strip().splitlines()
    assert rows[0] == "image,total,person,dog" and rows[1] == "a.png,2,1,1" and rows[2] == "b.png,1,0,1"
    js = json.loads(Path(paths["json"]).read_text())
    assert js["images"][0]["objects"][0]["box"] == [0, 0, W // 2, H]
    idm = np.asarray(Image.open(Path(paths["id_map"]) / "a.png"))
    assert idm.max() == 2


def _export_all(out, masks_a, masks_b, video):
    ex = fx.Exporter(out, "clip", ["json", "coco", "yolo", "csv", "id_map"], is_video=video, fps=25.0,
                     size=(W, H))
    ex.add(0, masks_a, {1: "person", 2: "dog"}, {1: 0.9}, size=(H, W))
    ex.add(1, masks_b, {1: "person", 2: "dog"}, size=(H, W))
    paths = ex.close()
    js = json.loads(Path(paths["json"]).read_text())
    coco = json.loads(Path(paths["coco"]).read_text())
    yolo = sorted((p.name, p.read_text()) for p in Path(paths["yolo"]).glob("*.txt"))
    maps = [np.asarray(Image.open(p)) for p in sorted(Path(paths["id_map"]).glob("*.png"))]
    return js, coco, yolo, maps


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_exporter_torch_masks_match_numpy(tmp_path, dev):
    """Video runs pass the tracker's torch masks (GPU statistics, threaded writes): the files must be the same
    as from numpy masks, the COCO annotation ids in frame order."""
    torch = pytest.importorskip("torch")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    a = {1: LEFT, 2: BOX}
    b = {1: TOP, 2: np.zeros_like(BOX)}
    ref = _export_all(tmp_path / "np", a, b, True)
    tt = lambda d: {k: torch.from_numpy(v).to(dev) for k, v in d.items()}  # noqa: E731
    got = _export_all(tmp_path / "t", tt(a), tt(b), True)
    assert got[0]["frames"] == ref[0]["frames"] and got[0]["objects"] == ref[0]["objects"]
    assert got[1]["annotations"] == ref[1]["annotations"]
    assert [x["id"] for x in got[1]["annotations"]] == [1, 2, 3]
    assert got[2] == ref[2]
    assert len(got[3]) == 2 and all((x == y).all() for x, y in zip(got[3], ref[3]))
    assert got[3][0][H // 4 + 1, W // 4 + 1] == 2 and got[3][0][0, 0] == 1  # the smaller object on top


def test_plain_writer_paths(tmp_path):
    """Mask-only and RGB-only writers skip the colour pipeline and take torch or numpy masks of any dtype."""
    torch = pytest.importorskip("torch")
    rgb = _rgb()
    w = vid.VideoOutputs(tmp_path, "m", 25.0, (W, H), ["mask_mp4"])
    w.abort()
    seen = []
    w.sinks = {"mask_mp4": type("S", (), {"put": lambda self, f: seen.append(f)})()}
    w.write(rgb, torch.from_numpy(LEFT))
    w.write(rgb, (LEFT * 255).astype(np.uint8))
    w.write(rgb, torch.from_numpy((LEFT * 255).astype(np.uint8)))
    w.write(rgb, LEFT)
    for f in seen:
        assert f.dtype == np.uint8 and f[0, 0] == 255 and f[0, -1] == 0
    w2 = vid.VideoOutputs(tmp_path, "r", 25.0, (W, H), ["rgb_mp4"])
    w2.abort()
    got = []
    w2.sinks = {"rgb_mp4": type("S", (), {"put": lambda self, f: got.append(f)})()}
    w2.write(rgb, rgb[..., 0])
    assert (got[0][:H, :W] == rgb).all()


# ------------------------------------------------------------------------------------------------ jobs
class FakeSAM:
    def __init__(self):
        self.calls, self.prompts, self.mode, self.kw = [], None, None, {}

    def segment_image(self, rgb, text=None, points=None, point_labels=None, box=None, **kw):
        self.calls.append({"text": text, "points": points, "box": box})
        if text == "person":
            return [{"mask": LEFT.copy(), "score": 0.9, "box": [0, 0, W // 2, H], "obj_id": 0},
                    {"mask": BOX.copy(), "score": 0.6, "box": [W // 4, H // 4, W // 2, H // 2], "obj_id": 1}]
        if text == "dog":
            return [{"mask": TOP.copy(), "score": 0.8, "box": [0, 0, W, H // 2], "obj_id": 0}]
        if text == "visual":
            return [{"mask": BOX.copy(), "score": 0.7, "box": [W // 4, H // 4, W // 2, H // 2], "obj_id": 0}]
        if points is not None or box is not None:
            return [{"mask": BOX.copy(), "score": 0.95, "box": [W // 4, H // 4, W // 2, H // 2], "obj_id": 0}] * 3
        return []

    def track_video(self, frames, prompts, mode="selected", cancel=None, num_frames=None, **kw):
        self.prompts, self.mode, self.kw = prompts, mode, kw
        return self._run(frames, prompts)

    def _run(self, frames, prompts):
        self.obj_info = {}
        got = list(frames)
        for i, _rgb in got:
            if any(p.get("text") for p in prompts):
                self.obj_info = {5: {"text": "dog"}}
                yield i, {5: TOP.copy()}
            else:
                yield i, {int(p["obj_id"]): (LEFT if int(p["obj_id"]) == 1 else BOX).copy() for p in prompts}


class FakeMAM2:
    """Soft mattes: 0.6 inside each prompt mask (so a test can tell them from SAM's hard 0 / 1 masks)."""

    def __init__(self):
        self.prompts = None

    def matte_image(self, rgb, prompts, matter_max_size=None):
        return {p["obj_id"]: np.asarray(p["mask"], np.float32) * 0.6 for p in prompts}

    def track_video(self, frames, prompts, matter_max_size=None, cancel=None, num_frames=None, output="numpy"):
        self.prompts, self.output = prompts, output
        assert callable(frames)
        for i, _rgb in frames(0, None):
            yield i, {p["obj_id"]: np.asarray(p["mask"], np.float32) * 0.6 for p in prompts}


class FakeRunner:
    device = "cpu"

    def __init__(self):
        self.cancel = threading.Event()
        self.events = []
        self.sam = FakeSAM()
        self.mam = FakeMAM2()

    def log(self, msg, job=None):
        self.events.append(("log", msg))

    def emit(self, evt):
        self.events.append(("emit", evt))

    def state(self, *a, **k):
        pass

    def check_cancel(self):
        if self.cancel.is_set():
            raise JobCancelled()

    def free_for_video(self, keep, s):
        pass

    def get_video_engine(self, job, key, s, precision=None):
        assert key in ("sam3", "mam2")
        return self.sam if key == "sam3" else self.mam

    def drop_video(self, key):
        self.dropped = getattr(self, "dropped", []) + [key]

    def items(self):
        return [e for t, e in self.events if t == "emit" and e.get("t") == "item"]


def _job(tmp_path, kind, inputs, extra, **settings):
    s = AppSettings(output_dir=str(tmp_path), **settings)
    return {"id": "s1", "kind": kind, "settings": s.to_dict(), "inputs": [str(p) for p in inputs], "extra": extra,
            "output_dir": str(tmp_path)}


@pytest.fixture
def picture(tmp_path):
    p = tmp_path / "pic.png"
    Image.fromarray(_rgb()).save(p)
    return p


def test_find_numbers_concepts_and_clicks(tmp_path, picture):
    r = FakeRunner()
    extra = {"media": "image", "concepts": ["person", "dog"], "objects": [{"points": [[5, 5]], "labels": [1]}]}
    out = sj.StudioJob(r, _job(tmp_path, "sam_find", [picture], extra)).run()
    assert out["found"] == 4
    it = r.items()[-1]
    assert [c["obj_id"] for c in it["candidates"]] == [1, 2, 3, 4]
    assert [c["label"] for c in it["candidates"]] == ["person", "person", "dog", "object 1"]
    assert Path(it["outputs"]["overlay"]).is_file()


def test_find_exemplar_without_concepts(tmp_path, picture):
    r = FakeRunner()
    extra = {"media": "image", "concepts": [], "objects": [], "exemplar": [10, 10, 20, 20]}
    sj.StudioJob(r, _job(tmp_path, "sam_find", [picture], extra)).run()
    assert r.sam.calls[0]["text"] == "visual" and r.sam.calls[0]["box"] == [10, 10, 20, 20]
    assert r.items()[-1]["candidates"][0]["label"] == "similar"


def test_find_needs_a_prompt(tmp_path, picture):
    with pytest.raises(RuntimeError, match="concepts"):
        sj.StudioJob(FakeRunner(), _job(tmp_path, "sam_find", [picture], {"media": "image"})).run()


def test_run_picture_keep_effect_and_exports(tmp_path, picture):
    r = FakeRunner()
    extra = {"media": "image", "concepts": ["person", "dog"], "keep": [1, 3]}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [picture], extra, sam_effect="blur",
                               sam_exports=["effect", "object_masks", "cutouts", "coco", "json"])).run()
    assert out["objects"] == 2
    files = {k: v for it in r.items() for k, v in it["outputs"].items()}
    assert Path(files["effect"]).name == "pic_blur.png"
    masks = sorted(Path(v).name for k, v in files.items() if k.startswith("object_masks"))
    assert masks == ["pic_obj01_person_mask.png", "pic_obj03_dog_mask.png"]
    cuts = [Path(v) for k, v in files.items() if k.startswith("cutouts")]
    assert len(cuts) == 2 and Image.open(cuts[0]).mode == "RGBA"
    coco = json.loads(Path(files["coco"]).read_text())
    assert len(coco["annotations"]) == 2


def test_run_picture_min_area_drops_small(tmp_path, picture):
    r = FakeRunner()
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [picture], {"media": "image", "concepts": ["person"]},
                               sam_min_area=10.0, sam_exports=["json"])).run()
    assert out["objects"] == 1  # BOX is 6.25 % of the frame


def test_run_folder_makes_one_dataset(tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    for n in ("a", "b", "c"):
        Image.fromarray(_rgb()).save(folder / f"{n}.jpg")
    r = FakeRunner()
    out = sj.StudioJob(r, {**_job(tmp_path, "sam_run", [], {"media": "folder", "concepts": ["dog"],
                                                             "objects": [{"points": [[1, 1]]}]},
                                  sam_effect="highlight", sam_exports=["effect", "yolo", "coco"]),
                           "input_dir": str(folder)}).run()
    assert out["pictures"] == 3 and out["objects"] == 3
    assert all(c["points"] is None for c in r.sam.calls)  # clicks are dropped for a folder
    coco = json.loads((tmp_path / "sam3" / "set" / "set_coco.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg", "b.jpg", "c.jpg"]
    assert (tmp_path / "sam3" / "set" / "set_yolo" / "b.txt").is_file()


@pytest.fixture
def clip(tmp_path):
    return write_source(tmp_path / "clip.mp4")


def test_run_video_selected_objects(tmp_path, clip):
    r = FakeRunner()
    extra = {"media": "video", "concepts": ["person"], "keep": [1, 2], "frame_index": 0}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], extra, sam_effect="pixelate",
                               sam_exports=["effect", "object_masks", "json", "csv", "id_map"],
                               audio_codec="none")).run()
    assert r.sam.mode == "selected" and [p["obj_id"] for p in r.sam.prompts] == [1, 2]
    assert out["frames"] == N and out["objects"] == 2
    files = r.items()[-1]["outputs"]
    eff = files["effect_rgb_mp4"]
    assert Path(eff).name == "clip_pixelate.mp4" and vid.probe(eff)["frames"] == N
    obj = sorted(Path(v).name for k, v in files.items() if k.startswith("object_masks"))
    assert obj == ["clip_obj01_person_mask.mp4", "clip_obj02_person_mask.mp4"]
    js = json.loads(Path(files["json"]).read_text())
    assert len(js["frames"]) == N and js["objects"]["1"]["label"] == "person"
    assert len(list(Path(files["id_map"]).glob("*.png"))) == N


def test_run_video_new_objects_get_concept_labels(tmp_path, clip):
    r = FakeRunner()
    extra = {"media": "video", "concepts": ["dog"], "keep": None, "frame_index": 2, "preview": True}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], extra, sam_effect="cutout", sam_detect_every=5,
                               sam_exports=["effect", "json"], audio_codec="none")).run()
    assert r.sam.mode == "all_instances" and r.sam.prompts[0]["text"] == "dog"
    assert r.sam.kw["detect_every"] == 5
    assert out["labels"] == ["dog"]
    files = r.items()[-1]["outputs"]
    assert files["effect_webm_alpha"].endswith("clip_try_0s_cutout_alpha.webm")


def test_run_video_mam2_soft_edges(tmp_path, clip):
    """Edges = Matting Anything 2: SAM 3.1 finds the objects on the picked frame, MAM2 follows and mattes them."""
    r = FakeRunner()
    extra = {"media": "video", "concepts": ["person"], "keep": [1], "frame_index": 0}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], extra, sam_effect="mask", sam_matte="mam2",
                               sam_detect_every=5, sam_exports=["effect", "object_masks"], audio_codec="none")).run()
    assert r.sam.prompts is None  # SAM 3.1 only detected; it did not track
    assert [p["obj_id"] for p in r.mam.prompts] == [1] and r.mam.output == "torch"
    assert any("objects that appear later are not added" in m for t, m in r.events if t == "log")
    assert out["frames"] == N
    files = r.items()[-1]["outputs"]
    m = [f[..., 0] for f in vid.iter_frames(files["effect_mask_mp4"])]
    assert len(m) == N and 140 < int(m[0][H // 2, 4]) < 170  # the soft 0.6 matte, not a hard 255


def test_run_video_cancel(tmp_path, clip):
    r = FakeRunner()
    r.cancel.set()
    with pytest.raises(JobCancelled):
        sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], {"media": "video", "concepts": ["person"]},
                             sam_exports=["effect"], audio_codec="none")).run()


def test_one_object_two_concepts_keeps_best_label():
    shield = np.zeros((H, W), np.float32)
    shield[10:50, 10:50] = 1
    chest = shield.copy()
    chest[10:14] = 0  # nearly the same region, found again as "treasure chest"
    person = LEFT.copy()
    hat = np.zeros((H, W), np.float32)
    hat[0:6, 0:8] = 1  # nested in the person: little overlap by IoU, both stay
    dets = [{"label": "shield", "score": 0.9, "mask": shield, "concept": True},
            {"label": "treasure chest", "score": 0.5, "mask": chest, "concept": True},
            {"label": "person", "score": 0.8, "mask": person, "concept": True},
            {"label": "hat", "score": 0.7, "mask": hat, "concept": True}]
    kept = sj._drop_cross_concept_duplicates(dets)
    assert [d["label"] for d in kept] == ["shield", "person", "hat"]


class ShotSAM(FakeSAM):
    """Records every tracking run; each run finds its own object 1 (a person) by text."""

    def track_video(self, frames, prompts, mode="selected", cancel=None, num_frames=None, **kw):
        self.runs = getattr(self, "runs", []) + [(mode, [dict(p) for p in prompts], num_frames)]
        return self._shot(frames, prompts)

    def _shot(self, frames, prompts):
        self.obj_info = {1: {"text": "person"}}
        for i, _rgb in list(frames):
            yield i, {1: LEFT.copy()}


def test_run_video_tracks_each_shot_on_its_own(tmp_path, clip, monkeypatch):
    """A hard cut starts a fresh tracker (concepts found again), numbers stay unique over the shots."""
    r = FakeRunner()
    r.sam = ShotSAM()
    cut = N // 2
    monkeypatch.setattr(sj.StudioJob, "scene_cuts", lambda self, src, a, b, min_gap=1: [cut])
    extra = {"media": "video", "concepts": ["person"], "keep": None, "frame_index": 0}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], extra, sam_effect="highlight", sam_detect_every=5,
                               sam_exports=["effect", "json"], audio_codec="none")).run()
    assert [(m, n) for m, _p, n in r.sam.runs] == [("all_instances", cut), ("all_instances", N - cut)]
    assert r.sam.runs[1][1] == [{"frame_index": 0, "obj_id": 1, "text": "person"}]
    assert out["frames"] == N and out["objects"] == 2 and out["labels"] == ["person"]
    js = json.loads(Path(r.items()[-1]["outputs"]["json"]).read_text())
    assert set(js["objects"]) == {"1", "2"}
    assert any("1 scene cut(s)" in m for t, m in r.events if t == "log")


def test_run_video_without_cuts_is_one_run(tmp_path, clip, monkeypatch):
    r = FakeRunner()
    r.sam = ShotSAM()
    monkeypatch.setattr(sj.StudioJob, "scene_cuts", lambda self, src, a, b, min_gap=1: [])
    extra = {"media": "video", "concepts": ["person"], "keep": [1], "frame_index": 3}
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [clip], extra, sam_effect="pixelate", sam_exports=["effect"],
                               audio_codec="none")).run()
    assert len(r.sam.runs) == 1 and r.sam.runs[0][0] == "selected" and r.sam.runs[0][1][0]["frame_index"] == 3
    assert out["frames"] == N and out["labels"] == ["person"]


def test_scene_cuts_finds_a_hard_cut(tmp_path):
    from rmbg_app.engines.vrmbg3_engine import SceneCutDetector  # noqa: F401  (the detector the Studio uses)

    p = tmp_path / "cut.mp4"
    with av.open(str(p), "w") as c:
        vs = c.add_stream("libx264", rate=25)
        vs.codec_context.width, vs.codec_context.height, vs.codec_context.pix_fmt = 64, 48, "yuv444p"
        vs.codec_context.options = {"qp": "0", "preset": "ultrafast"}
        for i in range(20):
            img = np.zeros((48, 64, 3), np.uint8)
            if i < 10:
                img[:, :32] = (200, 40, 40)
                img[:, 32:] = (20, 20, 20)
            else:
                img[:24] = (30, 160, 220)
                img[24:] = (240, 240, 240)
            for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in vs.encode(None):
            c.mux(pkt)
    job = sj.StudioJob(FakeRunner(), _job(tmp_path, "sam_run", [p], {"media": "video", "concepts": ["x"]}))
    assert job.scene_cuts(str(p), 0, 20) == [10]
    assert job.scene_cuts(str(p), 12, 20) == []


def test_cut_detector_dark_footage_and_bursts(tmp_path):
    """A night-scene cut (strong histogram change, small thumbnail change) counts; a burst of cuts keeps the first."""
    from rmbg_app.engines.vrmbg3_engine import SceneCutDetector

    d = SceneCutDetector()
    d.scores = lambda rgb: rgb  # feed (hist, diff) pairs directly
    assert d((0.231, 0.048)) and d((0.25, 0.045))          # dark cuts measured on a film clip
    assert not d((0.09, 0.046)) and not d((0.11, 0.033))   # fast motion measured on single-shot clips
    p = tmp_path / "burst.mp4"
    with av.open(str(p), "w") as c:
        vs = c.add_stream("libx264", rate=25)
        vs.codec_context.width, vs.codec_context.height, vs.codec_context.pix_fmt = 64, 48, "yuv444p"
        vs.codec_context.options = {"qp": "0", "preset": "ultrafast"}
        for i in range(30):
            img = np.zeros((48, 64, 3), np.uint8)
            img[:] = (240, 240, 240) if (10 <= i < 16 and i % 2 == 0) else (30, 60, 90) if i < 20 else (200, 120, 20)
            for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in vs.encode(None):
            c.mux(pkt)
    job = sj.StudioJob(FakeRunner(), _job(tmp_path, "sam_run", [p], {"media": "video", "concepts": ["x"]}))
    assert job.scene_cuts(str(p), 0, 30) == [10, 11, 12, 13, 14, 15, 20]
    assert job.scene_cuts(str(p), 0, 30, min_gap=6) == [20]  # flashes 10-15 and the cut at 20: one burst, its last cut
    assert job.scene_cuts(str(p), 0, 30, min_gap=5) == [15, 20]


def test_harden_makes_sam_probabilities_solid():
    # each value on its own (zeros between them): uncertain values joined to nothing keep the plain ramp around
    # 0.5, confident ones (p >= 0.5) are solid
    p = np.array([0.3, 0, 0.45, 0, 0.5, 0, 0.55, 0, 0.7, 0, 0.95], np.float32)
    h = fx.harden(p)[::2]
    assert h[0] == 0 and abs(h[1] - ((0.45 - 0.5) * fx.HARDEN + 0.5)) < 1e-6 and np.all(h[2:] == 1)
    import torch

    assert torch.allclose(fx.harden(torch.tensor(p))[::2], torch.tensor(h))


def _sheet():
    """A backpack (p 0.9) with a bedroll strapped on (p 0.45, joined to it), a gap between its strap and its body
    (p 0.1), a soft outer edge, and a separate uncertain blob (p 0.45) that touches nothing."""
    p = np.zeros((120, 160), np.float32)
    p[40:100, 30:90] = 0.9                       # body
    p[25:40, 30:90] = 0.45                       # bedroll on top, joined to the body
    p[60:80, 50:70] = 0.1                        # gap (background seen through a strap loop)
    for k, v in enumerate((0.42, 0.33, 0.24, 0.15, 0.06)):
        p[40:100, 90 + k] = v                    # soft right edge, 5 px
    p[40:60, 120:140] = 0.45                     # a separate uncertain blob
    return p


def test_harden_keeps_uncertain_parts_joined_to_an_object_solid():
    """V1.0 regression (card 17): the bedroll on the backpack and the coin pile in the chest have SAM 3.1 p of about
    0.4-0.5; the plain ramp made them see-through (mean alpha 0.38 / 0.41). Joined to the object they are solid,
    while holes, separate specks and the soft edge stay as they were."""
    p = _sheet()
    a = fx.harden(p)
    assert a[25:40, 30:90].min() == 1.0                      # the bedroll is solid
    assert a[40:100, 30:90][p[40:100, 30:90] > 0.5].min() == 1.0
    assert a[60:80, 50:70].max() == 0.0                      # the gap stays clear
    assert a[40:60, 120:140].max() < 0.25                    # the separate blob is not lifted
    edge = a[70, 89:96]
    assert edge[0] == 1.0 and edge[-1] == 0.0 and np.all(np.diff(edge) <= 0)
    assert ((edge > 0.05) & (edge < 0.95)).sum() >= 1        # the edge keeps a soft step
    assert abs(float(a[70, 91]) - min(1.0, (0.33 - fx.WEAK) * fx.HARDEN + 0.5)) < 1e-6
    import torch

    t = fx.harden(torch.tensor(p))
    assert torch.is_tensor(t) and t.shape == p.shape and torch.allclose(t, torch.tensor(a))
    assert torch.allclose(fx.harden(torch.tensor(p)[None]), torch.tensor(a)[None])  # other shapes go through numpy
    empty = np.full((8, 8), 0.45, np.float32)                # no confident part: nothing to join to
    assert np.allclose(fx.harden(empty), (0.45 - 0.5) * fx.HARDEN + 0.5)


class SoftSAM(FakeSAM):
    """A person found with low confidence inside (0.7): the cut-out must still be solid."""

    def segment_image(self, rgb, text=None, points=None, point_labels=None, **kw):
        m = LEFT * 0.7
        return [{"mask": m, "score": 0.9, "box": [0, 0, W // 2, H], "obj_id": 1}] if text == "person" else []


def test_cutout_from_low_confidence_mask_is_solid(tmp_path, picture):
    r = FakeRunner()
    r.sam = SoftSAM()
    out = sj.StudioJob(r, _job(tmp_path, "sam_run", [picture], {"media": "image", "concepts": ["person"]},
                               sam_effect="cutout", sam_exports=["effect", "cutouts"])).run()
    assert out["objects"] == 1
    files = {k: v for it in r.items() for k, v in it["outputs"].items()}
    cut = np.asarray(Image.open(next(v for k, v in files.items() if k.startswith("cutouts"))))
    assert cut[..., 3][H // 2, 4] == 255  # was 178 (0.7) before
    eff = np.asarray(Image.open(files["effect"]))
    assert eff[..., 3][H // 2, 4] == 255 and eff[..., 3][H // 2, W - 4] == 0


class LeakyMAM2(FakeMAM2):
    """Matting Anything 2 that also gives faint alpha (0.3) to everything outside the object."""

    def matte_image(self, rgb, prompts, matter_max_size=None):
        return {p["obj_id"]: np.where(np.asarray(p["mask"]), 0.9, 0.3).astype(np.float32) for p in prompts}


def test_mam2_mattes_keep_only_their_own_object(tmp_path, picture):
    """MAM2 also gives faint alpha to the other objects; each matte is limited to its own (slightly grown) object."""
    r = FakeRunner()
    r.mam = LeakyMAM2()
    job = sj.StudioJob(r, _job(tmp_path, "sam_run", [picture], {"media": "image", "concepts": ["dog"]},
                               sam_matte="mam2"))
    out = job.soften(_rgb(), {1: BOX.copy(), 2: LEFT.copy()})
    box = out[1]
    assert box[H // 3, W // 3] > 0.85                  # inside its own object
    assert box[H - 2, W - 2] < 0.01 and box[2, W - 2] < 0.01  # the 0.3 leak far away is gone
    assert out[2][H // 2, 4] > 0.85 and out[2][H // 2, W - 2] < 0.01


def test_background_blur_keeps_the_subject_colour_out():
    """Blur the background: no halo of the subject's colour in the background next to it."""
    import torch

    h, w = 40, 80
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, :40] = (40, 40, 200)      # background: blue
    rgb[:, 40:] = (230, 200, 150)    # subject: beige
    m = np.zeros((h, w), np.float32)
    m[:, 40:] = 1.0
    opts = fx.FxOptions(effect="blur_bg", strength=30)
    frame, _a = fx.render(rgb, [m], [1], {1: "person"}, opts)
    near = frame[h // 2, 36].astype(int)   # background, 4 px from the subject's edge
    assert abs(near[0] - 40) < 8 and abs(near[2] - 200) < 8, near   # still blue, not mixed with beige
    assert (frame[h // 2, 60] == rgb[h // 2, 60]).all()              # the subject stays sharp
