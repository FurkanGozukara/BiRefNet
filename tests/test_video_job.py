"""VideoJob orchestration with fake engines: trim range, subject tracking in lockstep, MAM2 prompts, CorridorKey
foreground, frame step, naming. No GPU or model files needed."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_video import FPS, H, N, W, write_source  # noqa: E402

from rmbg_app.processing import video as vid  # noqa: E402
from rmbg_app.settings import AppSettings  # noqa: E402
from rmbg_app.worker import video_job as vj  # noqa: E402
from rmbg_app.worker.runner import JobCancelled  # noqa: E402

LEFT = np.zeros((H, W), np.float32)
LEFT[:, : W // 2] = 1.0
TOP = np.zeros((H, W), np.float32)
TOP[: H // 2] = 1.0


class FakeVRMBG3:
    scene_cuts = []

    def process(self, frames, cancel=None, total=None, scene_cut=None, **kw):
        for f in frames:
            if cancel is not None and cancel.is_set():
                raise type("Cancelled", (Exception,), {})()
            yield LEFT.copy()

    def predict_image(self, rgb, passes=1):
        return LEFT.copy()


class FakeSAM:
    def __init__(self):
        self.prompts = None

    def segment_image(self, rgb, text=None, points=None, point_labels=None, **kw):
        return [{"mask": TOP.copy(), "score": 0.9, "box": [0, 0, W, H // 2], "obj_id": 1},
                {"mask": 1 - TOP, "score": 0.8, "box": [0, H // 2, W, H], "obj_id": 2}]

    def track_video(self, frames, prompts, mode="selected", cancel=None, num_frames=None, **kw):
        self.prompts, self.mode = prompts, mode
        got = list(frames)  # reads everything ahead before yielding, like a backward pass would
        for i, _rgb in got:
            yield i, {1: TOP.copy()}


class FakeMAM2:
    def __init__(self):
        self.prompts = None

    def track_video(self, frames, prompts, matter_max_size=None, cancel=None, num_frames=None, **kw):
        self.prompts = prompts
        rgb0 = frames(0, 1)
        next(iter(rgb0))
        for i, _rgb in frames(0, None):
            yield i, {1: LEFT.copy(), 2: TOP.copy()}


class FakeCK:
    def key(self, rgb, hint, cancel=None, **kw):
        fg = np.zeros_like(rgb)
        fg[..., 2] = 255
        return fg, np.asarray(hint, np.float32)

    @staticmethod
    def auto_screen(rgb, hint=None):
        return "green"


class FakeRunner:
    device = "cpu"

    def __init__(self):
        self.cancel = threading.Event()
        self.events, self.loaded = [], []
        self.engines = {"vrmbg3": FakeVRMBG3(), "sam3": FakeSAM(), "mam2": FakeMAM2(),
                        "corridorkey_green": FakeCK(), "corridorkey_blue": FakeCK()}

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

    def drop_video(self, key):
        pass

    def get_video_engine(self, job, key, s, precision=None):
        self.loaded.append(key)
        return self.engines[key]


@pytest.fixture
def src(out_dir):
    return write_source(out_dir / "clip.mp4")


def _job(out_dir, src, extra=None, **settings):
    s = AppSettings(video_outputs=["mask_mp4"], output_dir=str(out_dir), **settings)
    return {"id": "j1", "kind": "video", "settings": s.to_dict(), "inputs": [str(src)], "extra": extra or {},
            "output_dir": str(out_dir)}


def _mask_frames(path):
    return [f[..., 0].astype(np.float32) / 255 for f in vid.iter_frames(path)]


def test_vrmbg3_trim_and_naming(out_dir, src):
    r = FakeRunner()
    res = vj.VideoJob(r, _job(out_dir, src, {"start_s": 0.5, "end_s": 1.5}, video_engine="vrmbg3")).run()
    assert res["frames"] == int(FPS) and r.loaded == ["vrmbg3"]
    p = Path(res["outputs"]["mask_mp4"])
    assert p.name == "clip_0.5-1.5s_mask.mp4"
    m = _mask_frames(p)
    assert len(m) == int(FPS) and m[0][:, : W // 2 - 4].mean() > 0.95 and m[0][:, W // 2 + 4:].mean() < 0.05


def test_subject_text_tracks_in_lockstep(out_dir, src):
    r = FakeRunner()
    extra = {"subject": {"mode": "text", "frame_index": 6, "keep": None}}
    res = vj.VideoJob(r, _job(out_dir, src, extra, video_engine="vrmbg3", video_subject="text",
                              video_subject_text="person", subject_expand_px=0)).run()
    assert res["frames"] == N
    sam = r.engines["sam3"]
    assert sam.mode == "all_instances" and sam.prompts[0]["text"] == "person" and sam.prompts[0]["frame_index"] == 6
    m = _mask_frames(res["outputs"]["mask_mp4"])
    assert len(m) == N
    # LEFT (matte) x TOP (subject) = top-left quarter only
    f = m[N // 2]
    assert f[4: H // 2 - 4, 4: W // 2 - 4].mean() > 0.9 and f[H // 2 + 4:].mean() < 0.05 and f[:, W // 2 + 4:].mean() < 0.05


def test_subject_several_concepts(out_dir, src):
    """"person, cup; milk jug" keeps every one of them: one text prompt per concept, as in SAM 3.1 Studio."""
    r = FakeRunner()
    extra = {"subject": {"mode": "text", "frame_index": 0, "keep": None}, "end_s": 0.5}
    vj.VideoJob(r, _job(out_dir, src, extra, video_engine="vrmbg3", video_subject="text",
                        video_subject_text="person, cup; milk jug")).run()
    sam = r.engines["sam3"]
    assert sam.mode == "all_instances" and [p["text"] for p in sam.prompts] == ["person", "cup", "milk jug"]


def test_find_concepts_numbers_every_match():
    found = vj.find_concepts(FakeSAM(), np.zeros((H, W, 3), np.uint8), "person, cup")
    assert [d["obj_id"] for d in found] == [1, 2, 3, 4]
    assert [d["label"] for d in found] == ["person", "person", "cup", "cup"]


class NothingSAM(FakeSAM):
    def track_video(self, frames, prompts, mode="selected", cancel=None, num_frames=None, **kw):
        self.prompts, self.mode = prompts, mode
        for i, _rgb in frames:
            yield i, {}


def test_subject_found_nowhere_fails(out_dir, src):
    """An empty video is never handed back as a finished result."""
    r = FakeRunner()
    r.engines["sam3"] = NothingSAM()
    extra = {"subject": {"mode": "text", "frame_index": 0, "keep": None}, "end_s": 0.5}
    with pytest.raises(RuntimeError, match="on no frame"):
        vj.VideoJob(r, _job(out_dir, src, extra, video_engine="vrmbg3", video_subject="text",
                            video_subject_text="unicorn")).run()
    assert not list(Path(out_dir).glob("videos/*_mask.mp4"))


def test_subject_ticked_masks_and_step(out_dir, src):
    r = FakeRunner()
    extra = {"subject": {"mode": "text", "frame_index": 5, "keep": [2]}}
    res = vj.VideoJob(r, _job(out_dir, src, extra, video_engine="vrmbg3", video_subject="text",
                              video_subject_text="person", video_frame_step=2)).run()
    assert res["frames"] == N // 2
    sam = r.engines["sam3"]
    assert sam.mode == "selected" and len(sam.prompts) == 1 and "mask" in sam.prompts[0]
    assert sam.prompts[0]["frame_index"] == 2  # source frame 5 snapped to the step grid: rel 2 (= source 4)


def test_mam2_auto_prompt_and_union(out_dir, src):
    r = FakeRunner()
    res = vj.VideoJob(r, _job(out_dir, src, {"preview": True, "end_s": 1.0}, video_engine="mam2")).run()
    assert res["frames"] == int(FPS) and Path(res["outputs"]["mask_mp4"]).name == "clip_try_0s_mask.mp4"
    pr = r.engines["mam2"].prompts
    assert pr[0]["obj_id"] == 1 and pr[0]["mask"].mean() == pytest.approx(0.5)
    f = _mask_frames(res["outputs"]["mask_mp4"])[3]
    assert f[H // 2 + 4:, W // 2 + 4:].mean() < 0.05 and f[:H // 2 - 4].mean() > 0.95  # LEFT u TOP


def test_mam2_clicks(out_dir, src):
    r = FakeRunner()
    extra = {"subject": {"mode": "clicks", "frame_index": 0, "points": [[10, 10]], "labels": [1]}}
    vj.VideoJob(r, _job(out_dir, src, extra, video_engine="mam2", video_subject="clicks")).run()
    assert r.engines["mam2"].prompts[0]["points"] == [[10, 10]] and "sam3" not in r.loaded


def test_corridorkey_uses_foreground(out_dir, src, monkeypatch):
    from rmbg_app.engines.corridorkey import hints

    monkeypatch.setattr(hints, "chroma_hint", lambda rgb, screen="green", **k: np.ones(rgb.shape[:2], np.float32))
    r = FakeRunner()
    job = _job(out_dir, src, {"end_s": 0.5}, video_engine="corridorkey", corridorkey_screen="auto")
    job["settings"]["video_outputs"] = ["greenscreen_mp4", "mask_mp4"]
    res = vj.VideoJob(r, job).run()
    assert "corridorkey_green" in r.loaded
    g = next(vid.iter_frames(res["outputs"]["greenscreen_mp4"])).astype(int)
    # the keyer's (blue) foreground is used where the hint is opaque
    assert g[..., 2].mean() > 150


def test_cancel_stops(out_dir, src):
    r = FakeRunner()
    r.cancel.set()
    with pytest.raises(JobCancelled):
        vj.VideoJob(r, _job(out_dir, src, video_engine="vrmbg3")).run()
    assert not list(Path(out_dir).glob("videos/*_mask.mp4"))


@pytest.mark.parametrize("bg", ["", "   ", "gone.png"])
def test_bg_picture_output_without_picture_fails_before_models(out_dir, src, bg):
    """A job queued with 'Cutout on background image MP4' ticked and no usable picture (empty after a preset, or a
    stale temp path) stops at its start with the cause and the fix, before any model loads or file is written."""
    r = FakeRunner()
    job = _job(out_dir, src, video_engine="vrmbg3")
    job["settings"]["video_outputs"] = ["webm_alpha", "cutout_mp4_on_bg_image"]
    job["settings"]["bg_image"] = str(Path(out_dir) / bg) if bg == "gone.png" else bg
    with pytest.raises(RuntimeError) as exc:
        vj.VideoJob(r, job).run()
    msg = str(exc.value)
    assert "needs a background picture" in msg and "Pictures tab" in msg and "untick" in msg
    assert r.loaded == [] and not list(Path(out_dir).glob("videos/*"))


def test_bg_picture_output_with_picture_keeps_every_output(out_dir, src):
    from PIL import Image

    bgp = Path(out_dir) / "bg.png"
    Image.new("RGB", (W, H), (200, 30, 30)).save(bgp)
    r = FakeRunner()
    job = _job(out_dir, src, {"end_s": 0.5}, video_engine="vrmbg3", bg_image=str(bgp))
    job["settings"]["video_outputs"] = ["mask_mp4", "cutout_mp4_on_bg_image"]
    res = vj.VideoJob(r, job).run()
    assert set(res["outputs"]) == {"mask_mp4", "cutout_mp4_on_bg_image"}
    f = next(vid.iter_frames(res["outputs"]["cutout_mp4_on_bg_image"])).astype(int)
    assert f[:, W // 2 + 8:, 0].mean() > 150  # the picture shows where the matte (LEFT) is empty


def _runner_with_fake_sam(monkeypatch):
    from rmbg_app.worker.runner import Runner

    events = []
    r = Runner(events.append, threading.Event())
    sam = FakeSAM()
    monkeypatch.setattr(r, "get_video_engine", lambda *a, **k: sam)
    monkeypatch.setattr(r, "free_for_video", lambda *a, **k: None)
    monkeypatch.setattr(r, "log", lambda *a, **k: None)
    return r, events


def test_find_subject_job(out_dir, src, monkeypatch):
    r, events = _runner_with_fake_sam(monkeypatch)
    job = {"id": "s1", "kind": "subject", "settings": AppSettings().to_dict(), "inputs": [str(src)],
           "extra": {"frame_index": 3, "text": "person", "points": [], "labels": []}}
    res = r.run_subject(job)
    assert res == {"found": 2, "frame_index": 3}
    item = [e for e in events if e.get("t") == "item"][-1]
    assert Path(item["outputs"]["overlay"]).is_file()
    assert [c["obj_id"] for c in item["candidates"]] == [1, 2]


def test_keep_subject_images(monkeypatch):
    r, _ = _runner_with_fake_sam(monkeypatch)
    rgb = np.zeros((H, W, 3), np.uint8)
    out = r.keep_subject("i1", AppSettings(subject_expand_px=0), [rgb], [LEFT.copy()], "cat")
    # both fake matches together cover the frame, so the matte is unchanged
    assert np.allclose(out[0], LEFT, atol=1e-5)


def test_two_pass_subject_corridorkey_low_vram(out_dir, src, monkeypatch):
    """8 GB: SAM 3.1 tracks first into the mask spool, then CorridorKey keys with the tracked masks as hints."""
    r = FakeRunner()
    order = []
    orig = r.get_video_engine
    r.get_video_engine = lambda job, key, s, precision=None: (order.append(key), orig(job, key, s))[1]
    r.ensure_specs = lambda *a, **k: None
    r.video_precision = lambda s, key: "int8"
    dropped = []
    r.drop_video = dropped.append
    extra = {"subject": {"mode": "text", "frame_index": 0, "keep": None}, "end_s": 1.0}
    job = _job(out_dir, src, extra, video_engine="corridorkey", corridorkey_screen="green", video_subject="text",
               video_subject_text="person", vram_preset="8 GB", subject_expand_px=0)
    res = vj.VideoJob(r, job).run()
    assert order == ["sam3", "corridorkey_green"] and dropped == ["sam3"]
    assert res["frames"] == int(FPS)
    f = _mask_frames(res["outputs"]["mask_mp4"])[4]
    # the hint is the tracked TOP mask (FakeCK returns the hint as alpha), restricted by itself
    assert f[4: H // 2 - 4].mean() > 0.9 and f[H // 2 + 4:].mean() < 0.05
    from rmbg_app.config import TEMP_DIR

    assert not list((Path(TEMP_DIR) / "video_masks").glob("masks_*"))  # the spool is removed after the job


def test_tier_rules():
    assert vj.subject_two_pass("corridorkey", 12, 1920, 1080) and not vj.subject_two_pass("corridorkey", 16, 1920, 1080)
    assert vj.subject_two_pass("vrmbg3", 8, 3840, 2160) and not vj.subject_two_pass("vrmbg3", 8, 1920, 1080)
    assert vj.subject_two_pass("frame", 24, 1920, 1080, "rmbg3") and not vj.subject_two_pass("frame", 8, 1920, 1080, "birefnet")
    assert vj.sam_tracking_params(8)["detect_every"] == 10 and vj.sam_tracking_params(32)["detect_every"] == 1


def test_queue_forwards_extra_to_worker():
    """Trim range, preview flag and subject prompts travel in job["extra"]: the worker must receive them."""
    import collections

    from rmbg_app.queue_manager import QueueManager

    sent = []
    qm = QueueManager.__new__(QueueManager)
    qm.jobs, qm.lock, qm.version, qm.paused = collections.OrderedDict(), threading.RLock(), 0, False
    qm.running_id, qm.worker_state, qm.logs, qm._dirty = None, "stopped", [], False
    qm.worker = type("W", (), {"submit": lambda self, job: sent.append(job), "alive": lambda self: True})()
    qm._changed = lambda: None
    qm.add("subject", AppSettings().to_dict(), title="t", inputs=["clip.mp4"], front=True, model="sam3",
           extra={"frame_index": 3, "text": "person"})
    if not sent:
        qm._dispatch()
    assert sent and sent[0]["extra"] == {"frame_index": 3, "text": "person"}


def test_queue_restarts_worker_after_cuda_error():
    """A CUDA error ends the worker: the next job must go to a fresh worker, never to the dying one."""
    import collections

    from rmbg_app.queue_manager import QueueManager

    calls = []

    class W:
        def submit(self, job):
            calls.append(("submit", job["id"]))

        def force_stop(self):
            calls.append(("stop", None))

        def alive(self):
            return True

    qm = QueueManager.__new__(QueueManager)
    qm.jobs, qm.lock, qm.version, qm.paused = collections.OrderedDict(), threading.RLock(), 0, False
    qm.running_id, qm.worker_state, qm.logs, qm._dirty = None, "stopped", [], False
    qm.worker = W()
    qm._changed = lambda: None
    a = qm.add("video", AppSettings().to_dict(), title="a", inputs=["a.mp4"])
    b = qm.add("video", AppSettings().to_dict(), title="b", inputs=["b.mp4"])
    assert calls == [("submit", a)]
    qm._on_event({"t": "done", "job": a, "status": "error", "error": "CUDA error", "restart_worker": True})
    assert calls == [("submit", a), ("stop", None), ("submit", b)]
    assert qm.jobs[a]["status"] == "error" and qm.jobs[b]["status"] == "running"
    qm._on_event({"t": "done", "job": b, "status": "error", "error": "ValueError"})
    assert calls[-1] == ("submit", b)  # an ordinary error keeps the worker


def test_graphs_dropped_after_any_unload():
    """A CUDA graph captured beside another engine must not be replayed after that engine unloads (Linux A6000:
    VRMBG-3.0 replay after SAM 3.1's unload -> unspecified launch failure): every engine re-captures."""
    from rmbg_app.worker.runner import Runner

    class Eng:
        def __init__(self, single):
            self.key, self.unloaded = "k", False
            if single:
                self._graph = object()
            else:
                self._graphs = {(1,): object()}

        def unload(self):
            self.unloaded = True

    r = Runner(lambda e: None, None)
    r._device = "cpu"
    v, sam, ck, bir = Eng(True), Eng(False), Eng(False), Eng(False)
    r.video, r.video_keys, r.birefnet = {"vrmbg3": v, "sam3": sam, "corridorkey_green": ck}, {}, bir
    r.drop_video("sam3")
    assert sam.unloaded and v._graph is None and ck._graphs == {} and bir._graphs == {}
    v._graph, ck._graphs = object(), {(2,): object()}
    r.free_for_video({"vrmbg3", "corridorkey_green"}, AppSettings(vram_preset="8 GB"))
    assert bir.unloaded and v._graph is None and ck._graphs == {}
    v._graph = object()
    r.free_for_video({"vrmbg3"}, AppSettings(vram_preset="32 GB+"))  # nothing unloaded: graphs kept
    assert v._graph is not None


def test_frame_pump_end_reaches_a_slow_consumer(out_dir):
    """The end marker waits for room: a consumer slower than the decoder (queue full for > 5 s at the end) used to
    lose it and wait forever after the last frame."""
    import time

    src = write_source(out_dir / "short.mp4", n=2)
    pump = vj.FramePump(str(src), 0, 2, 1, ahead=1)
    got, done = [], threading.Event()

    def consume():
        for i, _rgb in pump:
            got.append(i)
            if i == 0:
                time.sleep(6.0)  # frame 1 fills the queue and the decoder ends while this frame is "processed"
        done.set()

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    assert done.wait(20), "the consumer never saw the end of the frames"
    assert got == [0, 1]


def test_free_for_video_makes_room_on_big_cards(monkeypatch):
    """32 GB+: other engines are unloaded (biggest first) until the headroom is free, not by the tier alone."""
    from rmbg_app.worker import runner as rmod
    from rmbg_app.worker.runner import Runner

    class Eng:
        key = "k"

        def __init__(self, gb):
            self.gb, self.unloaded = gb, False

        def unload(self):
            self.unloaded = True

    r = Runner(lambda e: None, None)
    r._device = "cuda"
    rm3, sam, ck, bir = Eng(14), Eng(5), Eng(3), Eng(2)
    r.rmbg3, r.rmbg3_key, r.birefnet = rm3, "x", bir
    r.video, r.video_keys = {"sam3": sam, "corridorkey_green": ck}, {}
    total = {"used": 30.5}
    monkeypatch.setattr(rmod.Runner, "_free_vram_gb", lambda self: 32.0 - total["used"])

    def unload_of(e):
        def f():
            e.unloaded = True
            total["used"] -= e.gb
        return f
    for e in (rm3, sam, ck, bir):
        e.unload = unload_of(e)
    r.free_for_video({"vrmbg3"}, AppSettings(vram_preset="32 GB+"))
    # 1.5 GB free -> RMBG-3.0 goes (15.5 free) and the job has its headroom: SAM 3.1, the Keyer and BiRefNet stay
    assert rm3.unloaded and r.rmbg3 is None and not sam.unloaded and not ck.unloaded and not bir.unloaded
    total["used"] = 28.0
    r.free_for_video({"vrmbg3", "sam3"}, AppSettings(vram_preset="32 GB+"))
    assert ck.unloaded and "corridorkey_green" not in r.video and not sam.unloaded  # kept: the job needs it
