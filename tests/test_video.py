from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from rmbg_app.processing import postprocess as pp
from rmbg_app.processing import video as vid

HAS_FFMPEG = vid.ffmpeg_path() is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")
HAS_CUDA = pp.cuda_available()

W, H, N, FPS = 160, 120, 24, 12


def make_frame(i, w=W, h=H):
    """Flat colour blocks; the top-left block's brightness encodes the frame index."""
    f = np.zeros((h, w, 3), np.uint8)
    f[..., 0] = 180
    f[..., 2] = 60
    f[: h // 4, : w // 4] = min(255, 10 * i)
    return f


def make_alpha(i, w=W, h=H):
    """Left quarter 1.0, right quarter 0.0, middle 0.5, plus a moving opaque square."""
    a = np.full((h, w), 0.5, np.float32)
    a[:, : w // 4] = 1.0
    a[:, -w // 4:] = 0.0
    x = (i * 3) % (w // 2) + w // 4
    a[h // 2 - 8: h // 2 + 8, x: x + 16] = 1.0
    return a


def write_source(path: Path, w=W, h=H, n=N, fps=FPS, audio=True):
    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=fps)
        vs.codec_context.width, vs.codec_context.height, vs.codec_context.pix_fmt = w, h, "yuv444p"
        vs.codec_context.options = {"qp": "0", "preset": "ultrafast"}
        as_ = c.add_stream("aac", rate=48000, layout="stereo") if audio else None
        for i in range(n):
            for pkt in vs.encode(av.VideoFrame.from_ndarray(make_frame(i, w, h), format="rgb24")):
                c.mux(pkt)
        for pkt in vs.encode(None):
            c.mux(pkt)
        if as_ is not None:
            total = int(48000 * n / fps)
            t = np.arange(total) / 48000.0
            tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            pcm = np.stack([tone, tone])
            step = 1024
            for s in range(0, total, step):
                chunk = np.ascontiguousarray(pcm[:, s:s + step])
                fr = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                fr.sample_rate = 48000
                fr.pts = s
                fr.time_base = Fraction(1, 48000)
                for pkt in as_.encode(fr):
                    c.mux(pkt)
            for pkt in as_.encode(None):
                c.mux(pkt)
    return path


@pytest.fixture
def src(out_dir):
    return write_source(out_dir / "src.mp4")


def test_probe(src):
    info = vid.probe(src)
    assert info["fps"] == pytest.approx(FPS)
    assert info["frames"] == N
    assert (info["width"], info["height"]) == (W, H)
    assert info["duration"] == pytest.approx(N / FPS, abs=0.15)
    assert info["has_audio"] and info["codec"] == "h264" and info["has_alpha"] is False


def test_iter_frames_ranges(src):
    frames = list(vid.iter_frames(src))
    assert len(frames) == N and frames[0].shape == (H, W, 3) and frames[0].dtype == np.uint8
    sub = list(vid.iter_frames(src, start=5, end=17, step=3))
    idx = [int(round(f[: H // 8, : W // 8].mean() / 10)) for f in sub]
    assert idx == [5, 8, 11, 14]
    rgba = next(vid.iter_frames(src, rgba=True))
    assert rgba.shape == (H, W, 4) and rgba[..., 3].min() == 255


def _encode_all(out_dir, src, kinds, backend, w=W, h=H, name="clip", **kw):
    bg = out_dir / "bgimg.png"
    Image.new("RGB", (64, 64), (0, 0, 255)).save(bg)
    vo = vid.VideoOutputs(out_dir, name, FPS, (w, h), kinds, bg_color="#00FF00", audio_from=str(src),
                          bg_image=str(bg), backend=backend, **kw)
    for i in range(N):
        fr = make_frame(i, w, h)
        vo.write(fr, make_alpha(i, w, h))
    return vo.close()


def _check_alpha_file(path):
    st = vid.alpha_stats(path)
    assert st["frames"] > 0 and not st["flat"], st
    fr = next(vid.iter_frames(path, rgba=True))
    a = fr[..., 3].astype(int)
    w = a.shape[1]
    assert a[:, 4: w // 4 - 4].mean() > 245
    assert a[:, -w // 4 + 4: -4].mean() < 10
    assert abs(a[:8, w // 2 - 8: w // 2 + 8].mean() - 128) < 10
    return st


@needs_ffmpeg
def test_all_kinds_ffmpeg(out_dir, src):
    paths = _encode_all(out_dir, src, list(vid.KINDS), "ffmpeg")
    assert set(paths) == set(vid.KINDS)
    for k in ("webm_alpha", "prores4444"):
        info = vid.probe(paths[k])
        assert info["has_alpha"], (k, info)
        assert info["frames"] == N or info["duration"] == pytest.approx(N / FPS, abs=0.2)
        assert info["has_audio"], k
        _check_alpha_file(paths[k])
    gs = list(vid.iter_frames(paths["greenscreen_mp4"]))
    assert len(gs) == N
    g = gs[0].astype(int)
    assert g[:, -10:, 1].mean() > 230 and g[:, -10:, 0].mean() < 25  # transparent side shows green
    assert abs(g[60, 10, 0] - 180) < 12  # opaque side keeps the subject
    assert vid.probe(paths["greenscreen_mp4"])["has_audio"]
    ob = next(vid.iter_frames(paths["cutout_mp4_on_bg_image"])).astype(int)
    assert ob[:, -10:, 2].mean() > 230 and ob[:, -10:, 1].mean() < 25
    m = next(vid.iter_frames(paths["mask_mp4"])).astype(int)
    assert m[:, 4:30, 0].mean() > 245 and m[:, -30:-4, 0].mean() < 10
    assert abs(m[:8, 72:88, 0].mean() - 128) < 6
    assert not vid.probe(paths["mask_mp4"])["has_audio"]
    pngs = sorted(Path(paths["png_sequence"]).glob("*.png"))
    assert len(pngs) == N
    p0 = np.asarray(Image.open(pngs[0]))
    assert p0.shape == (H, W, 4) and np.array_equal(p0[..., 3], (make_alpha(0) * 255 + 0.5).astype(np.uint8))


@needs_ffmpeg
def test_collision_safe_video_names(out_dir, src):
    a = _encode_all(out_dir, src, ["mask_mp4", "png_sequence"], "ffmpeg", name="dup")
    b = _encode_all(out_dir, src, ["mask_mp4", "png_sequence"], "ffmpeg", name="dup")
    assert Path(a["mask_mp4"]).name == "dup_mask.mp4" and Path(b["mask_mp4"]).name == "dup_mask_0001.mp4"
    assert Path(b["png_sequence"]).name == "dup_png_0001"


def test_pyav_fallback_kinds(out_dir, src):
    paths = _encode_all(out_dir, src, ["webm_alpha", "prores4444", "greenscreen_mp4", "mask_mp4"], "pyav")
    for k in ("webm_alpha", "prores4444"):
        assert vid.probe(paths[k])["has_alpha"], k
        _check_alpha_file(paths[k])
        assert vid.probe(paths[k])["has_audio"], k
    assert vid.probe(paths["greenscreen_mp4"])["has_audio"]
    assert len(list(vid.iter_frames(paths["mask_mp4"]))) == N


@needs_ffmpeg
def test_odd_size_and_audio_trim(out_dir):
    s = write_source(out_dir / "odd.mp4", w=161, h=121)
    paths = _encode_all(out_dir, s, ["webm_alpha", "greenscreen_mp4", "prores4444"], "ffmpeg", w=161, h=121,
                        audio_start=0.5)
    assert (vid.probe(paths["greenscreen_mp4"])["width"], vid.probe(paths["greenscreen_mp4"])["height"]) == (162, 122)
    assert (vid.probe(paths["prores4444"])["width"], vid.probe(paths["prores4444"])["height"]) == (161, 121)
    with av.open(paths["greenscreen_mp4"]) as c:
        a = c.streams.audio[0]
        adur = float(a.duration * a.time_base) if a.duration else 0.0
    assert N / FPS - 0.1 <= adur <= N / FPS + 0.1  # padded with silence to the video's end, then cut
    for k in paths:  # a shorter audio track never shortens the video
        assert len(list(vid.iter_frames(paths[k]))) == N, k


def test_writer_rejects_bad_input(out_dir):
    with pytest.raises(ValueError):
        vid.VideoOutputs(out_dir, "x", FPS, (W, H), ["nope"])
    with pytest.raises(ValueError):
        vid.VideoOutputs(out_dir, "x", FPS, (W, H), ["cutout_mp4_on_bg_image"])
    vo = vid.VideoOutputs(out_dir, "x", FPS, (W, H), ["mask_mp4"])
    with pytest.raises(ValueError):
        vo.write(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10), np.float32))
    vo.abort()


def test_refine_option_runs(out_dir, src):
    paths = _encode_all(out_dir, src, ["greenscreen_mp4"], "auto", refine_foreground=True, device="cpu")
    assert len(list(vid.iter_frames(paths["greenscreen_mp4"]))) == N


# ------------------------------------------------------------------ temporal smoother
def test_temporal_smoother_reduces_flicker_without_ghosting():
    rng = np.random.default_rng(0)
    base = np.zeros((64, 64), np.float32)
    base[:, :32] = 0.6
    sm = vid.TemporalSmoother(strength=0.8, motion_threshold=0.1)
    raw, smooth = [], []
    for i in range(30):
        a = np.clip(base + rng.normal(0, 0.02, base.shape).astype(np.float32), 0, 1)
        raw.append(a)
        smooth.append(sm(a))
    raw, smooth = np.stack(raw[5:]), np.stack(smooth[5:])
    assert smooth.std(axis=0).mean() < raw.std(axis=0).mean() * 0.6
    assert smooth.dtype == np.float32 and smooth.min() >= 0 and smooth.max() <= 1
    # a large change (object moved) is followed at once
    moved = np.zeros_like(base)
    moved[:, 32:] = 1.0
    out = sm(moved)
    assert out[:, 40:56].mean() > 0.95 and out[:, 4:28].mean() < 0.05
    sm.reset()
    assert np.array_equal(sm(base), base)
    assert np.array_equal(vid.TemporalSmoother(0)(base), base)


def test_temporal_smoother_uses_rgb_motion():
    sm = vid.TemporalSmoother(strength=0.9, motion_threshold=0.1, blur_px=1)
    a0 = np.full((16, 16), 0.5, np.float32)
    a1 = np.full((16, 16), 0.55, np.float32)  # small matte change ...
    f0 = np.zeros((16, 16, 3), np.uint8)
    f1 = np.full((16, 16, 3), 255, np.uint8)  # ... but the picture changed completely
    sm(a0, f0)
    assert np.allclose(sm(a1, f1), a1)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_temporal_smoother_torch_cuda():
    import torch

    sm = vid.TemporalSmoother(0.5)
    a = torch.rand(32, 32, device="cuda")
    sm(a)
    out = sm(a * 0.98)
    assert isinstance(out, torch.Tensor) and out.is_cuda and out.shape == (32, 32)


def test_ffmpeg_start_runs_no_python_in_the_child(monkeypatch):
    """No preexec_fn on Linux (it can deadlock between fork and exec in a threaded GPU worker); the priority is
    lowered from the parent after the start."""
    monkeypatch.setattr(vid.sys, "platform", "linux")
    assert "preexec_fn" not in vid._popen_kwargs(True) and vid._popen_kwargs(True) == {}
    calls = []
    monkeypatch.setattr(vid.os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(vid.os, "getpriority", lambda which, who: 2, raising=False)
    monkeypatch.setattr(vid.os, "setpriority", lambda which, who, prio: calls.append((who, prio)), raising=False)
    vid._lower_priority(type("P", (), {"pid": 4321})())
    assert calls == [(4321, 12)]
