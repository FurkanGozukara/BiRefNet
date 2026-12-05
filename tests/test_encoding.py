"""Output encoding options: codec / NVENC fallback / quality / pixel format / audio / custom FFmpeg arguments."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_video import FPS, H, N, W, make_alpha, make_frame, needs_ffmpeg, write_source  # noqa: E402

from rmbg_app.processing import encoding as enc  # noqa: E402
from rmbg_app.processing import video as vid  # noqa: E402


@pytest.fixture
def src(out_dir):
    return write_source(out_dir / "src.mp4")


def _encode(out_dir, src, kinds, encoding, backend="ffmpeg", name="clip", **kw):
    vo = vid.VideoOutputs(out_dir, name, FPS, (W, H), kinds, audio_from=str(src), backend=backend,
                          encoding=encoding, **kw)
    for i in range(N):
        vo.write(make_frame(i), make_alpha(i))
    return vo.close(), vo


# ---------------------------------------------------------------------------------------------- pure functions
def test_codec_key_quality_pixel_format():
    assert enc.codec_key("libx265") == "h265" and enc.codec_key("nope") == "h264"
    assert enc.clamp_quality("h264", 99) == 51 and enc.clamp_quality("h264_nvenc", 0) == 1
    assert enc.clamp_quality("av1", "x") == enc.CODECS["av1"].q_default
    assert enc.pixel_format_for("h264", "yuv420p10le") == "yuv420p"
    assert enc.pixel_format_for("av1", "yuv444p10le") == "yuv420p10le"
    assert enc.pixel_format_for("hevc_nvenc", "yuv444p10le") == "yuv444p10le"


def test_cpu_video_args():
    a = enc.video_args("h265", 22, "yuv420p10le", "slow", h265_tune="grain")
    assert a[:4] == ["-c:v", "libx265", "-crf", "22"] and "grain" in a and "hvc1" in a
    assert a[-2:] == ["-pix_fmt", "yuv420p10le"]
    b = enc.video_args("av1", 30, "yuv420p", "fast", av1_grain=12)
    assert "libsvtav1" in b and "8" in b and "film-grain=12:film-grain-denoise=0" in b


def test_nvenc_disabled_falls_back(monkeypatch):
    monkeypatch.setenv(enc.NVENC_DISABLE_ENV, "1")
    notes = []
    a = enc.video_args("hevc_nvenc", 19, "yuv420p10le", "medium", log=notes.append)
    assert a[1] == "libx265" and a[-1] == "yuv420p10le"
    assert notes and "libx265" in notes[0]
    assert "not available" in enc.nvenc_status("h264_nvenc")


def test_nvenc_args_shape():
    a = enc.nvenc_args("hevc_nvenc", 19, "yuv420p10le", "slow")
    assert a[:4] == ["-c:v", "hevc_nvenc", "-preset", "p5"] and "main10" in a and a[-1] == "p010le"
    assert "-spatial-aq" not in enc.nvenc_args("h264_nvenc", 19, "yuv420p", "fast", spatial_aq=False)


def test_audio_args():
    assert enc.audio_args("auto", ".webm") == ["-c:a", "libopus", "-b:a", "160k"]
    assert enc.audio_args("auto", ".mov") == ["-c:a", "pcm_s16le"]
    assert enc.audio_args("auto", ".mp4", bitrate="256k") == ["-c:a", "aac", "-b:a", "256k"]
    assert enc.audio_args("none", ".mp4") is None
    assert enc.audio_args("copy", ".mp4", "aac") == ["-c:a", "copy"]
    assert enc.audio_args("copy", ".mp4", "pcm_s24le")[1] == "aac"      # MP4 cannot hold PCM
    assert enc.audio_args("copy", ".webm", "aac")[1] == "libopus"
    assert enc.audio_args("opus", ".mov")[1] == "aac"


@pytest.mark.parametrize("text,err", [
    ("-i x.mp4", "-i"), ("-crf", "needs a value"), ("output.mp4", "not an option"), ("-c:a aac", "audio"),
    ("-f avi", "-f avi"), ('-x265-params "a=1', "quotes"),
])
def test_custom_args_refused(text, err):
    args, suffix, e = enc.parse_custom_args(text)
    assert e and err in e and not args


def test_custom_args_parsed():
    assert enc.parse_custom_args("  ") == ([], "", None)
    a, s, e = enc.parse_custom_args("-crf 12 -preset slow", "h265")
    assert e is None and a[:2] == ["-c:v", "libx265"] and s == ".mp4"
    a, s, e = enc.parse_custom_args("-c:v prores_ks -profile:v 3")
    assert e is None and s == ".mov"
    a, s, e = enc.parse_custom_args("-c:v libx264 -f matroska")
    assert e is None and s == ".mkv" and "-f" not in a
    assert enc.default_pix_args("hevc_nvenc", "yuv420p10le") == ["-pix_fmt", "p010le"]
    assert enc.default_pix_args("ffv1", "yuv420p") == []


def test_encoding_from_settings():
    from rmbg_app.settings import AppSettings
    s = AppSettings()
    e = enc.Encoding.from_settings(s)
    assert e.codec in enc.CODECS and e.audio in enc.AUDIO_CHOICES and e.webm_speed in enc.WEBM_SPEEDS


@needs_ffmpeg
def test_custom_args_check():
    a, s, _ = enc.parse_custom_args("-c:v libx264 -crf 30 -preset ultrafast")
    assert enc.check_custom_args(a, s) is None
    a, s, _ = enc.parse_custom_args("-c:v libx264 -crf banana")
    assert enc.check_custom_args(a, s)


# ---------------------------------------------------------------------------------------------- real encodes
@needs_ffmpeg
def test_h265_10bit_and_mask(out_dir, src):
    e = enc.Encoding(codec="h265", quality=24, preset="ultrafast", pix_fmt="yuv420p10le", h265_tune="grain")
    paths, _ = _encode(out_dir, src, ["greenscreen_mp4", "mask_mp4"], e)
    info = vid.probe(paths["greenscreen_mp4"])
    assert info["codec"] == "hevc" and "10" in info["pix_fmt"] and info["has_audio"] and info["frames"] == N
    m = vid.probe(paths["mask_mp4"])
    assert m["codec"] == "hevc" and m["pix_fmt"] == "yuv420p" and not m["has_audio"]


@needs_ffmpeg
def test_av1_and_no_audio(out_dir, src):
    e = enc.Encoding(codec="av1", quality=40, preset="ultrafast", av1_film_grain=4, audio="none")
    paths, vo = _encode(out_dir, src, ["greenscreen_mp4"], e)
    info = vid.probe(paths["greenscreen_mp4"])
    assert info["codec"] in ("av1", "libdav1d", "libaom-av1", "hevc", "h264") and not info["has_audio"]  # falls back when no libsvtav1
    assert len(list(vid.iter_frames(paths["greenscreen_mp4"]))) == N


@needs_ffmpeg
def test_custom_args_container_and_filter(out_dir, src):
    e = enc.Encoding(custom_args="-c:v libx264 -crf 20 -preset ultrafast -vf hflip", audio="copy")
    paths, _ = _encode(out_dir, src, ["greenscreen_mp4", "mask_mp4"], e)
    g = next(vid.iter_frames(paths["greenscreen_mp4"])).astype(int)
    assert g[:, :10, 1].mean() > 230 and g[:, :10, 0].mean() < 25  # flipped: the transparent side is on the left
    assert vid.probe(paths["greenscreen_mp4"])["audio_codec"] == "aac"
    m = next(vid.iter_frames(paths["mask_mp4"])).astype(int)
    assert m[:, 4:30, 0].mean() > 245  # the mask keeps the codec settings (not flipped)
    e2 = enc.Encoding(custom_args="-c:v prores_ks -profile:v 1")
    paths2, _ = _encode(out_dir, src, ["greenscreen_mp4"], e2, name="pr")
    assert Path(paths2["greenscreen_mp4"]).name == "pr_greenscreen.mov"
    assert vid.probe(paths2["greenscreen_mp4"])["codec"] == "prores"


def test_custom_args_error_raises(out_dir, src):
    with pytest.raises(ValueError, match="Custom FFmpeg"):
        vid.VideoOutputs(out_dir, "x", FPS, (W, H), ["greenscreen_mp4"], encoding=enc.Encoding(custom_args="-i a"))


@needs_ffmpeg
def test_webm_and_prores_options(out_dir, src):
    e = enc.Encoding(webm_quality=36, webm_speed="balanced", prores_profile="4444xq")
    paths, _ = _encode(out_dir, src, ["webm_alpha", "prores4444"], e)
    assert vid.probe(paths["webm_alpha"])["has_alpha"] and vid.probe(paths["prores4444"])["has_alpha"]


def test_pyav_nvenc_falls_back_to_cpu(out_dir, src):
    e = enc.Encoding(codec="hevc_nvenc", quality=24, preset="ultrafast", audio="opus", audio_bitrate="96k")
    paths, vo = _encode(out_dir, src, ["greenscreen_mp4"], e, backend="pyav")
    assert vid.probe(paths["greenscreen_mp4"])["codec"] == "hevc"
    assert any("CPU" in n for n in vo.notes)


NVENC_OK = vid.ffmpeg_path() is not None and enc.probe_args(enc.nvenc_args("h264_nvenc", 19, "yuv420p", "fast"),
                                                            640, 360) is None


@pytest.mark.skipif(not NVENC_OK, reason="NVENC not available here")
def test_nvenc_real_encode(out_dir, src):
    notes = []
    e = enc.Encoding(codec="hevc_nvenc", quality=22, preset="fast", pix_fmt="yuv420p10le")
    paths, vo = _encode(out_dir, src, ["greenscreen_mp4"], e, log_fn=notes.append)
    info = vid.probe(paths["greenscreen_mp4"])
    assert info["codec"] == "hevc" and "10" in info["pix_fmt"] and info["frames"] == N
    assert any("NVIDIA GPU" in n for n in notes)
