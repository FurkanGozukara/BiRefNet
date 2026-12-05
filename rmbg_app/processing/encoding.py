"""Output video encoding options: codec (CPU or NVIDIA NVENC with an automatic CPU fallback), quality, preset,
pixel format (8 / 10-bit, 4:2:0 / 4:4:4), H.265 tune, AV1 film grain, transparent WebM and ProRes settings, audio
codec and custom FFmpeg video arguments.

Adapted from SECourses Premium Upscaler Pro (shared/video_codec_options.py) for the background-removal outputs:
the codec settings apply to the colour MP4 outputs (green screen, cutout on a background image, mask); the
transparent outputs keep the codecs that can hold alpha (VP9 WebM, ProRes 4444) with their own quality options.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


@dataclass(frozen=True)
class Codec:
    label: str
    encoder: str
    q_range: Tuple[int, int]      # (best, worst)
    q_default: int
    pix_formats: Tuple[str, ...]
    note: str


CODECS: Dict[str, Codec] = {
    "h264": Codec("H.264 (CPU, plays everywhere)", "libx264", (0, 51), 18, ("yuv420p", "yuv444p"),
                  "Best compatibility. 4:4:4 needs a player that supports High 4:4:4."),
    "h265": Codec("H.265 / HEVC (CPU, smaller files, 10-bit)", "libx265", (0, 51), 20,
                  ("yuv420p", "yuv420p10le", "yuv444p", "yuv444p10le"),
                  "About half the size of H.264 at the same quality; 10-bit removes banding."),
    "av1": Codec("AV1 (CPU, smallest files)", "libsvtav1", (0, 63), 28, ("yuv420p", "yuv420p10le"),
                 "Best compression; slower to encode, needs a recent player."),
    "h264_nvenc": Codec("H.264 NVENC (NVIDIA GPU, fastest)", "h264_nvenc", (1, 51), 19, ("yuv420p", "yuv444p"),
                        "Encoded on the GPU's video chip, the CPU stays free. Up to 4096 px. Falls back to libx264."),
    "hevc_nvenc": Codec("H.265 NVENC (NVIDIA GPU, 10-bit)", "hevc_nvenc", (1, 51), 19,
                        ("yuv420p", "yuv420p10le", "yuv444p", "yuv444p10le"),
                        "GPU encoding, 10-bit Main10, up to 8192 px. Falls back to libx265."),
    "av1_nvenc": Codec("AV1 NVENC (NVIDIA RTX 40 / 50)", "av1_nvenc", (1, 63), 24, ("yuv420p", "yuv420p10le"),
                       "GPU AV1 on RTX 40 / 50 series and newer. Falls back to libsvtav1."),
}
PIXEL_FORMATS = {
    "yuv420p": "8-bit 4:2:0 (plays everywhere)",
    "yuv420p10le": "10-bit 4:2:0 (no banding)",
    "yuv444p": "8-bit 4:4:4 (full colour detail)",
    "yuv444p10le": "10-bit 4:4:4 (grading)",
}
PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]
SVT_AV1_PRESET = {"veryslow": 2, "slower": 3, "slow": 4, "medium": 6, "fast": 8, "faster": 9, "veryfast": 10,
                  "superfast": 11, "ultrafast": 12}
H265_TUNES = ["none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation"]
WEBM_SPEEDS = {  # VP9 alpha: deadline / cpu-used
    "fast": {"deadline": "realtime", "cpu-used": 8},
    "balanced": {"deadline": "good", "cpu-used": 4},
    "best": {"deadline": "good", "cpu-used": 1},
}
PRORES_PROFILES = {"4444": "4444", "4444xq": "4444xq"}
AUDIO_CHOICES = {
    "auto": "Automatic (Opus in WebM, PCM in MOV, AAC in MP4)",
    "copy": "Copy the original track (no re-encode when the file type allows)",
    "aac": "AAC",
    "opus": "Opus",
    "none": "No audio",
}

NVENC_CPU_FALLBACK = {"h264_nvenc": "h264", "hevc_nvenc": "h265", "av1_nvenc": "av1"}
NVENC_PRESET = {"ultrafast": "p1", "superfast": "p1", "veryfast": "p1", "faster": "p2", "fast": "p3", "medium": "p4",
                "slow": "p5", "slower": "p6", "veryslow": "p7"}
_NVENC_INPUT_PIX = {"yuv420p": "yuv420p", "yuv420p10le": "p010le", "yuv444p": "yuv444p", "yuv444p10le": "yuv444p16le"}
_NVENC_PROFILE = {"h264_nvenc": {"yuv420p": "high", "yuv444p": "high444p"},
                  "hevc_nvenc": {"yuv420p": "main", "yuv420p10le": "main10", "yuv444p": "rext", "yuv444p10le": "rext"}}
_NVENC_MAX_SIDE = {"h264_nvenc": 4096, "hevc_nvenc": 8192, "av1_nvenc": 8192}
NVENC_DISABLE_ENV = "RMBG_DISABLE_NVENC"
_PERMANENT = ("no capable devices", "unknown encoder", "encoder not found", "cannot load", "driver does not support",
              "no nvenc capable", "not supported", "unsupported")
_TRANSIENT_RETRY_S = 120.0
_probe_cache: Dict[tuple, Tuple[Optional[str], float]] = {}
_probe_lock = threading.Lock()


def _ffmpeg() -> Optional[str]:
    env = os.environ.get("RMBG_FFMPEG")
    return env if env and os.path.isfile(env) else shutil.which("ffmpeg")


def codec_key(value: object, default: str = "h264") -> str:
    v = str(value or "").strip().lower()
    aliases = {"libx264": "h264", "x264": "h264", "libx265": "h265", "x265": "h265", "hevc": "h265",
               "libsvtav1": "av1", "nvenc": "h264_nvenc", "h265_nvenc": "hevc_nvenc"}
    v = aliases.get(v, v)
    return v if v in CODECS else default


def pixel_format_for(codec: str, pix: Optional[str]) -> str:
    """The nearest pixel format the codec supports."""
    sup = CODECS[codec_key(codec)].pix_formats
    p = str(pix or "yuv420p").lower()
    if p in sup:
        return p
    if "444" in p:
        for cand in (("yuv444p10le", "yuv444p") if "10" in p else ("yuv444p",)):
            if cand in sup:
                return cand
    if "10" in p and "yuv420p10le" in sup:
        return "yuv420p10le"
    return sup[0]


def clamp_quality(codec: str, q: object) -> int:
    c = CODECS[codec_key(codec)]
    try:
        v = int(round(float(q)))
    except (TypeError, ValueError):
        v = c.q_default
    return max(c.q_range[0], min(c.q_range[1], v))


# ------------------------------------------------------------------------------------------------ NVENC
def nvenc_disabled() -> bool:
    return str(os.environ.get(NVENC_DISABLE_ENV, "")).strip().lower() in {"1", "true", "yes", "on"}


def _clean_error(stderr: str, limit: int = 3) -> str:
    lines, own = [], []
    for raw in (stderr or "").strip().splitlines():
        raw = raw.strip()
        mine = re.match(r"^\[(?:h264|hevc|av1)_nvenc @ [0-9a-fA-Fx]+\]", raw) is not None
        text = re.sub(r"^(\[[^\]]*@ [0-9a-fA-Fx]+\]\s*)+", "", raw)
        if text and text not in lines:
            lines.append(text)
            if mine:
                own.append(text)
    return " | ".join((own or lines)[:limit] if own else lines[-limit:])


def nvenc_args(codec: str, quality: object, pix: str, preset: str, spatial_aq: bool = True) -> List[str]:
    key = codec_key(codec)
    p = pixel_format_for(key, pix)
    args = ["-c:v", key, "-preset", NVENC_PRESET.get(str(preset).lower(), "p4"), "-tune", "hq", "-rc", "vbr",
            "-cq", str(clamp_quality(key, quality)), "-b:v", "0"]
    if spatial_aq:
        args += ["-spatial-aq", "1"]
    prof = _NVENC_PROFILE.get(key, {}).get(p)
    if prof:
        args += ["-profile:v", prof]
    return args + ["-pix_fmt", _NVENC_INPUT_PIX[p]]


def probe_args(args: List[str], width: int, height: int, timeout: float = 45.0) -> Optional[str]:
    """None when FFmpeg encodes three test frames with these arguments at this size here, else the reason."""
    if nvenc_disabled():
        return f"NVENC is turned off ({NVENC_DISABLE_ENV}=1)"
    ff = _ffmpeg()
    if not ff:
        return "ffmpeg not found"
    w, h = max(256, int(width or 1280)), max(144, int(height or 720))
    w, h = w + (w & 1), h + (h & 1)
    key = (ff, tuple(args), w, h, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _probe_lock:
        if key in _probe_cache:
            res, at = _probe_cache[key]
            transient = res is not None and not any(p in res.lower() for p in _PERMANENT)
            if not transient or time.time() - at < _TRANSIENT_RETRY_S:
                return res
        cmd = [ff, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
               f"color=c=gray:s={w}x{h}:r=25,format=rgb24", "-frames:v", "3", *args, "-an", "-f", "null", "-"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW)
            res = None if p.returncode == 0 else (_clean_error(p.stderr) or f"ffmpeg exit code {p.returncode}")
        except subprocess.TimeoutExpired:
            res = "the NVENC test encode did not finish in time"
        except Exception as exc:  # pragma: no cover
            res = str(exc) or exc.__class__.__name__
        _probe_cache[key] = (res, time.time())
        return res


def resolve_nvenc(codec: str, quality: object, pix: str, preset: str, width: int, height: int
                  ) -> Tuple[Optional[List[str]], Optional[str]]:
    key = codec_key(codec)
    if max(int(width or 0), int(height or 0)) > _NVENC_MAX_SIDE[key]:
        lim = _NVENC_MAX_SIDE[key]
        return None, f"{key} encodes up to {lim}x{lim} pixels and this video is {width}x{height}"
    args = nvenc_args(key, quality, pix, preset, True)
    err = probe_args(args, width, height)
    if err is None:
        return args, None
    plain = nvenc_args(key, quality, pix, preset, False)
    if probe_args(plain, width, height) is None:
        return plain, None
    return None, err


def nvenc_status(codec: str, pix: str = "yuv420p", width: int = 1920, height: int = 1080) -> str:
    """One line for the UI: does the selected NVENC codec work on this PC."""
    key = codec_key(codec)
    if key not in NVENC_CPU_FALLBACK:
        return ""
    args, why = resolve_nvenc(key, 19, pix, "medium", width, height)
    if args:
        return f"✅ <b>{CODECS[key].label}</b> works on this PC: video encoding runs on the GPU's video chip."
    cpu = CODECS[NVENC_CPU_FALLBACK[key]].encoder
    return f"⚠ <b>{CODECS[key].label}</b> is not available here ({why}); videos are encoded with {cpu} (CPU) instead."


# ------------------------------------------------------------------------------------------------ CPU / any codec
def video_args(codec: str, quality: object, pix: str, preset: str, h265_tune: str = "none", av1_grain: int = 0,
               width: int = 1920, height: int = 1080, log=None) -> List[str]:
    """FFmpeg video arguments from -c:v on. NVENC codecs are test-encoded first and fall back to the CPU codec."""
    key = codec_key(codec)
    if key in NVENC_CPU_FALLBACK:
        args, why = resolve_nvenc(key, quality, pix, preset, width, height)
        if args:
            if log:
                log(f"[Video encode] NVIDIA GPU: {key} CQ {clamp_quality(key, quality)}, "
                    f"{pixel_format_for(key, pix)}, preset {NVENC_PRESET.get(str(preset).lower(), 'p4')}")
            return args
        cpu = NVENC_CPU_FALLBACK[key]
        if log:
            log(f"[Video encode] {key} (NVIDIA GPU) is not available here: {why}. Using {CODECS[cpu].encoder} (CPU) "
                "with the same quality value.")
        key = cpu
    c = CODECS[key]
    q = clamp_quality(key, quality)
    p = pixel_format_for(key, pix)
    args = ["-c:v", c.encoder, "-crf", str(q)]
    pr = str(preset).lower() if str(preset).lower() in PRESETS else "medium"
    if key == "av1":
        args += ["-preset", str(SVT_AV1_PRESET[pr]),
                 "-svtav1-params", f"film-grain={max(0, min(50, int(av1_grain or 0)))}:film-grain-denoise=0"]
    else:
        args += ["-preset", pr]
    if key == "h265":
        tune = str(h265_tune or "none").lower()
        if tune in H265_TUNES and tune != "none":
            args += ["-tune", tune]
        args += ["-tag:v", "hvc1", "-x265-params", "log-level=error"]
    return args + ["-pix_fmt", p]


def default_pix_args(encoder: str, pix: str) -> List[str]:
    """-pix_fmt for custom arguments that name one of the listed encoders but no pixel format."""
    key = next((k for k, c in CODECS.items() if c.encoder == str(encoder).lower()), None)
    if key is None:
        return []
    p = pixel_format_for(key, pix)
    return ["-pix_fmt", _NVENC_INPUT_PIX[p] if key in NVENC_CPU_FALLBACK else p]


def mask_args(codec: str, preset: str, width: int, height: int, log=None) -> List[str]:
    """Black-and-white matte video: the same codec family, near-lossless, 8-bit 4:2:0."""
    key = codec_key(codec)
    q = {"h264": 12, "h265": 12, "av1": 16, "h264_nvenc": 14, "hevc_nvenc": 14, "av1_nvenc": 18}[key]
    return video_args(key, q, "yuv420p", preset, width=width, height=height, log=log)


def webm_alpha_args(quality: object = 28, speed: str = "fast") -> List[str]:
    q = max(0, min(63, int(round(float(quality if quality is not None else 28)))))
    sp = WEBM_SPEEDS.get(str(speed).lower(), WEBM_SPEEDS["fast"])
    return ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-crf", str(q), "-b:v", "0", "-row-mt", "1",
            "-deadline", sp["deadline"], "-cpu-used", str(sp["cpu-used"]), "-tile-columns", "2", "-auto-alt-ref", "0"]


def prores_args(profile: str = "4444") -> List[str]:
    return ["-c:v", "prores_ks", "-pix_fmt", "yuva444p10le", "-profile:v", PRORES_PROFILES.get(profile, "4444"),
            "-alpha_bits", "16", "-vendor", "apl0"]


def audio_args(choice: str, suffix: str, source_codec: Optional[str] = None, bitrate: str = "") -> Optional[List[str]]:
    """Audio arguments for an output container; None = no audio track."""
    choice = str(choice or "auto").lower()
    suffix = suffix.lower()
    if choice == "none":
        return None
    br = str(bitrate or "").strip()
    if choice == "copy":
        sc = str(source_codec or "").lower()
        fits = {".mp4": {"aac", "mp3", "alac", "opus", "ac3", "eac3", "flac"}, ".mov": {"aac", "pcm_s16le", "pcm_s24le",
                "alac", "mp3", "ac3"}, ".webm": {"opus", "vorbis"}, ".mkv": None}.get(suffix, set())
        if fits is None or sc in fits:
            return ["-c:a", "copy"]
        choice = "auto"  # this container cannot hold the original codec
    if choice == "auto":
        choice = {".webm": "opus", ".mov": "pcm"}.get(suffix, "aac")
    if choice == "opus" and suffix == ".mov":
        choice = "aac"
    if choice == "aac" and suffix == ".webm":
        choice = "opus"
    if choice == "pcm":
        return ["-c:a", "pcm_s16le"]
    if choice == "opus":
        return ["-c:a", "libopus", "-b:a", br or "160k"]
    return ["-c:a", "aac", "-b:a", br or "192k"]


# ------------------------------------------------------------------------------------------------ custom arguments
CUSTOM_MAX_CHARS = 2000
_REFUSED = {
    "-i": "the app gives the input", "-y": "the app names its own files", "-n": "the app names its own files",
    "-map": "the app maps video and audio", "-filter_complex": "use -vf for filters", "-lavfi": "use -vf for filters",
    "-ss": "use Start / End on the Video tab", "-sseof": "use Start / End on the Video tab",
    "-t": "use Start / End on the Video tab", "-to": "use Start / End on the Video tab",
    "-frames": "it would drop frames", "-frames:v": "it would drop frames", "-vframes": "it would drop frames",
    "-r": "the frame rate follows the source", "-r:v": "the frame rate follows the source",
    "-an": "audio follows the Audio setting", "-c:a": "audio follows the Audio setting",
    "-acodec": "audio follows the Audio setting", "-codec:a": "audio follows the Audio setting",
    "-b:a": "audio follows the Audio setting", "-c": "write -c:v", "-codec": "write -c:v",
}
_CODEC_OPTS = ("-c:v", "-vcodec", "-codec:v")
_VALUE_FREE = {"-shortest", "-bitexact", "-autoscale", "-noautoscale"}
_MOV = {"prores", "prores_ks", "prores_aw", "dnxhd", "cfhd", "qtrle", "hap", "mjpeg", "png", "v210", "r210"}
_MKV = {"ffv1", "utvideo", "huffyuv", "ffvhuff", "magicyuv", "rawvideo", "libvpx", "vp8", "libtheora"}
_FORMAT_SUFFIX = {"mov": ".mov", "mp4": ".mp4", "matroska": ".mkv", "mkv": ".mkv"}


def parse_custom_args(text: object, default_codec: str = "h264") -> Tuple[List[str], str, Optional[str]]:
    """(FFmpeg video arguments, file suffix, error) for the custom video arguments; ([], '', None) when empty."""
    norm = " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())[:CUSTOM_MAX_CHARS]
    if not norm:
        return [], "", None
    try:
        toks = shlex.split(norm, posix=True)
    except ValueError as exc:
        return [], "", f"could not read the arguments ({exc}); check the quotes"
    args: List[str] = []
    forced = ""
    i = 0
    while i < len(toks):
        tok = toks[i]
        if not tok.startswith("-") or len(tok) < 2:
            return [], "", (f"'{tok}' is not an option. Write options with their values, for example "
                            "-c:v libx265 -crf 12 -pix_fmt yuv444p10le (no file names)")
        low = tok.lower()
        if low in _REFUSED:
            return [], "", f"{tok} cannot be used here: {_REFUSED[low]}"
        if low in _VALUE_FREE:
            args.append(tok)
            i += 1
            continue
        if i + 1 >= len(toks):
            return [], "", f"{tok} needs a value"
        val = toks[i + 1]
        if val.startswith("-") and not val[1:2].isdigit():
            return [], "", f"{tok} needs a value (found {val})"
        if low == "-f":
            if val.lower() not in _FORMAT_SUFFIX:
                return [], "", f"-f {val} is not supported here; use mov, mp4 or matroska"
            forced = _FORMAT_SUFFIX[val.lower()]
            i += 2
            continue
        args += [tok, val]
        i += 2
    if not any(t.lower() in _CODEC_OPTS for t in args[::2]):
        args = ["-c:v", CODECS[codec_key(default_codec)].encoder] + args
    enc = next((args[j + 1].lower() for j in range(len(args) - 1) if args[j].lower() in _CODEC_OPTS), "")
    suffix = forced or (".mov" if enc in _MOV else ".mkv" if enc in _MKV else ".mp4")
    return args, suffix, None


def check_custom_args(args: List[str], suffix: str, timeout: float = 60.0) -> Optional[str]:
    """Encode a few test frames with the custom arguments: None when FFmpeg accepts them, else its error."""
    ff = _ffmpeg()
    if not ff:
        return "ffmpeg not found"
    tmp = tempfile.mkdtemp(prefix="rmbg_custom_args_")
    out = os.path.join(tmp, f"check{suffix or '.mp4'}")
    cmd = [ff, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=256x144:r=24:d=0.25,format=rgb24", *args, "-an",
           out]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW)
        if p.returncode != 0 or not os.path.isfile(out) or os.path.getsize(out) <= 0:
            lines = []
            for raw in (p.stderr or "").strip().splitlines():
                t = re.sub(r"^\[[^\]]*@ [0-9a-fA-Fx]+\]\s*", "", raw.strip())
                if t and tmp not in t and t not in lines:
                    lines.append(t)
            return " | ".join(lines[-4:]) or f"ffmpeg exit code {p.returncode}"
        return None
    except subprocess.TimeoutExpired:
        return "the test encode did not finish in time"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ settings bundle
@dataclass
class Encoding:
    """Everything VideoOutputs needs; built from AppSettings by ``from_settings``."""
    codec: str = "h264"
    quality: int = 18
    preset: str = "fast"
    pix_fmt: str = "yuv420p"
    h265_tune: str = "none"
    av1_film_grain: int = 0
    webm_quality: int = 28
    webm_speed: str = "fast"
    prores_profile: str = "4444"
    audio: str = "auto"
    audio_bitrate: str = ""
    custom_args: str = ""

    @classmethod
    def from_settings(cls, s) -> "Encoding":
        g = lambda k, d: getattr(s, k, d)  # noqa: E731
        return cls(codec=codec_key(g("video_codec", "h264")), quality=int(g("video_quality", 18)),
                   preset=str(g("video_preset", "fast")), pix_fmt=str(g("video_pix_fmt", "yuv420p")),
                   h265_tune=str(g("h265_tune", "none")), av1_film_grain=int(g("av1_film_grain", 0)),
                   webm_quality=int(g("webm_quality", 28)), webm_speed=str(g("webm_speed", "fast")),
                   prores_profile=str(g("prores_profile", "4444")), audio=str(g("audio_codec", "auto")),
                   audio_bitrate=str(g("audio_bitrate", "")), custom_args=str(g("video_custom_args", "")))
