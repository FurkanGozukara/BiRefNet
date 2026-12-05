"""Video reading and writing for background removal.

Back end (chosen 2026-12-05 after testing on this PC: FFmpeg n9.0.1 on PATH, PyAV 19.0.2 wheels):

* Reading uses PyAV in-process: frame-accurate indices, display-rotation handling, no extra process, and
  VP9 alpha decoding through the ``libvpx-vp9`` decoder (FFmpeg's native vp9 decoder drops alpha).
* Writing uses the system FFmpeg through stdin pipes when ``ffmpeg`` is found (``RMBG_FFMPEG`` env var or
  PATH): each encoder runs as its own process at BelowNormal priority without a window (Windows) or with
  nice 10 (Linux), can be killed on cancel without touching the GPU worker, runs in parallel with
  inference, and muxes (trimmed) source audio in the same step. Without FFmpeg it falls back to PyAV's
  bundled encoders (libvpx-vp9, prores_ks, libx264, libx265), which run in-process.
* Every RGB -> YUV conversion is tagged BT.709 (limited range) so players show the colours unchanged.
  4:2:0 outputs (WebM, MP4) with odd frame sizes are padded by one edge pixel to even sizes.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from . import postprocess as pp

try:
    import av
except Exception:  # pragma: no cover
    av = None

log = logging.getLogger(__name__)

KINDS = ("webm_alpha", "prores4444", "greenscreen_mp4", "mask_mp4", "cutout_mp4_on_bg_image", "png_sequence")
_SUFFIX = {
    "webm_alpha": "_alpha.webm",
    "prores4444": "_prores4444.mov",
    "greenscreen_mp4": "_greenscreen.mp4",
    "mask_mp4": "_mask.mp4",
    "cutout_mp4_on_bg_image": "_on_bg.mp4",
    "png_sequence": "_png",
}
_HAS_ALPHA = {"webm_alpha", "prores4444", "png_sequence"}
_EVEN = {"webm_alpha", "greenscreen_mp4", "mask_mp4", "cutout_mp4_on_bg_image"}
_AUDIO = {"webm_alpha", "prores4444", "greenscreen_mp4", "cutout_mp4_on_bg_image"}  # mattes carry no audio

_BELOW_NORMAL = 0x00004000
_NO_WINDOW = 0x08000000


# ----------------------------------------------------------------------------------------------------------
# FFmpeg discovery
# ----------------------------------------------------------------------------------------------------------
_FFMPEG_CACHE: dict[str, Any] = {}


def ffmpeg_path() -> str | None:
    if "path" not in _FFMPEG_CACHE:
        env = os.environ.get("RMBG_FFMPEG")
        _FFMPEG_CACHE["path"] = env if env and Path(env).is_file() else shutil.which("ffmpeg")
    return _FFMPEG_CACHE["path"]


def _popen_kwargs(low_priority: bool = True) -> dict:
    if sys.platform == "win32":
        flags = _NO_WINDOW | (_BELOW_NORMAL if low_priority else 0)
        return {"creationflags": flags}
    if low_priority:
        return {"preexec_fn": lambda: os.nice(10)}
    return {}


def ffmpeg_encoders() -> set[str]:
    if "encoders" not in _FFMPEG_CACHE:
        names: set[str] = set()
        exe = ffmpeg_path()
        if exe:
            try:
                out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True,
                                     timeout=20, **_popen_kwargs(False)).stdout
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
                        names.add(parts[1])
            except Exception as e:  # pragma: no cover
                log.warning("ffmpeg -encoders failed: %s", e)
        _FFMPEG_CACHE["encoders"] = names
    return _FFMPEG_CACHE["encoders"]


def _require_av():
    if av is None:
        raise RuntimeError("PyAV (the 'av' package) is required for video input")


# ----------------------------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------------------------
def _rate(stream) -> Fraction | None:
    for r in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if r:
            return Fraction(r)
    return None


def probe(path: str | os.PathLike) -> dict:
    """fps, frames, width, height (display size, rotation applied), duration, has_audio, codec, plus
    fps_rational, rotation, pix_fmt, has_alpha, audio_codec."""
    _require_av()
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError(f"No video stream in {path}")
        vs = c.streams.video[0]
        rate = _rate(vs)
        fps = float(rate) if rate else 0.0
        if vs.duration and vs.time_base:
            duration = float(vs.duration * vs.time_base)
        elif c.duration:
            duration = c.duration / 1_000_000
        else:
            duration = 0.0
        frames = int(vs.frames or 0) or (int(round(duration * fps)) if fps else 0)
        cc = vs.codec_context
        w, h = int(cc.width), int(cc.height)
        rotation = 0
        try:
            fr = next(c.decode(vs))
            rotation = int(round(getattr(fr, "rotation", 0) or 0)) % 360
            w, h = fr.width, fr.height
        except (StopIteration, av.FFmpegError):
            pass
        if rotation in (90, 270):
            w, h = h, w
        pix = cc.pix_fmt or ""
        has_alpha = str(vs.metadata.get("alpha_mode", vs.metadata.get("ALPHA_MODE", ""))) == "1" or \
            any(t in pix for t in ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya"))
        audio = c.streams.audio[0] if c.streams.audio else None
        return {
            "fps": fps,
            "fps_rational": f"{rate.numerator}/{rate.denominator}" if rate else "0/1",
            "frames": frames,
            "width": w,
            "height": h,
            "duration": duration,
            "has_audio": audio is not None,
            "audio_codec": audio.codec_context.name if audio is not None else None,
            "codec": cc.name,
            "pix_fmt": pix,
            "rotation": rotation,
            "has_alpha": bool(has_alpha),
        }


def _rotate(arr: np.ndarray, rotation: float) -> np.ndarray:
    k = int(round((rotation or 0) / 90.0)) % 4
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


def iter_frames(path: str | os.PathLike, start: int = 0, end: int | None = None, step: int = 1,
                rgba: bool = False, autorotate: bool = True) -> Iterator[np.ndarray]:
    """Yield frames ``start, start+step, ...`` (indices, ``end`` exclusive) as uint8 RGB (H, W, 3), or RGBA
    (H, W, 4) with ``rgba=True`` (alpha from VP9-alpha WebM, ProRes 4444, PNG/QTRLE... or 255)."""
    _require_av()
    step = max(1, int(step))
    start = max(0, int(start))
    fmt = "rgba" if rgba else "rgb24"
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        rate = _rate(vs) or Fraction(25)
        tb = vs.time_base or Fraction(1, 1000)
        t0 = vs.start_time or 0
        custom = None
        if rgba and vs.codec_context.name == "vp9" and str(vs.metadata.get("alpha_mode", "")) == "1":
            custom = av.CodecContext.create("libvpx-vp9", "r")

        def frames():
            if custom is None:
                yield from c.decode(vs)
            else:
                for pkt in c.demux(vs):
                    if pkt.size:
                        yield from custom.decode(pkt)
                yield from custom.decode(None)

        if start > 0:
            target = t0 + int((start - 0.5) / rate / tb)
            try:
                c.seek(max(t0, target), stream=vs, backward=True, any_frame=False)
            except av.FFmpegError:
                c.seek(0)
        idx = None
        for fr in frames():
            if idx is None:
                idx = int(round(float((fr.pts - t0) * tb * rate))) if (fr.pts is not None and start > 0) else 0
            else:
                idx += 1
            if idx < start:
                continue
            if end is not None and idx >= end:
                break
            if (idx - start) % step:
                continue
            arr = fr.to_ndarray(format=fmt)
            if autorotate:
                arr = _rotate(arr, getattr(fr, "rotation", 0))
            yield arr


def alpha_stats(path: str | os.PathLike, max_frames: int = 30) -> dict:
    """Decode a written file with alpha and summarise the alpha plane (to verify real transparency)."""
    mins, maxs, means, stds, n = [], [], [], [], 0
    for fr in iter_frames(path, rgba=True):
        a = fr[..., 3]
        mins.append(int(a.min()))
        maxs.append(int(a.max()))
        means.append(float(a.mean()))
        stds.append(float(a.std()))
        n += 1
        if n >= max_frames:
            break
    if not n:
        return {"frames": 0}
    return {"frames": n, "min": min(mins), "max": max(maxs), "mean": float(np.mean(means)),
            "std": float(np.mean(stds)), "flat": max(maxs) - min(mins) < 2}


# ----------------------------------------------------------------------------------------------------------
# sinks
# ----------------------------------------------------------------------------------------------------------
class _ThreadedSink:
    """Frames are consumed in a worker thread behind a bounded queue (back-pressure on the producer)."""

    def __init__(self, path: Path, queue_size: int = 8):
        self.path = path
        self.error: BaseException | None = None
        self._q: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._t = threading.Thread(target=self._run, daemon=True, name=f"sink-{path.name}")
        self._closed = False

    def start(self):
        self._t.start()

    def _run(self):
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                if self.error is None:
                    self._consume(item)
        except BaseException as e:  # keep draining so the producer never blocks
            self.error = e
            while self._q.get() is not None:
                pass
        finally:
            try:
                self._finish()
            except BaseException as e:
                self.error = self.error or e

    def _consume(self, item):  # pragma: no cover - abstract
        raise NotImplementedError

    def _finish(self):
        pass

    def put(self, item):
        if self.error is not None:
            raise RuntimeError(f"{self.path.name}: encoder failed: {self.error}") from self.error
        self._q.put(item)

    def close(self) -> str:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._t.join()
        if self.error is not None:
            raise RuntimeError(f"{self.path.name}: encoder failed: {self.error}") from self.error
        return str(self.path)

    def abort(self):
        self.close_quietly()

    def close_quietly(self):
        try:
            self.close()
        except Exception:
            pass


class _FFmpegSink(_ThreadedSink):
    def __init__(self, cmd: list[str], path: Path, queue_size: int = 8):
        super().__init__(path, queue_size)
        self.cmd = cmd
        self._log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log,
                                     **_popen_kwargs(True))
        self.start()

    def _consume(self, item):
        try:
            self.proc.stdin.write(memoryview(item).cast("B"))
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"ffmpeg stopped: {self._log_tail()}") from e

    def _log_tail(self) -> str:
        try:
            self._log.seek(0)
            return self._log.read().decode("utf-8", "replace")[-1500:].strip()
        except Exception:
            return ""

    def _finish(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        if rc != 0 and self.error is None:
            self.error = RuntimeError(f"ffmpeg exit {rc}: {self._log_tail()}")
        self._log.close()

    def abort(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        self.close_quietly()


def _audio_codec_for(container_ext: str) -> str:
    return {".webm": "libopus", ".mov": "pcm_s16le"}.get(container_ext, "aac")


class _PyAVSink(_ThreadedSink):
    """In-process fallback encoder (PyAV wheels bundle libvpx-vp9, prores_ks, libx264, libx265)."""

    def __init__(self, path: Path, codec: str, pix_fmt: str, in_fmt: str, size: tuple[int, int], fps: Fraction,
                 options: dict, audio_from: str | None, audio_start: float, audio_duration: float | None,
                 queue_size: int = 8):
        super().__init__(path, queue_size)
        self.in_fmt, self.size, self.fps = in_fmt, size, fps
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream(codec, rate=fps)
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = pix_fmt
        self.stream.options = {k: str(v) for k, v in options.items()}
        if pix_fmt.startswith("yuv"):
            try:
                self.stream.codec_context.colorspace = 1          # BT.709
                self.stream.codec_context.color_primaries = 1
                self.stream.codec_context.color_trc = 1
                self.stream.codec_context.color_range = 1         # limited (tv)
            except Exception:
                pass
        self.pix_fmt = pix_fmt
        self.audio_in = None
        self.audio_out = None
        self.audio_start, self.audio_duration = audio_start, audio_duration
        if audio_from:
            try:
                self.audio_in = av.open(str(audio_from))
                if self.audio_in.streams.audio:
                    ain = self.audio_in.streams.audio[0]
                    acodec = _audio_codec_for(path.suffix.lower())
                    rate = 48000 if acodec == "libopus" else (ain.codec_context.sample_rate or 48000)
                    layout = "stereo" if (ain.codec_context.channels or 2) >= 2 else "mono"
                    self.audio_out = self.container.add_stream(acodec, rate=rate, layout=layout)
                else:
                    self.audio_in.close()
                    self.audio_in = None
            except Exception as e:
                log.warning("audio passthrough skipped: %s", e)
                self.audio_in = None
        self.frames = 0
        self.start()

    def _consume(self, item):
        frame = av.VideoFrame.from_ndarray(item, format=self.in_fmt)
        if self.pix_fmt.startswith("yuv"):
            try:
                frame = frame.reformat(format=self.pix_fmt, dst_colorspace="itu709", dst_color_range="mpeg")
            except Exception:
                frame = frame.reformat(format=self.pix_fmt)
        frame.pts = self.frames
        frame.time_base = 1 / self.fps
        self.frames += 1
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)

    def _mux_audio(self):
        ain = self.audio_in.streams.audio[0]
        out = self.audio_out
        cc = out.codec_context
        resampler = av.AudioResampler(format=cc.format.name, layout=cc.layout.name, rate=cc.sample_rate)
        start = float(self.audio_start or 0.0)
        dur = self.audio_duration if self.audio_duration is not None else self.frames / float(self.fps)
        end = start + dur
        if start > 0:
            try:
                self.audio_in.seek(int(start * 1_000_000), backward=True)
            except Exception:
                pass
        written = 0
        limit = int(round(dur * cc.sample_rate))
        for f in self.audio_in.decode(ain):
            if f.pts is None or f.time_base is None:
                continue
            t = float(f.pts * f.time_base)
            if t + f.samples / float(f.sample_rate) <= start:
                continue
            if t >= end or written >= limit:
                break
            for rf in resampler.resample(f):
                rf.pts = written
                rf.time_base = Fraction(1, cc.sample_rate)
                written += rf.samples
                for pkt in out.encode(rf):
                    self.container.mux(pkt)
        for pkt in out.encode(None):
            self.container.mux(pkt)

    def _finish(self):
        try:
            if self.error is None:
                for pkt in self.stream.encode(None):
                    self.container.mux(pkt)
                if self.audio_out is not None:
                    try:
                        self._mux_audio()
                    except Exception as e:
                        log.warning("audio passthrough failed: %s", e)
        finally:
            self.container.close()
            if self.audio_in is not None:
                self.audio_in.close()


class _PngSequenceSink(_ThreadedSink):
    def __init__(self, folder: Path, name: str, queue_size: int = 8, workers: int = 2):
        super().__init__(folder, queue_size)
        folder.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.n = 0
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="png")
        self.futures: list = []
        self.start()

    def _consume(self, item):
        path = self.path / f"{self.name}_{self.n:06d}.png"
        self.n += 1
        bgra = cv2.cvtColor(item, cv2.COLOR_RGBA2BGRA)
        self.futures.append(self.pool.submit(self._write, str(path), bgra))
        pending = []
        for f in self.futures:
            if f.done():
                f.result()  # surfaces write errors
            else:
                pending.append(f)
        while len(pending) > 8:  # bound memory: wait for the oldest write
            pending.pop(0).result()
        self.futures = pending

    @staticmethod
    def _write(path, bgra):
        if not cv2.imwrite(path, bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"could not write {path}")

    def _finish(self):
        self.pool.shutdown(wait=True)
        for f in self.futures:
            f.result()


# ----------------------------------------------------------------------------------------------------------
# the writer the pipeline uses
# ----------------------------------------------------------------------------------------------------------
def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = (path.name, "") if path.suffix == "" or path.name.endswith("_png") else (path.stem, path.suffix)
    n = 1
    while True:
        cand = path.with_name(f"{stem}_{n:04d}{suffix}")
        if not cand.exists():
            return cand
        n += 1


class VideoOutputs:
    """Write any of KINDS frame by frame: ``.write(rgb, alpha)`` then ``.close() -> {kind: path}``.

    rgb: uint8 (H, W, 3) at ``size`` (W, H); alpha: float32 [0, 1] or uint8 (H, W).
    bg_color: green-screen colour; bg_image: picture behind ``cutout_mp4_on_bg_image`` (cover-resized).
    audio_from: source video whose first audio stream is muxed into WebM (Opus), MOV (PCM) and the colour
    MP4s (AAC), trimmed to [audio_start, audio_start + video length].
    codec: 'h264' | 'h265' for the MP4 kinds. crf: dict per kind to override quality.
    refine_foreground: decontaminate edge colours per frame (postprocess.refine_foreground) for the
    composited and alpha kinds. backend: 'auto' (FFmpeg when found, else PyAV) | 'ffmpeg' | 'pyav'.
    """

    def __init__(self, out_dir: str | os.PathLike, name: str, fps: float | Fraction | str, size: tuple[int, int],
                 kinds: list[str] | tuple[str, ...], bg_color: Any = "#00FF00", audio_from: str | None = None, *,
                 bg_image: Any = None, audio_start: float = 0.0, audio_duration: float | None = None,
                 codec: str = "h264", crf: dict | None = None, backend: str = "auto",
                 refine_foreground: bool = False, refine_radius: int = 90, device: Any = None,
                 overwrite: bool = False, queue_size: int = 8):
        kinds = list(dict.fromkeys(kinds))
        bad = [k for k in kinds if k not in KINDS]
        if bad or not kinds:
            raise ValueError(f"Unknown or empty video kinds {bad}; choose from {KINDS}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.name = pp.safe_component(name, "video")
        self.fps = Fraction(str(fps)) if isinstance(fps, str) else Fraction(fps).limit_denominator(1_000_000)
        if self.fps <= 0:
            raise ValueError("fps must be > 0")
        self.size = (int(size[0]), int(size[1]))
        self.kinds = kinds
        self.bg_color = pp.parse_color(bg_color, (0, 255, 0))
        self.codec = codec.lower()
        self.crf = crf or {}
        self.refine = refine_foreground
        self.refine_radius = refine_radius
        self.device = device
        self.frames = 0
        self.audio_from = str(audio_from) if audio_from else None
        if self.audio_from:
            try:
                if not probe(self.audio_from)["has_audio"]:
                    self.audio_from = None
            except Exception:
                self.audio_from = None
        self.audio_start, self.audio_duration = float(audio_start or 0.0), audio_duration
        w, h = self.size
        self.even_size = (w + (w & 1), h + (h & 1))
        self._bg_img = None
        if "cutout_mp4_on_bg_image" in kinds:
            if bg_image is None:
                raise ValueError("cutout_mp4_on_bg_image needs bg_image")
            src = bg_image if isinstance(bg_image, np.ndarray) else pp.load_image(bg_image)[0]
            self._bg_img = pp._cover_resize(pp.as_rgb_uint8(src), w, h).astype(np.uint16)
        exe = ffmpeg_path()
        if backend == "ffmpeg" and not exe:
            raise RuntimeError("backend='ffmpeg' but ffmpeg was not found (set RMBG_FFMPEG or add it to PATH)")
        self.backend = "ffmpeg" if (backend in ("auto", "ffmpeg") and exe) else "pyav"
        if self.backend == "pyav":
            _require_av()
        self.paths: dict[str, Path] = {}
        self.sinks: dict[str, _ThreadedSink] = {}
        try:
            for k in kinds:
                p = self.out_dir / f"{self.name}{_SUFFIX[k]}"
                p = p if overwrite else _unique(p)
                self.paths[k] = p
                self.sinks[k] = self._make_sink(k, p, queue_size, overwrite)
        except Exception:
            self.abort()
            raise

    # encoders --------------------------------------------------------------------------------------------
    def _spec(self, kind: str) -> dict:
        """codec, output pix_fmt, input pix_fmt, encoder options (FFmpeg names), audio codec."""
        h265 = self.codec in ("h265", "hevc", "x265")
        crf_mp4 = str(self.crf.get(kind, 20 if h265 else 18))
        if kind == "webm_alpha":
            return {"codec": "libvpx-vp9", "pix": "yuva420p", "in": "rgba",
                    "opts": {"crf": self.crf.get(kind, 28), "b:v": 0, "row-mt": 1, "deadline": "realtime",
                             "cpu-used": 8, "tile-columns": 2, "auto-alt-ref": 0}}  # 3.2x faster than good/4
        if kind == "prores4444":
            return {"codec": "prores_ks", "pix": "yuva444p10le", "in": "rgba",
                    "opts": {"profile:v": 4444, "alpha_bits": 16, "vendor": "apl0"}}
        enc = "libx265" if h265 else "libx264"
        opts = {"crf": crf_mp4, "preset": "medium" if h265 else "fast"}
        if h265:
            opts["tag:v"] = "hvc1"
        if kind == "mask_mp4":
            opts["crf"] = str(self.crf.get(kind, 12))
            return {"codec": enc, "pix": "yuv420p", "in": "gray", "opts": opts}
        return {"codec": enc, "pix": "yuv420p", "in": "rgb24", "opts": opts}

    def _make_sink(self, kind: str, path: Path, queue_size: int, overwrite: bool) -> _ThreadedSink:
        if kind == "png_sequence":
            return _PngSequenceSink(path, self.name, queue_size)
        spec = self._spec(kind)
        size = self.even_size if kind in _EVEN else self.size
        audio = self.audio_from if kind in _AUDIO else None
        if self.backend == "pyav":
            opts = {k.split(":")[0]: v for k, v in spec["opts"].items() if k != "tag:v"}
            if spec["codec"] == "prores_ks":
                opts = {"profile": "4444", "alpha_bits": "16", "vendor": "apl0"}
            if spec["codec"] == "libvpx-vp9":
                opts["b"] = opts.pop("b", "0")
            return _PyAVSink(path, spec["codec"], spec["pix"], spec["in"], size, self.fps, opts, audio,
                             self.audio_start, self.audio_duration, queue_size)
        exe = ffmpeg_path()
        cmd = [exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-y" if overwrite else "-n",
               "-f", "rawvideo", "-pix_fmt", spec["in"], "-s", f"{size[0]}x{size[1]}",
               "-framerate", f"{self.fps.numerator}/{self.fps.denominator}", "-i", "pipe:0"]
        if audio:
            if self.audio_start > 0:
                cmd += ["-ss", f"{self.audio_start:.6f}"]
            if self.audio_duration is not None:
                cmd += ["-t", f"{float(self.audio_duration):.6f}"]
            cmd += ["-i", audio]
        cmd += ["-map", "0:v:0"]
        if audio:
            cmd += ["-map", "1:a:0?"]
        if spec["in"] != "gray":
            cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv"]
        cmd += ["-c:v", spec["codec"], "-pix_fmt", spec["pix"]]
        for k, v in spec["opts"].items():
            cmd += [f"-{k}", str(v)]
        cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
        if audio:
            acodec = _audio_codec_for(path.suffix.lower())
            cmd += ["-c:a", acodec]
            if acodec == "libopus":
                cmd += ["-b:a", "160k"]
            elif acodec == "aac":
                cmd += ["-b:a", "192k"]
            # pad the audio with silence so the video always decides the length: a shorter audio track
            # must not end the encode (and break the pipe), a longer one is cut at the last frame
            cmd += ["-af", "apad", "-shortest"]
        if path.suffix.lower() in (".mp4", ".mov"):
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(path))
        return _FFmpegSink(cmd, path, queue_size)

    # frames ----------------------------------------------------------------------------------------------
    def _pad_even(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape[:2]
        if (w, h) == self.even_size:
            return arr
        pw, ph = self.even_size[0] - w, self.even_size[1] - h
        widths = ((0, ph), (0, pw)) + (((0, 0),) if arr.ndim == 3 else ())
        return np.pad(arr, widths, mode="edge")

    def _write_torch(self, rgb: Any, alpha: Any) -> bool:
        """GPU path: colour cleanup, RGBA assembly and composites in torch, one copy back per output."""
        if torch is None or not torch.cuda.is_available() or str(self.device) in ("cpu", "numpy"):
            return False
        dev = torch.device("cuda")
        rgb_t = (rgb if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(pp.as_rgb_uint8(rgb))))
        rgb_t = rgb_t.to(dev, non_blocking=True)
        if rgb_t.ndim != 3 or rgb_t.shape[-1] != 3:
            return False
        h, w = rgb_t.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"frame size {w}x{h} differs from the writer size {self.size[0]}x{self.size[1]}")
        a_t = alpha if torch.is_tensor(alpha) else torch.from_numpy(np.ascontiguousarray(pp.as_alpha_float(alpha, (h, w))))
        a_t = a_t.to(dev, non_blocking=True).float()
        if a_t.dtype == torch.uint8:
            a_t = a_t / 255.0
        a_t = a_t.clamp(0, 1)
        fg = pp.refine_foreground(rgb_t, a_t, self.refine_radius, "cuda") if self.refine else rgb_t.float() / 255.0
        fg8 = (fg.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)
        a8 = (a_t * 255.0 + 0.5).to(torch.uint8)
        a3 = a_t[..., None]
        rgba_np = None
        for k, sink in self.sinks.items():
            if k in _HAS_ALPHA:
                if rgba_np is None:
                    rgba_np = torch.cat([fg8, a8[..., None]], dim=-1).cpu().numpy()
                frame = rgba_np
            elif k == "mask_mp4":
                frame = a8.cpu().numpy()
            else:
                if k == "greenscreen_mp4":
                    bg = torch.tensor(self.bg_color, device=dev, dtype=torch.float32).view(1, 1, 3) / 255.0
                else:
                    bg = getattr(self, "_bg_img_t", None)
                    if bg is None:
                        bg = torch.from_numpy(np.ascontiguousarray(self._bg_img)).to(dev).float() / 255.0
                        self._bg_img_t = bg
                comp = fg.clamp(0, 1) * a3 + bg * (1.0 - a3)
                frame = (comp * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
            if k in _EVEN:
                frame = self._pad_even(frame)
            sink.put(np.ascontiguousarray(frame))
        self.frames += 1
        return True

    def write(self, rgb: Any, alpha: Any):
        try:
            if self._write_torch(rgb, alpha):
                return
        except ValueError:
            raise
        except Exception:  # pragma: no cover - fall back to the CPU path below
            pass
        rgb = pp.as_rgb_uint8(rgb)
        h, w = rgb.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"frame size {w}x{h} differs from the writer size {self.size[0]}x{self.size[1]}")
        a_f = pp.as_alpha_float(alpha, (h, w))
        a8 = (a_f * 255.0 + 0.5).astype(np.uint8)
        fg = pp.refine_foreground(rgb, a_f, self.refine_radius, self.device) if self.refine else rgb
        rgba = None
        a16 = None
        for k, sink in self.sinks.items():
            if k in _HAS_ALPHA:
                if rgba is None:
                    rgba = np.dstack([fg, a8])
                frame = rgba
            elif k == "mask_mp4":
                frame = a8
            else:
                if a16 is None:
                    a16 = a8.astype(np.uint16)[:, :, None]
                if k == "greenscreen_mp4":
                    bg = np.asarray(self.bg_color, np.uint16)
                else:
                    bg = self._bg_img
                frame = ((fg.astype(np.uint16) * a16 + bg * (255 - a16) + 127) // 255).astype(np.uint8)
            if k in _EVEN:
                frame = self._pad_even(frame)
            sink.put(np.ascontiguousarray(frame))
        self.frames += 1

    def close(self) -> dict[str, str]:
        out, errors = {}, []
        for k, sink in self.sinks.items():
            try:
                out[k] = sink.close()
            except Exception as e:
                errors.append(f"{k}: {e}")
        if errors:
            raise RuntimeError("Video encoding failed: " + " | ".join(errors))
        return out

    def abort(self):
        """Stop every encoder now (cancel / force stop). Partial files stay on disk."""
        for sink in getattr(self, "sinks", {}).values():
            sink.abort()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


# ----------------------------------------------------------------------------------------------------------
# temporal smoothing
# ----------------------------------------------------------------------------------------------------------
class TemporalSmoother:
    """Matte flicker reduction: per-pixel EMA whose weight drops where the frame moves.

    out_t = w * out_{t-1} + (1 - w) * alpha_t, with w = strength * clip(1 - motion / motion_threshold, 0, 1)
    and motion = max(|alpha_t - out_{t-1}|, |luma_t - luma_{t-1}|) box-blurred over ``blur_px``. Static,
    flickering edges are smoothed; moving edges follow the new matte at once (no ghosting).
    Works on numpy arrays or torch tensors (kept on their device). Call ``reset()`` at a scene cut.
    """

    def __init__(self, strength: float = 0.5, motion_threshold: float = 0.08, blur_px: int = 5):
        self.strength = float(min(0.95, max(0.0, strength)))
        self.motion_threshold = max(1e-4, float(motion_threshold))
        self.blur_px = max(1, int(blur_px))
        self.reset()

    def reset(self):
        self._prev = None
        self._prev_luma = None

    def __call__(self, alpha: Any, rgb: Any = None) -> Any:
        """Smooth one matte; returns float32 (numpy) or a float tensor on the input's device."""
        is_t = pp._is_tensor(alpha)
        ops = pp._ops(str(alpha.device) if is_t else "cpu")
        tens = ops is not pp._NP_OPS
        a = ops.alpha(alpha)

        def ret(x):
            if is_t:
                return x
            return np.ascontiguousarray(ops.numpy(x), dtype=np.float32)

        luma = None
        if rgb is not None:
            r = ops.rgb(rgb)
            luma = r[..., 0] * 0.299 + r[..., 1] * 0.587 + r[..., 2] * 0.114
        if self.strength <= 0 or self._prev is None or tuple(self._prev.shape) != tuple(a.shape):
            self._prev, self._prev_luma = a, luma
            return ret(a)
        motion = abs(a - self._prev)
        if luma is not None and self._prev_luma is not None and tuple(self._prev_luma.shape) == tuple(luma.shape):
            dl = abs(luma - self._prev_luma)
            motion = pp.torch.maximum(motion, dl) if tens else np.maximum(motion, dl)
        motion = ops.box(motion, self.blur_px)
        w = ops.clip(1.0 - motion / self.motion_threshold, 0.0, 1.0) * self.strength
        out = w * self._prev + (1.0 - w) * a
        self._prev, self._prev_luma = out, luma
        return ret(out)
