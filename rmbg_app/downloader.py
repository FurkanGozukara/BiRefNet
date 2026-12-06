"""SHA-256 verified, resumable, multi-connection model downloads from Hugging Face.

Used by the app (first use of a model, inside the GPU worker subprocess, with a
progress callback and a cancel event) and by the standalone CLI / menu:

    python -m rmbg_app.downloader --files manifest.json [--verify [--full]] [--offline] [--connections 8]

Design (ported from the Premium Upscaler downloader):

* Bytes go to ``<dest>.part``; ``<dest>.part.json`` records the resolve URL, the
  remote identity (ETag, size) and the exact byte ranges that reached the file,
  so an interrupted multi-connection download resumes from the exact bytes it
  reached. A changed remote file (ETag or size) restarts cleanly.
* Parallel HTTP Range requests against the resolved CDN URL (the HF
  ``resolve`` endpoint redirects to a signed CDN / Xet bridge URL). The URL is
  resolved once, refreshed before it can expire and re-resolved on 403/410.
* Every finished file is verified (SHA-256 while writing for one connection,
  one pass over the finished file for several), moved into place with
  ``os.replace`` and recorded in a ``<dest>.sha256`` sidecar so a verified
  file is never re-hashed at app start. A mismatch renames the file to
  ``<dest>.bad`` and retries once from scratch; a wrong file never stays at
  ``dest``.
* Short reads are detected by comparing the bytes received with the requested
  range (urllib3 1.x accepts a truncated body silently).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.parse
from contextlib import suppress
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger("rmbg_app.downloader")

# --------------------------------------------------------------------------- settings
# Module-level so tests (and power users) can tune them.
USER_AGENT = "rmbg-app-downloader/1.0 (python-requests)"
DEFAULT_ENDPOINT = "https://huggingface.co"
STATE_VERSION = 1
MIN_PIECE = 16 * 1024 * 1024
MAX_PIECE = 64 * 1024 * 1024
PIECES_PER_CONNECTION = 4          # target pieces per connection before clamping
READ_BLOCK = 256 * 1024
WRITE_BLOCK = 4 * 1024 * 1024
FLUSH_SECONDS = 1.0                # slow links still put their bytes on disk every second
HASH_BLOCK = 16 * 1024 * 1024
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 30.0
URL_TTL = 900.0                    # refresh signed CDN links well before they expire
STATE_FLUSH_INTERVAL = 2.0
PROGRESS_INTERVAL = 0.25           # ~4 progress callbacks per second
POLL_INTERVAL = 0.1
CANCEL_GRACE = 0.8                 # workers get this long to exit after a cancel
PIECE_MAX_STUCK = 8                # failures without progress before a piece gives up
FILE_MAX_STUCK = 4                 # whole-transfer restarts without progress
SHA_ATTEMPTS = 2                   # first download + one retry from scratch
STALL_TIMEOUT = 120.0
SPACE_MARGIN = 64 * 1024 * 1024
SLOW_GRACE = 8.0                   # seconds before a slow connection may be redialed
SLOW_FRACTION = 0.25
SLOW_MIN_FLEET = 2 * 1024 * 1024
GIT_SHA1_MAX = 64 * 1024 * 1024
HEAD_RETRY_DELAY = 1.0              # first back-off of the metadata request (doubles, max 8 s)

_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+)")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")

Progress = Callable[[dict], None]


# --------------------------------------------------------------------------- public types
class DownloadError(RuntimeError):
    """A download failed; ``str(exc)`` is a user-facing message."""


class DownloadCancelled(DownloadError):
    """The cancel event was set. Partial bytes were kept for resume."""


@dataclass(frozen=True)
class FileSpec:
    repo: str            # e.g. "MonsterMMORPG/Wan_GGUF"
    path: str            # path inside the repo
    dest: str            # absolute local path
    sha256: str          # lowercase hex, or "" when unknown
    size: int            # bytes, or 0 when unknown
    revision: str = "main"

    def __post_init__(self):
        sha = (self.sha256 or "").strip().lower()
        if sha and not _HEX64.match(sha):
            raise ValueError(f"FileSpec.sha256 must be 64 hex characters or empty: {self.sha256!r}")
        object.__setattr__(self, "sha256", sha)
        object.__setattr__(self, "size", int(self.size or 0))
        object.__setattr__(self, "revision", self.revision or "main")


def spec_from_dict(data: dict, root: Optional[str] = None) -> FileSpec:
    """Build a FileSpec from a manifest entry; a relative ``dest`` is resolved against ``root``."""
    dest = str(data["dest"])
    if not os.path.isabs(dest):
        dest = os.path.join(root or os.getcwd(), dest)
    return FileSpec(
        repo=str(data["repo"]),
        path=str(data["path"]),
        dest=os.path.abspath(dest),
        sha256=str(data.get("sha256") or ""),
        size=int(data.get("size") or 0),
        revision=str(data.get("revision") or "main"),
    )


# --------------------------------------------------------------------------- internal errors
class _Cancelled(Exception):
    """Raised inside workers once the transfer is being stopped."""


class _RangeNotSupported(Exception):
    pass


class _RemoteChanged(Exception):
    pass


class _TooSlow(Exception):
    pass


class _ShortRead(Exception):
    pass


class _HTTPStatus(Exception):
    def __init__(self, status: int, message: str = ""):
        super().__init__(message or f"HTTP {status}")
        self.status = status


# --------------------------------------------------------------------------- small helpers
def _fmt_bytes(value: float) -> str:
    """Decimal units (1 GB = 10^9 bytes), the same as Hugging Face and the app's Models tab."""
    value = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def _fmt_time(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--:--"
    seconds = int(seconds + 0.5)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")


def _env_true(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _resolve_token(token: Optional[str]) -> Optional[str]:
    if token:
        return token
    env = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env:
        return env.strip()
    with suppress(Exception):
        from huggingface_hub import get_token

        stored = get_token()
        if stored:
            return stored
    return None


def _normalize_etag(value: Optional[str]) -> str:
    if not value:
        return ""
    value = value.strip()
    if value.startswith("W/"):
        value = value[2:]
    value = value.strip('"').strip().lower()
    if value.startswith("sha256:"):
        value = value[7:]
    return value


def _is_disk_full(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and (
        getattr(exc, "errno", None) == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112)
    )


def _friendly(exc: BaseException) -> str:
    """A short, user-facing explanation of a transfer failure."""
    if isinstance(exc, DownloadError):
        return str(exc)
    if _is_disk_full(exc):
        return "The disk is full. Free some space and run again; the downloaded bytes are kept."
    if isinstance(exc, PermissionError):
        return f"Access denied while writing the file ({exc}). Close programs using it and retry."
    if isinstance(exc, requests.exceptions.SSLError):
        return "A secure connection could not be made (TLS error). Check the system clock, proxy or antivirus."
    if isinstance(exc, requests.exceptions.ProxyError):
        return "The proxy refused the connection. Check the proxy settings (HTTPS_PROXY)."
    if isinstance(exc, requests.exceptions.Timeout):
        return "The connection timed out. Check the internet connection; run again to resume."
    if isinstance(exc, requests.exceptions.ConnectionError):
        text = str(exc)
        if "getaddrinfo" in text or "Name or service not known" in text or "NameResolution" in text:
            return (f"No internet connection: could not look up {urllib.parse.urlsplit(_endpoint()).hostname} "
                    "(DNS failure). Check the connection, VPN, firewall or DNS; set HF_ENDPOINT for a mirror.")
        return "Could not connect to Hugging Face. Check the internet connection, proxy or firewall."
    if isinstance(exc, _HTTPStatus):
        if exc.status == 429:
            return "Hugging Face rate-limited the download (HTTP 429). Wait a minute and run again."
        if exc.status >= 500:
            return f"Hugging Face returned HTTP {exc.status}. Try again later; the download will resume."
        return str(exc)
    if isinstance(exc, _ShortRead):
        return f"The connection kept dropping ({exc}). Run again to resume."
    return f"{type(exc).__name__}: {exc}"


def _abort_response(response) -> None:
    """Unblock a read in another thread by shutting the socket down (urllib3 1.x and 2.x)."""
    raw = getattr(response, "raw", None)
    if raw is None:
        return
    with suppress(Exception):
        shutdown = getattr(raw, "shutdown", None)  # urllib3 >= 2.3
        if callable(shutdown):
            shutdown()
            return
    socks = []
    with suppress(Exception):
        socks.append(raw._connection.sock)
    with suppress(Exception):
        socks.append(raw._fp.fp.raw._sock)
    for sock in socks:
        if sock is not None:
            with suppress(Exception):
                # socket.socket.shutdown, not ssl.SSLSocket.shutdown: the latter first drops the TLS layer, so a
                # read still in progress returned the encrypted bytes waiting in the kernel buffer as file data
                # (Linux, 2026-12-06: TLS records inside a resumed model file, SHA-256 mismatch)
                socket.socket.shutdown(sock, socket.SHUT_RDWR)


def _new_session(pool: int = 1) -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=max(1, pool), max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": USER_AGENT})
    return session


# --------------------------------------------------------------------------- file system helpers
def _enable_sparse(path: str) -> None:
    """Mark a Windows file sparse so out-of-order writes do not zero-fill gigabytes."""
    if os.name != "nt":
        return
    with suppress(Exception):
        import ctypes.wintypes as wt

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
        k32.CreateFileW.restype = wt.HANDLE
        k32.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD,
                                        ctypes.POINTER(wt.DWORD), wt.LPVOID]
        k32.DeviceIoControl.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        handle = k32.CreateFileW(str(path), 0x40000000, 0x3, None, 3, 0x80, None)
        if handle == wt.HANDLE(-1).value:
            return
        try:
            returned = wt.DWORD(0)
            k32.DeviceIoControl(handle, 0x000900C4, None, 0, None, 0, ctypes.byref(returned), None)
        finally:
            k32.CloseHandle(handle)


def _allocated_bytes(path: str) -> int:
    """Physical bytes a (possibly sparse) file occupies."""
    try:
        st = os.stat(path)
    except OSError:
        return 0
    if os.name == "nt":
        with suppress(Exception):
            import ctypes.wintypes as wt

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCompressedFileSizeW.argtypes = [wt.LPCWSTR, ctypes.POINTER(wt.DWORD)]
            k32.GetCompressedFileSizeW.restype = wt.DWORD
            high = wt.DWORD(0)
            low = int(k32.GetCompressedFileSizeW(str(path), ctypes.byref(high)))
            if low != 0xFFFFFFFF:
                return min(st.st_size, (int(high.value) << 32) | low)
        return st.st_size
    blocks = getattr(st, "st_blocks", None)
    return min(st.st_size, blocks * 512) if isinstance(blocks, int) else st.st_size


def _create_part(part: str, size: int, fresh: bool) -> None:
    """Make ``part`` exist with exactly ``size`` bytes (sparse on Windows); ``fresh`` truncates it."""
    os.makedirs(os.path.dirname(part) or ".", exist_ok=True)
    if fresh or not os.path.exists(part):
        with open(part, "wb"):
            pass
        _enable_sparse(part)
    with open(part, "r+b") as handle:
        current = handle.seek(0, os.SEEK_END)
        if current < size and os.name == "nt":
            # truncate() zero-fills a sparse file on Windows; writing the last byte keeps it sparse.
            handle.seek(size - 1)
            handle.write(b"\0")
        elif current != size:
            handle.truncate(size)


def _fsync_path(path: str) -> None:
    """Flush a file to disk. Binary mode matters on Windows (O_BINARY; text mode eats a trailing 0x1A)."""
    with suppress(OSError):
        with open(path, "r+b") as handle:
            os.fsync(handle.fileno())


def _write_json_atomic(path: str, payload: dict) -> None:
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _replace_retry(src: str, dst: str, attempts: int = 6) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(0.25 * 2 ** attempt, 2.0))


def _existing_ancestor(path: str) -> str:
    path = os.path.abspath(path)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


def _sidecar_path(dest: str) -> str:
    return dest + ".sha256"


def _read_sidecar(dest: str) -> Optional[dict]:
    try:
        with open(_sidecar_path(dest), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_sidecar(dest: str, sha256: str) -> None:
    st = os.stat(dest)
    with suppress(OSError):
        _write_json_atomic(_sidecar_path(dest), {"sha256": sha256, "size": st.st_size,
                                                  "mtime_ns": st.st_mtime_ns})


def _hash_file(path: str, cancel: Optional[threading.Event] = None,
               on_progress: Optional[Callable[[int, int], None]] = None,
               algorithm: str = "sha256") -> str:
    """Hash a file in one pass (SHA-256 by default; ``git-sha1`` = git blob id)."""
    size = os.path.getsize(path)
    if algorithm == "git-sha1":
        hasher = hashlib.sha1(f"blob {size}\0".encode())
    else:
        hasher = hashlib.sha256()
    buffer = bytearray(HASH_BLOCK)
    view = memoryview(buffer)
    done = 0
    with open(path, "rb", buffering=0) as handle:
        while True:
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled("Cancelled while verifying.")
            count = handle.readinto(buffer)
            if not count:
                break
            hasher.update(view[:count])
            done += count
            if on_progress is not None:
                on_progress(done, size)
    return hasher.hexdigest()


# --------------------------------------------------------------------------- readiness
def is_file_ready(spec: FileSpec, verify: str = "fast") -> bool:
    """True when ``spec.dest`` holds the right file.

    ``fast``: the size matches and the ``<dest>.sha256`` sidecar (sha256, size,
    mtime_ns) matches the pinned sha, so a verified file is never re-hashed.
    ``full``: re-hash the file (and refresh the sidecar when it matches).
    Without a pinned sha only the size is checked (``full`` also re-hashes and
    compares with the sidecar when one exists).
    """
    dest = os.path.abspath(spec.dest)
    try:
        st = os.stat(dest)
    except OSError:
        return False
    if not os.path.isfile(dest):
        return False
    if spec.size and st.st_size != spec.size:
        return False
    side = _read_sidecar(dest)
    if verify == "full":
        actual = _hash_file(dest)
        if spec.sha256:
            ok = actual == spec.sha256
        else:
            ok = not side or side.get("sha256") in (None, "", actual) or side.get("size") != st.st_size
        if ok:
            _write_sidecar(dest, actual)
        return ok
    if not spec.sha256:
        return True
    return bool(
        side
        and side.get("sha256") == spec.sha256
        and side.get("size") == st.st_size
        and side.get("mtime_ns") == st.st_mtime_ns
    )


# --------------------------------------------------------------------------- byte ranges
class _Ranges:
    """Half-open ``[start, end)`` intervals already on disk, merged as they arrive."""

    def __init__(self, items: Optional[Iterable[Sequence[int]]] = None):
        self._lock = threading.Lock()
        self._items: List[List[int]] = []
        self._total = 0
        self.add_many(items or [])

    def add(self, start: int, end: int) -> None:
        self.add_many(((start, end),))

    def add_many(self, items: Iterable[Sequence[int]]) -> None:
        additions = [[int(a), int(b)] for a, b in items if int(b) > int(a)]
        if not additions:
            return
        with self._lock:
            merged: List[List[int]] = []
            for item in sorted(self._items + additions):
                if merged and item[0] <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], item[1])
                else:
                    merged.append(item)
            self._items = merged
            self._total = sum(b - a for a, b in merged)

    def clear(self) -> None:
        with self._lock:
            self._items = []
            self._total = 0

    def prefix_only(self) -> int:
        """Bytes present from offset 0 when the map is one leading run, else -1."""
        with self._lock:
            if not self._items:
                return 0
            if len(self._items) == 1 and self._items[0][0] == 0:
                return self._items[0][1]
            return -1

    def missing(self, start: int, stop: int) -> List[Tuple[int, int]]:
        if stop <= start:
            return []
        with self._lock:
            cursor = start
            gaps: List[Tuple[int, int]] = []
            for begin, end in self._items:
                if end <= cursor:
                    continue
                if begin >= stop:
                    break
                if begin > cursor:
                    gaps.append((cursor, min(begin, stop)))
                cursor = max(cursor, min(end, stop))
                if cursor >= stop:
                    break
            if cursor < stop:
                gaps.append((cursor, stop))
            return gaps

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def snapshot(self) -> List[List[int]]:
        with self._lock:
            return [list(item) for item in self._items]


class _SpeedMeter:
    """Throughput over a sliding window."""

    def __init__(self, window: float = 5.0):
        self._window = window
        self._lock = threading.Lock()
        self._total = 0
        self._samples: collections.deque = collections.deque()

    def add(self, count: int) -> None:
        with self._lock:
            self._total += count

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def rate(self) -> float:
        now = time.monotonic()
        with self._lock:
            total = self._total
            self._samples.append((now, total))
            while len(self._samples) > 2 and now - self._samples[0][0] > self._window:
                self._samples.popleft()
            first_at, first_total = self._samples[0]
        span = now - first_at
        return max(0.0, (total - first_total) / span) if span > 0.05 else 0.0


# --------------------------------------------------------------------------- progress
class _Reporter:
    """Thread-safe, throttled progress callback (~4 per second; phase changes always pass)."""

    def __init__(self, callback: Optional[Progress], index: int = 0, count: int = 1):
        self._callback = callback
        self._lock = threading.Lock()
        self._last = 0.0
        self._last_phase = None
        self._warned = False
        self.index = index
        self.count = count
        self.file = ""
        self.dest = ""

    def emit(self, phase: str, done: int, total: int, speed: float = 0.0, message: str = "",
             force: bool = False) -> None:
        if self._callback is None:
            return
        now = time.monotonic()
        with self._lock:
            if not force and phase == self._last_phase and now - self._last < PROGRESS_INTERVAL:
                return
            self._last = now
            self._last_phase = phase
            eta = (total - done) / speed if speed > 0 and total > done else (0.0 if total and done >= total else None)
            payload = {
                "file": self.file, "dest": self.dest, "index": self.index, "count": self.count,
                "done_bytes": int(done), "total_bytes": int(total), "speed_bps": float(speed),
                "eta_s": eta, "phase": phase, "message": message,
            }
            try:
                self._callback(payload)
            except Exception as exc:  # a broken callback must not break the download
                if not self._warned:
                    self._warned = True
                    logger.warning("progress callback failed: %s", exc)


# --------------------------------------------------------------------------- remote resolution
@dataclass
class _Remote:
    resolve_url: str
    location: str
    etag: str
    size: int
    commit: str
    digest_kind: Optional[str]
    digest: Optional[str]


class _Resolver:
    """Resolves ``resolve/<rev>/<path>`` to the CDN location and keeps that link fresh."""

    def __init__(self, token: Optional[str]):
        self._token = token
        self._session = _new_session(4)
        self._lock = threading.Lock()          # guards the cache and serializes link refreshes
        self._cache: Dict[Tuple[str, str, str], Tuple[_Remote, float, int]] = {}

    def close(self) -> None:
        with suppress(Exception):
            self._session.close()

    @staticmethod
    def resolve_url(spec: FileSpec) -> str:
        return (f"{_endpoint()}/{spec.repo}/resolve/{urllib.parse.quote(spec.revision, safe='')}/"
                f"{urllib.parse.quote(spec.path, safe='/')}")

    def headers_for(self, url: str) -> Dict[str, str]:
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        host = (urllib.parse.urlsplit(url).netloc or "").lower()
        # Signed CDN links need no token; never forward it to another host.
        if self._token and host == urllib.parse.urlsplit(_endpoint()).netloc.lower():
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _head(self, spec: FileSpec, cancel: Optional[threading.Event], cancelled: Callable[[], BaseException]) -> _Remote:
        """HEAD the resolve URL (following relative redirects only), with retries for transient errors."""
        last_exc: Optional[BaseException] = None
        for attempt in range(4):
            if cancel is not None and cancel.is_set():
                raise cancelled()
            try:
                return self._head_once(spec)
            except DownloadError:
                raise
            except (requests.exceptions.RequestException, _HTTPStatus, OSError) as exc:
                last_exc = exc
                if isinstance(exc, _HTTPStatus) and exc.status not in (408, 429) and exc.status < 500:
                    raise DownloadError(_friendly(exc)) from exc
                delay = min(HEAD_RETRY_DELAY * 2 ** attempt, 8.0)
                if cancel is not None:
                    if cancel.wait(delay):
                        raise cancelled()
                else:
                    time.sleep(delay)
        raise DownloadError(f"{spec.repo}/{spec.path}: {_friendly(last_exc)}") from last_exc

    def _head_once(self, spec: FileSpec) -> _Remote:
        url = self.resolve_url(spec)
        for _hop in range(6):
            response = self._session.head(url, headers=self.headers_for(url), allow_redirects=False,
                                          timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
            response.close()
            status = response.status_code
            if 300 <= status < 400:
                location = response.headers.get("Location", "")
                if not urllib.parse.urlsplit(location).netloc:
                    # relative redirect (renamed repo, resolve cache): stay on the hub
                    url = urllib.parse.urljoin(url, location)
                    continue
                return self._remote_from(spec, location, response.headers)
            if status == 200:
                return self._remote_from(spec, url, response.headers)
            self._raise_status(spec, response)
        raise DownloadError(f"{spec.path}: too many redirects while resolving the download link.")

    @staticmethod
    def _raise_status(spec: FileSpec, response) -> None:
        status = response.status_code
        code = response.headers.get("X-Error-Code", "")
        msg = response.headers.get("X-Error-Message", "")
        name = f"{spec.repo}/{spec.path}"
        if code == "GatedRepo":
            raise DownloadError(
                f"{name}: this model is gated. Accept its terms on https://huggingface.co/{spec.repo} "
                "while logged in, then log in here (`hf auth login`) or set HF_TOKEN.")
        if status == 401:
            raise DownloadError(
                f"{name}: authentication required (HTTP 401). The repository is private or gated: "
                "log in with `hf auth login` or set HF_TOKEN.")
        if status == 403:
            raise DownloadError(f"{name}: access denied (HTTP 403). Your token has no access to this "
                                f"repository{': ' + msg if msg else ''}.")
        if status == 404:
            what = "repository" if code == "RepoNotFound" else "file"
            raise DownloadError(f"{name}: the {what} was not found on Hugging Face (HTTP 404).")
        raise _HTTPStatus(status, f"{name}: HTTP {status}{': ' + msg if msg else ''}")

    def _remote_from(self, spec: FileSpec, location: str, headers) -> _Remote:
        etag = _normalize_etag(headers.get("X-Linked-Etag") or headers.get("ETag"))
        size_text = (headers.get("X-Linked-Size") or headers.get("Content-Length") or "").strip()
        if not size_text.isdigit():
            raise DownloadError(f"{spec.path}: the server did not report the file size.")
        kind = "sha256" if _HEX64.match(etag) else ("git-sha1" if _HEX40.match(etag) else None)
        return _Remote(resolve_url=self.resolve_url(spec), location=location, etag=etag,
                       size=int(size_text), commit=headers.get("X-Repo-Commit", "") or "",
                       digest_kind=kind, digest=etag if kind else None)

    def resolve(self, spec: FileSpec, cancel: Optional[threading.Event] = None, force: bool = False) -> _Remote:
        key = (spec.repo, spec.path, spec.revision)
        with self._lock:
            cached = self._cache.get(key)
            if cached and not force and time.monotonic() < cached[1]:
                return cached[0]
            remote = self._head(spec, cancel, lambda: DownloadCancelled("Cancelled."))
            generation = (cached[2] + 1) if cached else 1
            self._cache[key] = (remote, time.monotonic() + URL_TTL, generation)
            return remote

    def location(self, spec: FileSpec, identity: _Remote,
                 abort: Optional[threading.Event] = None) -> Tuple[str, Dict[str, str], int]:
        """The current byte URL; raises _RemoteChanged when the file changed under us."""
        key = (spec.repo, spec.path, spec.revision)
        with self._lock:  # one refresher; the other workers wait for its answer
            cached = self._cache.get(key)
            if cached is None or time.monotonic() >= cached[1]:
                remote = self._head(spec, abort, _Cancelled)
                generation = (cached[2] + 1) if cached else 1
                cached = (remote, time.monotonic() + URL_TTL, generation)
                self._cache[key] = cached
        remote, _expires, generation = cached
        if remote.etag != identity.etag or remote.size != identity.size:
            raise _RemoteChanged(f"{spec.path} changed on the server during the download")
        return remote.location, self.headers_for(remote.location), generation

    def expire(self, spec: FileSpec, generation: int) -> None:
        """Drop the cached link unless another worker already refreshed it."""
        key = (spec.repo, spec.path, spec.revision)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[2] == generation:
                self._cache[key] = (cached[0], 0.0, generation)


# --------------------------------------------------------------------------- resume state
def _part_path(dest: str) -> str:
    return dest + ".part"


def _state_path(dest: str) -> str:
    return dest + ".part.json"


def _read_state(dest: str, remote: _Remote) -> Optional[_Ranges]:
    """The saved byte map, or None when it is missing, unreadable or for another remote file."""
    try:
        with open(_state_path(dest), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
        return None
    if data.get("url") != remote.resolve_url or data.get("etag") != remote.etag or data.get("size") != remote.size:
        logger.info("remote file changed since the partial download; restarting %s", os.path.basename(dest))
        return None
    try:
        on_disk = os.path.getsize(_part_path(dest))
    except OSError:
        return None
    if on_disk != remote.size:
        return None
    try:
        entries = [
            (int(a), min(int(b), remote.size))
            for a, b in (e for e in data.get("ranges") or [] if isinstance(e, list) and len(e) == 2)
            if 0 <= int(a) < min(int(b), remote.size)
        ]
    except (TypeError, ValueError):
        return None
    return _Ranges(entries)


def _write_state(dest: str, remote: _Remote, ranges: _Ranges) -> None:
    snapshot = ranges.snapshot()      # snapshot first: only ranges written before the fsync are claimed
    _fsync_path(_part_path(dest))
    payload = {"version": STATE_VERSION, "url": remote.resolve_url, "etag": remote.etag,
               "size": remote.size, "commit": remote.commit, "ranges": snapshot, "saved": time.time()}
    with suppress(OSError):
        _write_json_atomic(_state_path(dest), payload)


def _drop_state(dest: str) -> None:
    for path in (_state_path(dest), _state_path(dest) + ".tmp"):
        with suppress(OSError):
            os.remove(path)


# --------------------------------------------------------------------------- cross-process lock
class _FileLock:
    """Exclusive lock on ``<dest>.lock`` so the app and the CLI never write the same file at once."""

    def __init__(self, dest: str):
        self.path = dest + ".lock"
        self._handle = None

    def _try(self) -> bool:
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                # the previous holder may have removed the file between open and lock
                if os.fstat(handle.fileno()).st_ino != os.stat(self.path).st_ino:
                    raise OSError("lock file replaced")
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def acquire(self, cancel: Optional[threading.Event], on_wait: Callable[[], None]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        waited = False
        while not self._try():
            if not waited:
                waited = True
                on_wait()
            if cancel is not None:
                if cancel.wait(1.0):
                    raise DownloadCancelled("Cancelled while waiting for another download of this file.")
            else:
                time.sleep(1.0)

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        with suppress(OSError):
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()
        with suppress(OSError):
            os.remove(self.path)


# --------------------------------------------------------------------------- one transfer
class _Transfer:
    """Moves the missing bytes of one remote file into its ``.part`` file."""

    def __init__(self, spec: FileSpec, remote: _Remote, resolver: _Resolver, ranges: _Ranges,
                 reporter: _Reporter, cancel: threading.Event, connections: int):
        self.spec = spec
        self.dest = os.path.abspath(spec.dest)
        self.part = _part_path(self.dest)
        self.remote = remote
        self.resolver = resolver
        self.ranges = ranges
        self.reporter = reporter
        self.cancel = cancel
        self.connections = max(1, int(connections))
        self.abort = threading.Event()
        self.closed = False
        self.write_lock = threading.Lock()
        self.live: set = set()
        self.live_lock = threading.Lock()
        self.meter = _SpeedMeter()
        self.last_byte = time.monotonic()
        self.active = 0
        self.active_lock = threading.Lock()
        self.errors: List[BaseException] = []
        self.sha256: Optional[str] = None

    # ---- plumbing
    def _stop(self) -> None:
        self.abort.set()
        with self.live_lock:
            responses = list(self.live)
        for response in responses:
            _abort_response(response)

    def _write(self, handle, offset: int, data, hasher=None) -> None:
        with self.write_lock:
            if self.closed:
                raise _Cancelled()
            handle.seek(offset)
            with memoryview(data) as view:
                written = 0
                while written < len(view):
                    step = handle.write(view[written:])
                    if not step:
                        raise OSError(errno.EIO, "the destination stopped accepting writes")
                    written += step
            if hasher is not None:
                hasher.update(data)
            self.ranges.add(offset, offset + len(data))
        self.meter.add(len(data))
        self.last_byte = time.monotonic()

    def _get(self, session: requests.Session, start: int, stop: int):
        """Open a ranged GET for ``[start, stop)``; returns (response, generation)."""
        url, headers, generation = self.resolver.location(self.spec, self.remote, self.abort)
        headers = dict(headers)
        if self.remote.size:
            headers["Range"] = f"bytes={start}-{stop - 1}"
        response = session.get(url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        with self.live_lock:
            self.live.add(response)
        if self.abort.is_set():
            _abort_response(response)
        return response, generation

    def _release(self, response) -> None:
        with self.live_lock:
            self.live.discard(response)
        with suppress(Exception):
            response.close()

    def _check_status(self, response, generation: int, start: int, stop: int) -> bool:
        """Validate the answer; True for a 206 of exactly our range, False for a full 200 body."""
        status = response.status_code
        location_host = urllib.parse.urlsplit(response.url).netloc.lower()
        on_hub = location_host == urllib.parse.urlsplit(_endpoint()).netloc.lower()
        if status in (401, 403, 410) and not on_hub:
            self.resolver.expire(self.spec, generation)       # signed link expired: re-resolve
            raise _HTTPStatus(status, f"download link expired (HTTP {status})")
        if status in (401, 403):
            raise DownloadError(f"{self.spec.repo}/{self.spec.path}: access denied (HTTP {status}). "
                                "Log in with `hf auth login` or set HF_TOKEN.")
        if status == 416:
            raise _RemoteChanged("the server no longer has the requested byte range")
        if status == 200:
            return False
        if status != 206:
            raise _HTTPStatus(status, f"unexpected HTTP {status}")
        match = _CONTENT_RANGE_RE.fullmatch((response.headers.get("Content-Range") or "").strip())
        if match is None:
            raise _ShortRead(f"invalid Content-Range {response.headers.get('Content-Range')!r}")
        got = tuple(int(v) for v in match.groups())
        if got[2] != self.remote.size:
            raise _RemoteChanged(f"server size {got[2]} differs from {self.remote.size}")
        if got[:2] != (start, stop - 1):
            raise _ShortRead(f"server answered {got} for bytes {start}-{stop - 1}")
        encoding = (response.headers.get("Content-Encoding") or "identity").lower()
        if encoding not in ("identity", ""):
            raise _ShortRead(f"unexpected Content-Encoding {encoding}")
        return True

    def _retryable(self, exc: BaseException) -> bool:
        if isinstance(exc, (DownloadError, _RemoteChanged, _RangeNotSupported, _Cancelled)):
            return False
        if _is_disk_full(exc) or isinstance(exc, PermissionError):
            return False
        if isinstance(exc, _HTTPStatus):
            return exc.status in (401, 403, 408, 410, 429) or exc.status >= 500
        return True  # network errors, short reads, protocol errors, timeouts

    # ---- one piece over one connection
    def _fetch_piece(self, conn: List[Optional[requests.Session]], handle, start: int, stop: int) -> None:
        offset = start
        stuck = attempts = slow_redials = 0
        while offset < stop:
            if self.abort.is_set():
                raise _Cancelled()
            reached = offset
            buffer = bytearray()
            response = None
            try:
                if conn[0] is None:
                    conn[0] = _new_session()
                response, generation = self._get(conn[0], offset, stop)
                if not self._check_status(response, generation, offset, stop):
                    raise _RangeNotSupported("the server ignored the Range header")
                raw = response.raw
                began = flushed_at = time.monotonic()
                received = 0
                while offset + len(buffer) < stop:
                    if self.abort.is_set():
                        raise _Cancelled()
                    data = raw.read(min(READ_BLOCK, stop - offset - len(buffer)))
                    if self.abort.is_set():
                        # the stop is set before any socket is shut, so a read that may have seen the shutdown
                        # returns after it: never keep those bytes
                        raise _Cancelled()
                    if not data:
                        break
                    buffer += data
                    received += len(data)
                    if len(buffer) >= WRITE_BLOCK or time.monotonic() - flushed_at > FLUSH_SECONDS:
                        self._write(handle, offset, buffer)
                        offset += len(buffer)
                        buffer = bytearray()
                        flushed_at = time.monotonic()
                    elapsed = time.monotonic() - began
                    if elapsed >= SLOW_GRACE and slow_redials < 3:
                        with self.active_lock:
                            active = max(1, self.active)
                        fleet = self.meter.rate() / active
                        if fleet > SLOW_MIN_FLEET and received / elapsed < fleet * SLOW_FRACTION:
                            raise _TooSlow(f"{_fmt_bytes(received / elapsed)}/s vs fleet {_fmt_bytes(fleet)}/s")
                if buffer:
                    self._write(handle, offset, buffer)
                    offset += len(buffer)
                    buffer = bytearray()
                if offset < stop:
                    raise _ShortRead(f"connection closed {stop - offset} bytes early")
                return
            except _Cancelled:
                if buffer and not self.closed:  # keep what already arrived
                    with suppress(_Cancelled, OSError):
                        self._write(handle, offset, buffer)
                raise
            except (_RangeNotSupported, _RemoteChanged, DownloadError):
                raise
            except Exception as exc:
                if conn[0] is not None:
                    with suppress(Exception):
                        conn[0].close()
                    conn[0] = None
                if buffer and not self.closed:  # bytes in hand are good; keep them
                    with suppress(_Cancelled):
                        self._write(handle, offset, buffer)
                        offset += len(buffer)
                if self.abort.is_set():
                    raise _Cancelled() from exc
                if not self._retryable(exc):
                    raise
                if isinstance(exc, _TooSlow):
                    slow_redials += 1
                    continue
                attempts += 1
                stuck = 0 if offset > reached else stuck + 1
                if stuck >= PIECE_MAX_STUCK or attempts >= PIECE_MAX_STUCK * 8:
                    raise
                is_expiry = isinstance(exc, _HTTPStatus) and exc.status in (401, 403, 410)
                delay = 0.0 if is_expiry and stuck <= 1 else min(0.5 * 2 ** max(0, stuck - 1), 10.0)
                logger.debug("retry %s bytes %d-%d in %.1fs: %s", self.spec.path, offset, stop, delay, exc)
                if delay and self.abort.wait(delay):
                    raise _Cancelled()
            finally:
                if response is not None:
                    self._release(response)

    # ---- workers
    def _parallel_worker(self, claim: Callable[[], Optional[Tuple[int, int]]]) -> None:
        conn: List[Optional[requests.Session]] = [None]
        try:
            with open(self.part, "r+b", buffering=0) as handle:
                while not self.abort.is_set():
                    item = claim()
                    if item is None:
                        return
                    with self.active_lock:
                        self.active += 1
                    try:
                        self._fetch_piece(conn, handle, item[0], item[1])
                    finally:
                        with self.active_lock:
                            self.active -= 1
        finally:
            if conn[0] is not None:
                with suppress(Exception):
                    conn[0].close()

    def _sequential_worker(self) -> None:
        """One connection, SHA-256 computed while writing (resumes a leading run of bytes)."""
        size = self.remote.size
        hasher = hashlib.sha256()
        have = self.ranges.prefix_only()
        if have < 0:
            self.ranges.clear()
            have = 0
        conn: List[Optional[requests.Session]] = [None]
        with open(self.part, "r+b", buffering=0) as handle:
            if have:  # hash the bytes a previous run left
                handle.seek(0)
                left = have
                while left:
                    if self.abort.is_set():
                        raise _Cancelled()
                    data = handle.read(min(HASH_BLOCK, left))
                    if not data:
                        raise _ShortRead("partial file shorter than its resume map")
                    hasher.update(data)
                    left -= len(data)
            offset = have
            stuck = attempts = 0
            while offset < size:
                if self.abort.is_set():
                    raise _Cancelled()
                reached = offset
                buffer = bytearray()
                response = None
                try:
                    if conn[0] is None:
                        conn[0] = _new_session()
                    response, generation = self._get(conn[0], offset, size)
                    if not self._check_status(response, generation, offset, size):
                        # Server ignored Range: the body starts at byte 0.
                        if offset:
                            self.ranges.clear()
                            hasher = hashlib.sha256()
                            offset = reached = 0
                        length = response.headers.get("Content-Length")
                        if length is not None and length.isdigit() and int(length) != size:
                            raise _RemoteChanged(f"server size {length} differs from {size}")
                    raw = response.raw
                    flushed_at = time.monotonic()
                    while offset + len(buffer) < size:
                        if self.abort.is_set():
                            raise _Cancelled()
                        data = raw.read(min(READ_BLOCK, size - offset - len(buffer)))
                        if self.abort.is_set():
                            raise _Cancelled()  # see _fetch_piece: bytes read after a stop are never kept
                        if not data:
                            break
                        buffer += data
                        if len(buffer) >= WRITE_BLOCK or time.monotonic() - flushed_at > FLUSH_SECONDS:
                            self._write(handle, offset, buffer, hasher)
                            offset += len(buffer)
                            buffer = bytearray()
                            flushed_at = time.monotonic()
                    if buffer:
                        self._write(handle, offset, buffer, hasher)
                        offset += len(buffer)
                        buffer = bytearray()
                    if offset < size:
                        raise _ShortRead(f"connection closed {size - offset} bytes early")
                except _Cancelled:
                    if buffer and not self.closed:
                        with suppress(_Cancelled, OSError):
                            self._write(handle, offset, buffer, hasher)
                    raise
                except (_RemoteChanged, DownloadError):
                    raise
                except Exception as exc:
                    if conn[0] is not None:
                        with suppress(Exception):
                            conn[0].close()
                        conn[0] = None
                    if buffer and not self.closed:
                        with suppress(_Cancelled):
                            self._write(handle, offset, buffer, hasher)
                            offset += len(buffer)
                    if self.abort.is_set():
                        raise _Cancelled() from exc
                    if not self._retryable(exc):
                        raise
                    attempts += 1
                    stuck = 0 if offset > reached else stuck + 1
                    if stuck >= PIECE_MAX_STUCK or attempts >= PIECE_MAX_STUCK * 8:
                        raise
                    is_expiry = isinstance(exc, _HTTPStatus) and exc.status in (401, 403, 410)
                    delay = 0.0 if is_expiry and stuck <= 1 else min(0.5 * 2 ** max(0, stuck - 1), 10.0)
                    if delay and self.abort.wait(delay):
                        raise _Cancelled()
                finally:
                    if response is not None:
                        self._release(response)
        if conn[0] is not None:
            with suppress(Exception):
                conn[0].close()
        self.sha256 = hasher.hexdigest()

    def _guard(self, fn, *args) -> None:
        try:
            fn(*args)
        except _Cancelled:
            pass
        except BaseException as exc:  # noqa: BLE001 - reported by the monitor
            self.errors.append(exc)
            self._stop()

    # ---- monitor
    def run(self, sequential: bool) -> Optional[str]:
        size = self.remote.size
        if sequential:
            jobs = [(self._sequential_worker,)]
        else:
            piece = min(MAX_PIECE, max(MIN_PIECE, size // max(1, self.connections * PIECES_PER_CONNECTION)))
            work: List[Tuple[int, int]] = []
            for begin in range(0, size, piece):
                work.extend(self.ranges.missing(begin, min(begin + piece, size)))
            lock = threading.Lock()
            position = [0]

            def claim() -> Optional[Tuple[int, int]]:
                with lock:
                    if position[0] >= len(work):
                        return None
                    position[0] += 1
                    return work[position[0] - 1]

            workers = max(1, min(self.connections, len(work)))
            jobs = [(self._parallel_worker, claim) for _ in range(workers)] if work else []

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(jobs)),
                                                         thread_name_prefix="rmbg-dl")
        futures = [executor.submit(self._guard, *job) for job in jobs]
        cancelled = False
        stop_at: Optional[float] = None
        last_state = time.monotonic()
        self.last_byte = time.monotonic()
        try:
            while True:
                _done, pending = concurrent.futures.wait(futures, timeout=POLL_INTERVAL)
                now = time.monotonic()
                speed = self.meter.rate()
                self.reporter.emit("download", self.ranges.total, size, speed,
                                   f"{_fmt_bytes(speed)}/s")
                if now - last_state >= STATE_FLUSH_INTERVAL:
                    _write_state(self.dest, self.remote, self.ranges)
                    last_state = now
                if self.cancel.is_set() and not cancelled:
                    cancelled = True
                    self._stop()
                    stop_at = now
                if self.errors and stop_at is None:
                    stop_at = now
                if stop_at is None and now - self.last_byte > STALL_TIMEOUT:
                    self.errors.append(_ShortRead(f"nothing arrived for {int(STALL_TIMEOUT)} s"))
                    self._stop()
                    stop_at = now
                if not pending:
                    break
                if stop_at is not None and now - stop_at > CANCEL_GRACE:
                    break  # stragglers stuck in connect(); they can no longer write
        except BaseException:
            self._stop()
            raise
        finally:
            with self.write_lock:
                self.closed = True
            self._stop()
            executor.shutdown(wait=False, cancel_futures=True)
            _write_state(self.dest, self.remote, self.ranges)
        if cancelled:
            raise DownloadCancelled(f"Cancelled. {_fmt_bytes(self.ranges.total)} of "
                                    f"{_fmt_bytes(size)} kept for resume.")
        if self.errors:
            for kind in (DownloadError, _RemoteChanged, _RangeNotSupported):
                for exc in self.errors:
                    if isinstance(exc, kind):
                        raise exc
            raise self.errors[0]
        if self.ranges.total != size:
            raise _ShortRead(f"{_fmt_bytes(size - self.ranges.total)} still missing")
        return self.sha256


# --------------------------------------------------------------------------- per-file driver
def _emit_ready(reporter: _Reporter, spec: FileSpec) -> None:
    size = spec.size
    if not size:
        with suppress(OSError):
            size = os.path.getsize(spec.dest)
    reporter.emit("done", size, size, message="ready", force=True)


def _verify_with_progress(path: str, reporter: _Reporter, cancel: Optional[threading.Event],
                          algorithm: str = "sha256") -> str:
    started = time.monotonic()

    def on_progress(done: int, total: int) -> None:
        elapsed = max(1e-3, time.monotonic() - started)
        reporter.emit("verify", done, total, done / elapsed, f"verifying {algorithm.upper()}")

    return _hash_file(path, cancel, on_progress, algorithm)


def _existing_matches(spec: FileSpec, reporter: _Reporter, remote: Optional[_Remote],
                      cancel: Optional[threading.Event]) -> bool:
    """Re-hash a present file of the right size (copied in by hand, sidecar lost) and record it."""
    dest = os.path.abspath(spec.dest)
    if not os.path.isfile(dest):
        return False
    size = os.path.getsize(dest)
    expected_size = spec.size or (remote.size if remote else 0)
    if not expected_size or size != expected_size:
        return False
    expected = spec.sha256 or (remote.digest if remote and remote.digest_kind == "sha256" else "")
    actual = _verify_with_progress(dest, reporter, cancel)
    if expected and actual != expected:
        return False
    _write_sidecar(dest, actual)
    return True


def _offline_ready(spec: FileSpec, reporter: _Reporter, cancel: Optional[threading.Event]) -> str:
    """Offline check: a ready file passes (re-hashed once when its sidecar is missing)."""
    dest = os.path.abspath(spec.dest)
    reporter.file = os.path.basename(dest)
    reporter.dest = dest
    if is_file_ready(spec, "fast"):
        _emit_ready(reporter, spec)
        return dest
    if spec.sha256 and _existing_matches(spec, reporter, None, cancel):
        reporter.emit("done", spec.size, spec.size, message="ready (verified)", force=True)
        return dest
    raise DownloadError(f"Offline mode: {os.path.basename(dest)} is missing or incomplete.")


class _Downloader:
    def __init__(self, progress: Optional[Progress], cancel: Optional[threading.Event],
                 token: Optional[str], connections: int):
        self.progress = progress
        self.cancel = cancel or threading.Event()
        self.connections = max(1, int(connections or 1))
        self.resolver = _Resolver(_resolve_token(token))

    def close(self) -> None:
        self.resolver.close()

    def _verify(self, path: str, reporter: _Reporter, algorithm: str = "sha256") -> str:
        return _verify_with_progress(path, reporter, self.cancel, algorithm)

    def _check_space(self, spec: FileSpec, size: int, fresh: bool) -> None:
        needed = size - (0 if fresh else _allocated_bytes(_part_path(spec.dest)))
        if needed <= 0:
            return
        try:
            free = shutil.disk_usage(_existing_ancestor(os.path.dirname(spec.dest))).free
        except OSError:
            return
        if free < needed + SPACE_MARGIN:
            raise DownloadError(
                f"Not enough disk space for {os.path.basename(spec.dest)}: needs {_fmt_bytes(needed)}, "
                f"only {_fmt_bytes(free)} free on {_existing_ancestor(os.path.dirname(spec.dest))}.")

    def ensure(self, spec: FileSpec, reporter: _Reporter, offline: bool) -> str:
        dest = os.path.abspath(spec.dest)
        reporter.file = os.path.basename(dest)
        reporter.dest = dest
        reporter.emit("check", 0, spec.size, message="checking", force=True)
        if is_file_ready(spec, "fast"):
            _emit_ready(reporter, spec)
            return dest
        if offline:
            return _offline_ready(spec, reporter, self.cancel)
        lock = _FileLock(dest)
        lock.acquire(self.cancel, lambda: reporter.emit(
            "check", 0, spec.size, message="waiting for another download of this file", force=True))
        try:
            if is_file_ready(spec, "fast"):
                _emit_ready(reporter, spec)
                return dest
            return self._ensure_locked(spec, reporter)
        finally:
            lock.release()

    def _existing_matches(self, spec: FileSpec, reporter: _Reporter, remote: Optional[_Remote]) -> bool:
        return _existing_matches(spec, reporter, remote, self.cancel)

    def _ensure_locked(self, spec: FileSpec, reporter: _Reporter) -> str:
        dest = os.path.abspath(spec.dest)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        local_checked = False
        if spec.sha256 and os.path.isfile(dest) and (not spec.size or os.path.getsize(dest) == spec.size):
            # A pinned file without its sidecar is hashed locally first: no network needed.
            local_checked = True
            if self._existing_matches(spec, reporter, None):
                reporter.emit("done", spec.size, spec.size, message="ready (verified)", force=True)
                return dest
        remote = self.resolver.resolve(spec, self.cancel)
        if spec.size and remote.size != spec.size:
            raise DownloadError(
                f"{spec.repo}/{spec.path} on Hugging Face is {remote.size} bytes but the app expects "
                f"{spec.size}. The repository file changed; update the app.")
        if spec.sha256 and remote.digest_kind == "sha256" and remote.digest != spec.sha256:
            raise DownloadError(
                f"{spec.repo}/{spec.path} on Hugging Face has SHA-256 {remote.digest[:12]}... but the app "
                f"expects {spec.sha256[:12]}... The repository file changed; update the app.")
        if os.path.exists(dest):
            if not local_checked and self._existing_matches(spec, reporter, remote):
                reporter.emit("done", remote.size, remote.size, message="ready (verified)", force=True)
                return dest
            if spec.sha256 or os.path.getsize(dest) != remote.size:
                _replace_retry(dest, dest + ".bad")   # never leave a wrong file at dest
                with suppress(OSError):
                    os.replace(_sidecar_path(dest), _sidecar_path(dest) + ".bad")

        expected = spec.sha256 or (remote.digest if remote.digest_kind == "sha256" else "")
        for attempt in range(1, SHA_ATTEMPTS + 1):
            inline = self._download_part(spec, remote, reporter)
            part = _part_path(dest)
            actual_size = os.path.getsize(part)
            if actual_size != remote.size:
                raise DownloadError(f"{os.path.basename(dest)}: downloaded {actual_size} bytes, expected "
                                    f"{remote.size}. Run again to resume.")
            actual = inline or self._verify(part, reporter)
            ok = (actual == expected) if expected else True
            if ok and not expected and remote.digest_kind == "git-sha1" and remote.size <= GIT_SHA1_MAX:
                ok = self._verify(part, reporter, "git-sha1") == remote.digest
            if ok:
                _replace_retry(part, dest)
                _write_sidecar(dest, actual)
                _drop_state(dest)
                note = "" if expected else f" (no pinned sha; computed sha256 {actual})"
                if not expected:
                    logger.info("%s: size-only check; sha256=%s", os.path.basename(dest), actual)
                reporter.emit("done", remote.size, remote.size, message="verified" + note, force=True)
                return dest
            logger.warning("%s: SHA-256 mismatch (got %s, expected %s), attempt %d", os.path.basename(dest),
                           actual, expected, attempt)
            _replace_retry(part, dest + ".bad")
            _drop_state(dest)
            reporter.emit("download", 0, remote.size, message="SHA-256 mismatch; downloading again", force=True)
            remote = self.resolver.resolve(spec, self.cancel, force=True)
        raise DownloadError(
            f"{os.path.basename(dest)} failed SHA-256 verification after {SHA_ATTEMPTS} downloads "
            f"(expected {expected[:12]}...). The bad copy is at {dest}.bad. Check the disk/RAM or report it.")

    def _download_part(self, spec: FileSpec, remote: _Remote, reporter: _Reporter) -> Optional[str]:
        """Fill ``<dest>.part`` with the remote bytes; returns the sha256 when computed inline."""
        dest = os.path.abspath(spec.dest)
        part = _part_path(dest)
        ranges = _read_state(dest, remote)
        fresh = ranges is None
        if fresh:
            ranges = _Ranges()
        if fresh:
            _drop_state(dest)
        self._check_space(spec, remote.size, fresh)
        try:
            _create_part(part, remote.size, fresh)
        except OSError as exc:
            raise DownloadError(_friendly(exc)) from exc
        if remote.size == 0:
            return hashlib.sha256(b"").hexdigest()
        if fresh:
            _write_state(dest, remote, ranges)
        unranged = False
        changes = stuck = 0
        while True:
            # One connection hashes while writing; a scattered map from a parallel run stays parallel.
            sequential = unranged or (
                (self.connections <= 1 or remote.size <= MIN_PIECE) and ranges.prefix_only() >= 0)
            reached = ranges.total
            transfer = _Transfer(spec, remote, self.resolver, ranges, reporter, self.cancel, self.connections)
            if ranges.total:
                reporter.emit("download", ranges.total, remote.size,
                              message=f"resuming, {_fmt_bytes(ranges.total)} already on disk", force=True)
            try:
                return transfer.run(sequential)
            except DownloadCancelled:
                raise
            except DownloadError:
                raise
            except _RemoteChanged as exc:
                changes += 1
                if changes > 2:
                    raise DownloadError(f"{spec.path} keeps changing on the server; try again later.") from exc
                logger.warning("%s: %s; restarting from zero", spec.path, exc)
                new_remote = self.resolver.resolve(spec, self.cancel, force=True)
                if spec.size and new_remote.size != spec.size:
                    raise DownloadError(f"{spec.repo}/{spec.path} changed on Hugging Face (size {new_remote.size}"
                                        f", expected {spec.size}); update the app.") from exc
                remote.__dict__.update(new_remote.__dict__)
                ranges = _Ranges()
                _create_part(part, remote.size, fresh=True)
                _write_state(dest, remote, ranges)
            except _RangeNotSupported:
                logger.warning("%s: the server does not serve byte ranges; using one connection", spec.path)
                unranged = True
            except Exception as exc:
                if _is_disk_full(exc) or isinstance(exc, PermissionError):
                    raise DownloadError(_friendly(exc)) from exc
                stuck = 0 if ranges.total > reached else stuck + 1
                if stuck >= FILE_MAX_STUCK:
                    raise DownloadError(f"{os.path.basename(dest)}: {_friendly(exc)} "
                                        f"({_fmt_bytes(ranges.total)} kept; run again to resume).") from exc
                delay = min(2.0 * stuck, 15.0)
                reporter.emit("download", ranges.total, remote.size,
                              message=f"retrying in {delay:.0f}s: {_friendly(exc)}", force=True)
                if self.cancel.wait(delay):
                    raise DownloadCancelled("Cancelled.") from exc


# --------------------------------------------------------------------------- public entry point
def ensure_files(specs: List[FileSpec], progress: Optional[Progress] = None,
                 cancel: Optional[threading.Event] = None, token: Optional[str] = None,
                 offline: bool = False, connections: int = 8, keep_going: bool = False) -> List[str]:
    """Make every file present and verified; returns the local paths in order.

    Progress dicts carry ``file, done_bytes, total_bytes, speed_bps, eta_s,
    phase ('check'|'download'|'verify'|'done'|'error'), message`` (plus ``dest,
    index, count``). Raises :class:`DownloadError` (``DownloadCancelled`` on cancel)
    with a user-facing message.
    """
    offline = offline or _env_true("HF_HUB_OFFLINE")
    specs = list(specs)
    paths: List[str] = []
    if offline:
        missing = []
        for index, spec in enumerate(specs):
            reporter = _Reporter(progress, index, len(specs))
            try:
                paths.append(_offline_ready(spec, reporter, cancel))
            except DownloadCancelled:
                raise
            except DownloadError:
                missing.append(os.path.basename(spec.dest))
        if missing:
            raise DownloadError("Offline mode: these model files are missing or incomplete: "
                                + ", ".join(missing) + ". Connect to the internet once to download them.")
        return paths

    downloader = _Downloader(progress, cancel, token, connections)
    try:
        # One up-front space check per volume for everything that still has to come down.
        pending = [s for s in specs if not is_file_ready(s, "fast")]
        by_volume: Dict[int, List[FileSpec]] = {}
        for spec in pending:
            with suppress(OSError):
                by_volume.setdefault(os.stat(_existing_ancestor(os.path.dirname(spec.dest))).st_dev,
                                     []).append(spec)
        for group in by_volume.values():
            needed = sum(max(0, s.size - _allocated_bytes(_part_path(s.dest))) for s in group if s.size)
            with suppress(OSError):
                anchor = _existing_ancestor(os.path.dirname(group[0].dest))
                free = shutil.disk_usage(anchor).free
                if needed and free < needed + SPACE_MARGIN:
                    raise DownloadError(f"Not enough disk space: the models need {_fmt_bytes(needed)}, "
                                        f"only {_fmt_bytes(free)} free on {anchor}.")
        failures: List[str] = []
        for index, spec in enumerate(specs):
            if downloader.cancel.is_set():
                raise DownloadCancelled("Cancelled.")
            reporter = _Reporter(progress, index, len(specs))
            try:
                paths.append(downloader.ensure(spec, reporter, offline=False))
            except DownloadCancelled as exc:
                reporter.emit("error", 0, spec.size, message=str(exc), force=True)
                raise
            except DownloadError as exc:
                reporter.emit("error", 0, spec.size, message=str(exc), force=True)
                if not keep_going:
                    raise
                failures.append(str(exc))
            except Exception as exc:  # unexpected: still a clear message
                reporter.emit("error", 0, spec.size, message=_friendly(exc), force=True)
                if not keep_going:
                    raise DownloadError(f"{os.path.basename(spec.dest)}: {_friendly(exc)}") from exc
                failures.append(f"{os.path.basename(spec.dest)}: {_friendly(exc)}")
        if failures:
            raise DownloadError(f"{len(failures)} of {len(specs)} file(s) failed (the others are ready; run again "
                                "to retry, finished parts resume):\n  " + "\n  ".join(failures))
        return paths
    finally:
        downloader.close()


# --------------------------------------------------------------------------- console UI
class ConsoleProgress:
    """A progress callback that prints one clean line per file (\\r updates on a TTY)."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._last_print = 0.0
        self._last_file = None
        self._line_len = 0
        self._started: Dict[str, float] = {}
        self._first_done: Dict[str, int] = {}

    def _write_line(self, text: str, final: bool) -> None:
        if self.tty:
            pad = max(0, self._line_len - len(text))
            self.stream.write("\r" + text + " " * pad + ("\n" if final else ""))
            self._line_len = 0 if final else len(text)
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def __call__(self, info: dict) -> None:
        name = info.get("file", "")
        prefix = f"[{info.get('index', 0) + 1}/{info.get('count', 1)}] {name}"
        phase = info.get("phase")
        done, total = info.get("done_bytes", 0), info.get("total_bytes", 0)
        now = time.monotonic()
        if phase == "check" and name not in self._started:
            self._started[name] = now
        if phase == "download" and name not in self._first_done:
            self._first_done[name] = done if str(info.get("message", "")).startswith("resuming") else 0
        if phase in ("done", "error"):
            if phase == "done":
                start = self._started.pop(name, None)
                first = self._first_done.pop(name, None)
                moved = done - first if first is not None else 0
                rate = (f", {_fmt_bytes(moved)} in {now - start:.1f} s = {_fmt_bytes(moved / max(1e-3, now - start))}/s"
                        if start is not None and moved > 0 else "")
                text = f"{prefix}: OK {_fmt_bytes(total)} {info.get('message', '')}{rate}"
            else:
                text = f"{prefix}: ERROR {info.get('message', '')}"
            self._write_line(text, True)
            return
        if phase == "check" and not info.get("message", "").startswith("waiting"):
            return
        interval = 0.25 if self.tty else 5.0
        if now - self._last_print < interval:
            return
        self._last_print = now
        pct = f"{done * 100.0 / total:5.1f}%" if total else "  ?  "
        speed = info.get("speed_bps") or 0.0
        label = "verify" if phase == "verify" else ("wait" if phase == "check" else "get")
        text = (f"{prefix}: {label} {pct} {_fmt_bytes(done)}/{_fmt_bytes(total)} "
                f"{_fmt_bytes(speed)}/s ETA {_fmt_time(info.get('eta_s'))}")
        self._write_line(text, False)


def _stdin_interactive() -> bool:
    """True only for a real console: on Windows NUL also reports isatty(), so ask the console."""
    stream = sys.stdin
    try:
        if stream is None or not stream.isatty():
            return False
    except (AttributeError, ValueError, OSError):
        return False
    if os.name != "nt":
        return True
    try:
        import msvcrt

        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_ulong(0)
        return bool(ctypes.windll.kernel32.GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)))
    except Exception:
        return False


def parse_selection(text: str, count: int) -> List[int]:
    """Parse "1,3,5-7" or "all" into sorted zero-based indices; raises ValueError."""
    text = (text or "").strip().lower()
    if text in ("", "all", "a", "*"):
        return list(range(count))
    chosen = set()
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            lo, hi = int(first), int(last)
            if lo > hi:
                lo, hi = hi, lo
            values = range(lo, hi + 1)
        else:
            values = [int(part)]
        for value in values:
            if not 1 <= value <= count:
                raise ValueError(f"{value} is not between 1 and {count}")
            chosen.add(value - 1)
    return sorted(chosen)


def menu(specs_by_group: Dict[str, List[FileSpec]], *, connections: int = 8, offline: bool = False,
         token: Optional[str] = None, download: bool = True, input_fn: Callable[[str], str] = input,
         interactive: Optional[bool] = None, stream=None) -> List[str]:
    """Print numbered groups, read "1,3,5-7" or "all", then download the chosen groups.

    When stdin is not a TTY (or ``interactive=False``) nothing is read and every
    group is taken. Returns the local paths (or, with ``download=False``, the
    chosen destinations without downloading).
    """
    out = stream or sys.stdout
    names = list(specs_by_group)
    out.write("\nModel groups:\n")
    for number, name in enumerate(names, 1):
        files = specs_by_group[name]
        size = sum(s.size for s in files)
        ready = all(is_file_ready(s, "fast") for s in files)
        out.write(f"  {number:>2}) {name}  ({len(files)} file{'s' if len(files) != 1 else ''}, "
                  f"{_fmt_bytes(size)}){'  [ready]' if ready else ''}\n")
    if interactive is None:
        interactive = _stdin_interactive()
    if interactive:
        while True:
            try:
                answer = input_fn('Select groups ("1,3,5-7", "all"; Enter = all, q = quit): ')
            except EOFError:
                answer = "all"
            if answer.strip().lower() in ("q", "quit", "exit"):
                return []
            try:
                chosen = parse_selection(answer, len(names))
                break
            except ValueError as exc:
                out.write(f"  {exc}\n")
    else:
        chosen = list(range(len(names)))
        out.write("No interactive input: downloading all groups.\n")
    out.flush()
    specs: List[FileSpec] = []
    seen = set()
    for index in chosen:
        for spec in specs_by_group[names[index]]:
            key = os.path.normcase(os.path.abspath(spec.dest))
            if key not in seen:
                seen.add(key)
                specs.append(spec)
    if not download:
        return [s.dest for s in specs]
    return ensure_files(specs, progress=ConsoleProgress(out), token=token, offline=offline,
                        connections=connections, keep_going=True)


def load_manifest(path: str, root: Optional[str] = None):
    """A manifest is a JSON list of FileSpec dicts, or {"group": [FileSpec dicts], ...}."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    root = root or os.path.dirname(os.path.abspath(path))
    if isinstance(data, list):
        return [spec_from_dict(item, root) for item in data]
    if isinstance(data, dict):
        return {str(name): [spec_from_dict(item, root) for item in items] for name, items in data.items()}
    raise ValueError("the manifest must be a JSON list or an object of lists")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rmbg_app.downloader",
                                     description="Download and verify model files from Hugging Face.")
    parser.add_argument("--files", required=True, help="manifest JSON: list of FileSpec dicts or {group: [...]}")
    parser.add_argument("--root", default=None, help="base folder for relative dest paths (default: manifest folder)")
    parser.add_argument("--verify", action="store_true", help="only check the files, download nothing")
    parser.add_argument("--full", action="store_true", help="with --verify: re-hash every file")
    parser.add_argument("--offline", action="store_true", help="never touch the network")
    parser.add_argument("--connections", type=int, default=8, help="parallel connections per file (default 8)")
    parser.add_argument("--all", action="store_true", help="take every group without asking")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        manifest = load_manifest(args.files, args.root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Cannot read the manifest {args.files}: {exc}")
        return 2
    groups = manifest if isinstance(manifest, dict) else {"files": manifest}

    if args.verify:
        bad = 0
        for name, specs in groups.items():
            for spec in specs:
                ok = is_file_ready(spec, "full" if args.full else "fast")
                if not ok and not args.full and os.path.isfile(spec.dest) and spec.sha256:
                    ok = is_file_ready(spec, "full")  # no sidecar yet: hash once
                bad += not ok
                print(f"{'OK     ' if ok else 'MISSING'} {name}: {spec.dest}")
        print(f"{'All files are ready.' if not bad else f'{bad} file(s) missing or wrong.'}")
        return 0 if not bad else 1

    try:
        if isinstance(manifest, dict) and not args.all:
            paths = menu(manifest, connections=args.connections, offline=args.offline)
        else:
            specs = [s for items in groups.values() for s in items]
            paths = ensure_files(specs, progress=ConsoleProgress(), offline=args.offline,
                                 connections=args.connections)
    except DownloadCancelled:
        print("\nCancelled. The downloaded bytes were kept; run again to resume.")
        return 130
    except KeyboardInterrupt:
        print("\nInterrupted. The downloaded bytes were kept; run again to resume.")
        return 130
    except DownloadError as exc:
        print(f"\nDownload failed: {exc}")
        return 1
    print(f"Done: {len(paths)} file(s) ready.")
    return 0


__all__ = ["FileSpec", "DownloadError", "DownloadCancelled", "is_file_ready", "ensure_files", "menu",
           "parse_selection", "load_manifest", "spec_from_dict", "ConsoleProgress", "main"]


if __name__ == "__main__":
    sys.exit(main())
