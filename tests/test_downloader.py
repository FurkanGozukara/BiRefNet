"""Tests for rmbg_app.downloader (no GPU).

A local threaded "hub" server answers HEAD on /<repo>/resolve/<rev>/<path> with a
302 to a second "CDN" server that serves a random 50 MB file with Range and ETag
support, counting every byte and every requested range. The last test talks to the
real Hugging Face (skipped without network, or with RMBG_DL_SKIP_LIVE=1).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rmbg_app import downloader as dl  # noqa: E402
from rmbg_app.downloader import DownloadCancelled, DownloadError, FileSpec  # noqa: E402

SIZE = 50 * 1024 * 1024
REPO = "test/repo"
PATH = "RMBG_BiRefNet/model.bin"


# --------------------------------------------------------------------------- local servers
class FakeRemote:
    def __init__(self, data: bytes):
        self.lock = threading.Lock()
        self.set_data(data, "etag-1")
        self.sig = "s1"
        self.throttle_bps = 0          # per connection, 0 = unlimited
        self.truncate_after = 0        # close each body after N bytes, 0 = never
        self.expire_every = 0          # rotate the signed URL every N CDN requests
        self.hub_error = None          # (status, X-Error-Code)
        self.reset_counters()

    def set_data(self, data: bytes, etag: str) -> None:
        with self.lock:
            self.data = data
            self.etag = etag
            self.sha = hashlib.sha256(data).hexdigest()

    def reset_counters(self) -> None:
        with self.lock:
            self.served = 0
            self.requested = 0
            self.ranges = []
            self.cdn_requests = 0
            self.forbidden = 0
            self.heads = 0


def _make_servers(remote: FakeRemote):
    cdn_holder = {}

    class Hub(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_HEAD(self):
            with remote.lock:
                remote.heads += 1
            if remote.hub_error:
                status, code = remote.hub_error
                self.send_response(status)
                self.send_header("X-Error-Code", code)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not self.path.startswith(f"/{REPO}/resolve/"):
                self.send_response(404)
                self.send_header("X-Error-Code", "EntryNotFound")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            port = cdn_holder["port"]
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{port}/blob?sig={remote.sig}")
            self.send_header("X-Linked-Etag", f'"{remote.etag}"')
            self.send_header("X-Linked-Size", str(len(remote.data)))
            self.send_header("X-Repo-Commit", "0" * 40)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_HEAD

    class Cdn(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            with remote.lock:
                remote.cdn_requests += 1
                if remote.expire_every and remote.cdn_requests % remote.expire_every == 0:
                    remote.sig = f"s{remote.cdn_requests}"
                data, etag, sig = remote.data, remote.etag, remote.sig
            if f"sig={sig}" not in self.path:
                with remote.lock:
                    remote.forbidden += 1
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            size = len(data)
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if match:
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
                end = min(end, size - 1)
                if start >= size:
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                start, end = 0, size - 1
                self.send_response(200)
            length = end - start + 1
            with remote.lock:
                remote.requested += length
                remote.ranges.append((start, end + 1))
            self.send_header("Content-Length", str(length))
            self.send_header("ETag", f'"{etag}"')
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            limit = remote.truncate_after
            sent = 0
            chunk = 64 * 1024
            try:
                while sent < length:
                    if limit and sent >= limit:
                        self.close_connection = True
                        return
                    step = min(chunk, length - sent)
                    self.wfile.write(data[start + sent:start + sent + step])
                    sent += step
                    with remote.lock:
                        remote.served += step
                    if remote.throttle_bps:
                        time.sleep(step / remote.throttle_bps)
            except (ConnectionError, OSError):
                self.close_connection = True

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            pass  # clients that hang up mid-body are expected here

    cdn = Server(("127.0.0.1", 0), Cdn)
    cdn.daemon_threads = True
    cdn_holder["port"] = cdn.server_address[1]
    hub = Server(("127.0.0.1", 0), Hub)
    hub.daemon_threads = True
    for server in (cdn, hub):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return hub, cdn


@pytest.fixture(scope="module")
def payload():
    return os.urandom(SIZE)


@pytest.fixture
def server(payload, monkeypatch):
    remote = FakeRemote(payload)
    hub, cdn = _make_servers(remote)
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{hub.server_address[1]}")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_TOKEN", "test-token-not-real")
    # Small pieces so a 50 MB file has many ranges; no slow-connection redials in tests.
    monkeypatch.setattr(dl, "MIN_PIECE", 1024 * 1024)
    monkeypatch.setattr(dl, "MAX_PIECE", 4 * 1024 * 1024)
    monkeypatch.setattr(dl, "SLOW_GRACE", 1e9)
    monkeypatch.setattr(dl, "STATE_FLUSH_INTERVAL", 0.2)
    yield remote
    for s in (hub, cdn):
        s.shutdown()
        s.server_close()


def _spec(tmp_path, remote: FakeRemote, sha=None, size=None, name="model.bin") -> FileSpec:
    return FileSpec(repo=REPO, path=PATH, dest=str(tmp_path / "models" / name),
                    sha256=remote.sha if sha is None else sha,
                    size=len(remote.data) if size is None else size)


def _state_total(spec: FileSpec) -> int:
    with open(spec.dest + ".part.json", "r", encoding="utf-8") as handle:
        state = json.load(handle)
    return sum(b - a for a, b in state["ranges"])


def _file_sha(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _cancel_at(fraction: float, cancel: threading.Event, events: list):
    def callback(info):
        events.append(info)
        if info["phase"] == "download" and info["total_bytes"] and \
                info["done_bytes"] >= fraction * info["total_bytes"]:
            cancel.set()
    return callback


# --------------------------------------------------------------------------- tests
def test_parallel_download_matches_sha(server, tmp_path):
    spec = _spec(tmp_path, server)
    events = []
    started = time.monotonic()
    paths = dl.ensure_files([spec], progress=events.append, connections=8)
    elapsed = time.monotonic() - started
    assert paths == [spec.dest]
    assert _file_sha(spec.dest) == server.sha
    assert server.requested == SIZE and server.served == SIZE
    assert len(server.ranges) > 8
    assert not os.path.exists(spec.dest + ".part") and not os.path.exists(spec.dest + ".part.json")
    side = json.load(open(spec.dest + ".sha256", encoding="utf-8"))
    assert side["sha256"] == server.sha and side["size"] == SIZE
    phases = [e["phase"] for e in events]
    assert phases[0] == "check" and phases[-1] == "done" and "verify" in phases
    assert set(events[0]) >= {"file", "done_bytes", "total_bytes", "speed_bps", "eta_s", "phase", "message"}
    # throttled to ~4 updates/s per phase
    downloads = [e for e in events if e["phase"] == "download"]
    assert len(downloads) <= 4 * elapsed + 6
    assert dl.is_file_ready(spec) and dl.is_file_ready(spec, "full")
    # a second call touches nothing
    server.reset_counters()
    assert dl.ensure_files([spec]) == [spec.dest]
    assert server.requested == 0 and server.heads == 0


def test_resume_after_cancel_fetches_only_missing(server, tmp_path):
    server.throttle_bps = 2 * 1024 * 1024
    spec = _spec(tmp_path, server)
    cancel = threading.Event()
    events = []
    with pytest.raises(DownloadCancelled):
        dl.ensure_files([spec], progress=_cancel_at(0.4, cancel, events), cancel=cancel, connections=8)
    assert not os.path.exists(spec.dest)
    kept = _state_total(spec)
    assert 0.3 * SIZE < kept < SIZE
    server.throttle_bps = 0
    server.reset_counters()
    dl.ensure_files([spec], connections=8)
    assert _file_sha(spec.dest) == server.sha
    assert server.requested == SIZE - kept, (server.requested, SIZE - kept)
    print(f"\nresume after cancel: kept {kept} bytes, re-fetched {server.requested} (exactly the gaps)")


def test_resume_after_hard_kill(server, tmp_path):
    server.throttle_bps = 1024 * 1024
    spec = _spec(tmp_path, server)
    child = tmp_path / "child.py"
    child.write_text(
        "import sys\n"
        f"sys.path.insert(0, {REPO_ROOT!r})\n"
        "from rmbg_app import downloader as dl\n"
        "dl.MIN_PIECE = 1024 * 1024\n"
        "dl.MAX_PIECE = 4 * 1024 * 1024\n"
        "dl.STATE_FLUSH_INTERVAL = 0.2\n"
        f"spec = dl.FileSpec(repo={REPO!r}, path={PATH!r}, dest={spec.dest!r}, sha256={spec.sha256!r}, "
        f"size={spec.size})\n"
        "dl.ensure_files([spec], connections=8)\n",
        encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen([sys.executable, str(child)], env=dict(os.environ), creationflags=flags,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            with_state = os.path.exists(spec.dest + ".part.json")
            if with_state:
                try:
                    if _state_total(spec) > 0.4 * SIZE:
                        break
                except (OSError, ValueError, KeyError):
                    pass
            time.sleep(0.05)
        proc.kill()
    finally:
        proc.wait(10)
    time.sleep(0.5)  # let the server notice the dead sockets
    kept = _state_total(spec)
    assert 0.3 * SIZE < kept < SIZE
    server.throttle_bps = 0
    server.reset_counters()
    dl.ensure_files([spec], connections=8)
    assert _file_sha(spec.dest) == server.sha
    assert server.requested == SIZE - kept
    print(f"\nresume after kill: kept {kept} bytes, re-fetched {server.requested}")


def test_truncated_bodies_and_expiring_links(server, tmp_path):
    server.truncate_after = 700 * 1024
    server.expire_every = 25
    spec = _spec(tmp_path, server)
    dl.ensure_files([spec], connections=8)
    assert _file_sha(spec.dest) == server.sha
    assert server.forbidden > 0          # expired links were seen and re-resolved
    assert server.served == SIZE         # every truncated range continued where it stopped


def test_single_connection_hashes_inline_and_resumes(server, tmp_path, monkeypatch):
    server.throttle_bps = 8 * 1024 * 1024
    spec = _spec(tmp_path, server)
    cancel = threading.Event()
    with pytest.raises(DownloadCancelled):
        dl.ensure_files([spec], progress=_cancel_at(0.4, cancel, []), cancel=cancel, connections=1)
    kept = _state_total(spec)
    server.throttle_bps = 0
    server.reset_counters()
    calls = []
    real = dl._hash_file
    monkeypatch.setattr(dl, "_hash_file", lambda *a, **k: calls.append(a) or real(*a, **k))
    dl.ensure_files([spec], connections=1)
    assert _file_sha(spec.dest) == server.sha
    assert server.requested == SIZE - kept
    assert calls == []                   # the hash came from the stream (plus the kept prefix)


def test_sha_mismatch_moves_bad_file_and_retries_once(server, tmp_path):
    spec = _spec(tmp_path, server, sha=hashlib.sha256(b"something else").hexdigest())
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec], connections=8)
    assert "SHA-256" in str(info.value)
    assert not os.path.exists(spec.dest)
    assert os.path.getsize(spec.dest + ".bad") == SIZE
    assert server.requested == 2 * SIZE
    assert not os.path.exists(spec.dest + ".part.json")


def test_wrong_file_at_dest_is_replaced(server, tmp_path):
    spec = _spec(tmp_path, server)
    os.makedirs(os.path.dirname(spec.dest), exist_ok=True)
    with open(spec.dest, "wb") as handle:
        handle.write(b"\0" * SIZE)
    assert not dl.is_file_ready(spec)
    dl.ensure_files([spec])
    assert _file_sha(spec.dest) == server.sha
    assert os.path.getsize(spec.dest + ".bad") == SIZE


def test_remote_change_restarts_cleanly(server, tmp_path):
    server.throttle_bps = 2 * 1024 * 1024
    spec = _spec(tmp_path, server)
    cancel = threading.Event()
    with pytest.raises(DownloadCancelled):
        dl.ensure_files([spec], progress=_cancel_at(0.3, cancel, []), cancel=cancel)
    assert _state_total(spec) > 0
    new_data = os.urandom(SIZE)
    server.set_data(new_data, "etag-2")
    server.throttle_bps = 0
    server.reset_counters()
    new_spec = _spec(tmp_path, server)  # catalog updated to the new sha
    dl.ensure_files([new_spec])
    assert _file_sha(new_spec.dest) == hashlib.sha256(new_data).hexdigest()
    assert server.requested == SIZE      # nothing of the old bytes was trusted


def test_pinned_sha_differs_from_server_fails_fast(server, tmp_path):
    server.set_data(server.data, "a" * 64)   # server advertises an LFS sha that is not the pinned one
    spec = _spec(tmp_path, server, sha="b" * 64)
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec])
    assert "changed" in str(info.value) and server.requested == 0


def test_offline_mode(server, tmp_path, monkeypatch):
    spec = _spec(tmp_path, server)
    dl.ensure_files([spec])
    missing = FileSpec(repo=REPO, path="other.bin", dest=str(tmp_path / "models" / "other.bin"),
                       sha256="", size=123)
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")  # nothing listens there
    server.reset_counters()
    assert dl.ensure_files([spec], offline=True) == [spec.dest]
    os.replace(spec.dest + ".sha256", str(tmp_path / "sidecar.moved"))  # sidecar lost: one local re-hash
    assert dl.ensure_files([spec], offline=True) == [spec.dest]
    assert os.path.exists(spec.dest + ".sha256")
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec, missing], offline=True)
    assert "other.bin" in str(info.value)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(DownloadError):
        dl.ensure_files([missing])
    assert server.heads == 0 and server.requested == 0


def test_cancel_is_fast(server, tmp_path):
    server.throttle_bps = 256 * 1024   # crawling, so reads block
    spec = _spec(tmp_path, server)
    cancel = threading.Event()
    stamp = {}

    def fire():
        time.sleep(1.5)
        stamp["set"] = time.monotonic()
        cancel.set()

    threading.Thread(target=fire, daemon=True).start()
    with pytest.raises(DownloadCancelled):
        dl.ensure_files([spec], cancel=cancel)
    took = time.monotonic() - stamp["set"]
    assert took < 1.2, took
    assert os.path.exists(spec.dest + ".part") and _state_total(spec) > 0
    print(f"\ncancel returned {took * 1000:.0f} ms after the event")


def test_fast_check_never_rehashes(server, tmp_path, monkeypatch):
    spec = _spec(tmp_path, server)
    dl.ensure_files([spec])
    calls = []
    real = dl._hash_file
    monkeypatch.setattr(dl, "_hash_file", lambda *a, **k: calls.append(a) or real(*a, **k))
    for _ in range(3):
        assert dl.is_file_ready(spec)
    assert dl.ensure_files([spec]) == [spec.dest]
    assert calls == []
    st = os.stat(spec.dest)
    os.utime(spec.dest, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    assert not dl.is_file_ready(spec)            # touched: no longer trusted without a hash
    server.reset_counters()
    assert dl.ensure_files([spec]) == [spec.dest]  # one re-hash, no download
    assert len(calls) == 1 and server.requested == 0


def test_unknown_sha_size_only(server, tmp_path):
    spec = _spec(tmp_path, server, sha="", size=0)
    events = []
    dl.ensure_files([spec], progress=events.append)
    assert _file_sha(spec.dest) == server.sha
    assert server.sha in events[-1]["message"]   # computed sha is reported
    assert dl.is_file_ready(spec)


def test_disk_space_check(server, tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda path: usage(10 ** 9, 10 ** 9, 1024 * 1024))
    spec = _spec(tmp_path, server)
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec])
    assert "disk space" in str(info.value) and server.requested == 0


def test_gated_and_missing_messages(server, tmp_path):
    spec = _spec(tmp_path, server)
    server.hub_error = (401, "GatedRepo")
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec])
    assert "gated" in str(info.value)
    server.hub_error = (401, "")
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec])
    assert "HF_TOKEN" in str(info.value)
    server.hub_error = None
    bad = FileSpec(repo="other/repo", path="x.bin", dest=str(tmp_path / "x.bin"), sha256="", size=0)
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([bad])
    assert "not found" in str(info.value)


def test_no_internet_message(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(dl, "HEAD_RETRY_DELAY", 0.01)
    spec = FileSpec(repo=REPO, path=PATH, dest=str(tmp_path / "m.bin"), sha256="", size=10)
    with pytest.raises(DownloadError) as info:
        dl.ensure_files([spec])
    assert "connect" in str(info.value).lower()


def test_parse_selection_and_menu(server, tmp_path):
    assert dl.parse_selection("1,3,5-7", 8) == [0, 2, 4, 5, 6]
    assert dl.parse_selection("all", 3) == [0, 1, 2]
    assert dl.parse_selection(" 2 , 2-3", 3) == [1, 2]
    with pytest.raises(ValueError):
        dl.parse_selection("9", 3)
    with pytest.raises(ValueError):
        dl.parse_selection("x", 3)
    groups = {
        "A": [FileSpec(REPO, PATH, str(tmp_path / "a.bin"), "", 1)],
        "B": [FileSpec(REPO, PATH, str(tmp_path / "b.bin"), "", 2)],
        "C": [FileSpec(REPO, PATH, str(tmp_path / "c.bin"), "", 3)],
    }
    import io

    out = io.StringIO()
    assert dl.menu(groups, download=False, interactive=False, stream=out) == [
        str(tmp_path / n) for n in ("a.bin", "b.bin", "c.bin")]
    answers = iter(["7", "1,3"])
    out = io.StringIO()
    got = dl.menu(groups, download=False, interactive=True, input_fn=lambda prompt: next(answers), stream=out)
    assert got == [str(tmp_path / "a.bin"), str(tmp_path / "c.bin")]
    assert "not between" in out.getvalue()


def test_cli_manifest(server, tmp_path, capsys):
    spec = _spec(tmp_path, server)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"repo": spec.repo, "path": spec.path, "dest": "models/model.bin",
                                     "sha256": spec.sha256, "size": spec.size}]), encoding="utf-8")
    assert dl.main(["--files", str(manifest), "--verify"]) == 1
    assert dl.main(["--files", str(manifest), "--connections", "4"]) == 0
    assert _file_sha(spec.dest) == server.sha
    assert dl.main(["--files", str(manifest), "--verify", "--full"]) == 0
    out = capsys.readouterr().out
    assert "OK" in out and "MB/s" in out


# --------------------------------------------------------------------------- real Hugging Face
# kept between runs (the .prev copies); a temp folder works on Windows and Linux alike
LIVE_DIR = os.environ.get("RMBG_DL_LIVE_DIR") or os.path.join(tempfile.gettempdir(), "rmbg_dl_live_test")


def _online() -> bool:
    if os.environ.get("RMBG_DL_SKIP_LIVE"):
        return False
    import requests

    try:
        requests.head("https://huggingface.co", timeout=5)
        return True
    except requests.RequestException:
        return False


@pytest.mark.skipif(not _online(), reason="no network (or RMBG_DL_SKIP_LIVE set)")
def test_real_huggingface(monkeypatch):
    import requests

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    os.makedirs(LIVE_DIR, exist_ok=True)

    def fresh(path):
        for suffix in ("", ".sha256"):
            if os.path.exists(path + suffix):
                os.replace(path + suffix, path + suffix + ".prev")
        return path

    # 1) small git file, sha unknown -> size-only check and computed sha
    cfg = FileSpec("ZhengPeng7/BiRefNet", "config.json", fresh(os.path.join(LIVE_DIR, "config.json")), "", 0)
    events = []
    dl.ensure_files([cfg], progress=events.append)
    assert os.path.getsize(cfg.dest) > 0
    print(f"\nconfig.json: {events[-1]['message']}")

    # 2) ~170 MB LFS file pinned to the API's LFS sha
    info = requests.get("https://huggingface.co/api/models/ZhengPeng7/BiRefNet_lite?blobs=true", timeout=30).json()
    entry = next(s for s in info["siblings"] if s["rfilename"] == "model.safetensors")
    sha, size = entry["lfs"]["sha256"], entry["lfs"]["size"]
    dest = os.path.join(LIVE_DIR, "BiRefNet_lite_model.safetensors")
    spec = FileSpec("ZhengPeng7/BiRefNet_lite", "model.safetensors", fresh(dest), sha, size)

    written = {"n": 0}
    real_write = dl._Transfer._write

    def counting_write(self, handle, offset, data, hasher=None):
        real_write(self, handle, offset, data, hasher)
        written["n"] += len(data)

    monkeypatch.setattr(dl._Transfer, "_write", counting_write)

    # 2a) uninterrupted, 8 connections: throughput
    started = time.monotonic()
    dl.ensure_files([spec], connections=8)
    elapsed = time.monotonic() - started
    full_rate = size / elapsed / 1e6
    assert _file_sha(dest) == sha
    print(f"BiRefNet_lite model.safetensors {size / 1e6:.1f} MB in {elapsed:.2f} s = {full_rate:.1f} MB/s "
          f"(8 connections, including HEAD and SHA-256 verify)")

    # 2b) cancel halfway, then resume; count the bytes fetched after the resume
    fresh(dest)
    written["n"] = 0
    cancel = threading.Event()
    with pytest.raises(DownloadCancelled):
        dl.ensure_files([spec], progress=_cancel_at(0.5, cancel, []), cancel=cancel, connections=8)
    kept = _state_total(spec)
    first = written["n"]
    written["n"] = 0
    started = time.monotonic()
    dl.ensure_files([spec], connections=8)
    resumed = written["n"]
    assert resumed == size - kept, (resumed, size, kept)
    assert _file_sha(dest) == sha
    print(f"interrupted at {kept / size * 100:.1f}% ({kept} bytes kept, {first} written before cancel); "
          f"resume fetched {resumed} bytes = size - kept exactly, in {time.monotonic() - started:.2f} s; "
          f"sha256 {sha[:16]}... matches the HF API LFS sha")
