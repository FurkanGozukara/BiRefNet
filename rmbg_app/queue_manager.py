"""Persistent job queue feeding the GPU worker one job at a time.

The UI adds jobs (single image, files, folder, video, compare, download) and reads `snapshot()` through a cheap
poller; every change bumps `version` so the browser refreshes only when something happened.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

from .config import STATE_DIR
from .worker.client import WorkerClient

STATE_FILE = Path(STATE_DIR) / "queue.json"
FINISHED = ("done", "cancelled", "error", "interrupted")
KIND_LABEL = {"images": "Images", "folder": "Folder", "video": "Video", "compare": "Compare", "download": "Download",
              "unload": "Unload", "subject": "Subject",
              "sam_find": "SAM find", "sam_run": "SAM 3.1", "ck_preview": "Keyer preview", "ck_run": "Keyer",
              "mocap": "Motion capture"}


class QueueManager:
    def __init__(self, env: Optional[dict] = None):
        self.jobs: "OrderedDict[str, dict]" = OrderedDict()
        self.lock = threading.RLock()
        self.version = 0
        self.paused = False
        self.running_id: Optional[str] = None
        self.gpu: dict = {}
        self.device: Optional[dict] = None
        self.worker_state = "stopped"
        self.logs: List[str] = []
        self.worker = WorkerClient(self._on_event, env=env)
        self._dirty = False
        self._save_lock = threading.Lock()
        self._state_file = STATE_FILE  # bound once: a saver thread never writes to a file another instance owns
        self._load()
        threading.Thread(target=self._saver, daemon=True).start()
        if any(j["status"] == "queued" for j in self.jobs.values()):
            self._dispatch()  # resume jobs restored from the last session

    # ------------------------------------------------------------------ persistence
    def _load(self):
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.paused = bool(data.get("paused", False))  # a paused queue stays paused after a restart
        for j in data.get("jobs", []):
            if j.get("status") == "running":
                j["status"] = "queued"  # resume what was running when the app closed
                j["msg"] = "Resumed after restart"
            self.jobs[j["id"]] = j

    def _saver(self):
        while True:
            time.sleep(1.0)
            if self._dirty:
                self._write_state()

    def _write_state(self):
        with self._save_lock:  # the saver thread and set_paused may write at the same moment
            self._dirty = False
            with self.lock:
                keep = [dict(j, items=j.get("items", [])[-50:]) for j in self.jobs.values()]
                paused = self.paused
            try:
                tmp = self._state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps({"paused": paused, "jobs": keep[-300:]}, indent=1), encoding="utf-8")
                os.replace(tmp, self._state_file)
            except OSError:
                pass

    def _changed(self):
        self.version += 1
        self._dirty = True

    # ------------------------------------------------------------------ API
    def add(self, kind: str, settings: dict, title: str = "", inputs: Optional[List[str]] = None,
            input_dir: str = "", output_dir: str = "", models: Optional[List[str]] = None,
            precisions: Optional[List[str]] = None, front: bool = False, model: str = "",
            extra: Optional[dict] = None) -> str:
        """``extra``: job-only data that is not a setting (video trim range, subject clicks, preview flags)."""
        jid = time.strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:5]
        job = {"id": jid, "kind": kind, "title": title or KIND_LABEL.get(kind, kind), "status": "queued",
               "created": time.time(), "started": None, "finished": None, "frac": 0.0, "msg": "Waiting",
               "eta": None, "total": len(inputs or []), "done": 0, "items": [], "error": "", "summary": {},
               "settings": settings, "inputs": list(inputs or []), "input_dir": input_dir, "output_dir": output_dir,
               "models": list(models or []), "precisions": precisions, "model": model or settings.get("model", ""),
               "extra": dict(extra or {})}
        with self.lock:
            self.jobs[jid] = job
            if front:
                self.jobs.move_to_end(jid, last=False)
            self._changed()
        self._dispatch()
        return jid

    def cancel(self, jid: str):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return
            if j["status"] == "running":
                j["msg"] = "Cancelling after the current step..."
                self.worker.cancel()
            elif j["status"] == "queued":
                j["status"] = "cancelled"
                j["msg"] = "Cancelled before start"
            self._changed()

    def cancel_running(self):
        if self.running_id:
            self.cancel(self.running_id)

    def force_stop(self):
        """Kill the worker now (frees VRAM instantly); the running job is marked cancelled."""
        with self.lock:
            rid = self.running_id
            self.worker.force_stop()
            self.worker_state = "stopped"
            if rid and rid in self.jobs:
                j = self.jobs[rid]
                j.update(status="cancelled", msg="Force stopped", finished=time.time())
            self.running_id = None
            self.gpu = {}
            self._changed()
        self._dispatch()

    def remove(self, jid: str):
        with self.lock:
            j = self.jobs.get(jid)
            if j and j["status"] != "running":
                del self.jobs[jid]
                self._changed()

    def move(self, jid: str, delta: int):
        with self.lock:
            ids = list(self.jobs)
            if jid not in ids:
                return
            i = ids.index(jid)
            k = max(0, min(len(ids) - 1, i + delta))
            ids.insert(k, ids.pop(i))
            self.jobs = OrderedDict((x, self.jobs[x]) for x in ids)
            self._changed()

    def retry(self, jid: str):
        with self.lock:
            j = self.jobs.get(jid)
            if j and j["status"] in FINISHED:
                j.update(status="queued", msg="Waiting", frac=0.0, done=0, error="", items=[], started=None,
                         finished=None, eta=None)
                self._changed()
        self._dispatch()

    def clear_finished(self):
        with self.lock:
            for jid in [k for k, j in self.jobs.items() if j["status"] in FINISHED]:
                del self.jobs[jid]
            self._changed()

    def set_paused(self, paused: bool):
        with self.lock:
            self.paused = bool(paused)
            self._changed()
        self._write_state()  # a pause must survive a crash or a closed console right after the click
        self._dispatch()

    def get(self, jid: str) -> Optional[dict]:
        with self.lock:
            j = self.jobs.get(jid)
            return dict(j) if j else None

    def log_tail(self, n: int = 200) -> str:
        with self.lock:
            return "\n".join(self.logs[-n:])

    def snapshot(self) -> dict:
        with self.lock:
            rows = [{k: j.get(k) for k in ("id", "kind", "title", "status", "frac", "msg", "eta", "total", "done",
                                           "error", "created", "started", "finished", "model")}
                    for j in self.jobs.values()]
            run = self.jobs.get(self.running_id) if self.running_id else None
            return {"version": self.version, "paused": self.paused, "running": self.running_id,
                    "worker": self.worker_state, "gpu": dict(self.gpu), "device": self.device, "rows": rows,
                    "current": None if run is None else {k: run.get(k) for k in (
                        "id", "title", "frac", "msg", "eta", "total", "done", "status", "phase", "dl")},
                    "queued": sum(1 for r in rows if r["status"] == "queued")}

    # ------------------------------------------------------------------ worker plumbing
    def _dispatch(self):
        with self.lock:
            if self.paused or self.running_id is not None:
                return
            nxt = next((j for j in self.jobs.values() if j["status"] == "queued"), None)
            if nxt is None:
                return
            nxt.update(status="running", started=time.time(), msg="Starting", frac=0.0)
            self.running_id = nxt["id"]
            if not self.worker.alive():
                self.worker_state = "starting"
            self._changed()
            job = {k: nxt.get(k) for k in ("id", "kind", "settings", "inputs", "input_dir", "output_dir", "models",
                                           "precisions", "model", "extra")}
        self.worker.submit(job)

    def _on_event(self, evt: dict):
        t = evt.get("t")
        restart = t == "done" and bool(evt.get("restart_worker"))
        with self.lock:
            if t == "ready":
                self.device = evt.get("device")
                self.worker_state = "ready"
            elif t == "gpu":
                self.gpu = {k: evt.get(k) for k in ("alloc_gb", "used_gb", "total_gb")}
                self.version += 1
                return
            elif t == "log":
                self.logs.append(evt.get("msg", ""))
                self.logs = self.logs[-1000:]
                j = self.jobs.get(evt.get("job") or "")
                if j and j["status"] == "running" and str(evt.get("msg", "")).startswith("["):
                    j["last_log"] = evt["msg"]
            elif t == "fatal":
                self.logs.append("WORKER FAILED TO START: " + str(evt.get("error")))
                self.worker_state = "error"
            elif t == "exit":
                rid = self.running_id
                self.worker_state = "stopped"
                if rid and rid in self.jobs and self.jobs[rid]["status"] == "running":
                    self.jobs[rid].update(status="error", finished=time.time(),
                                          error=f"The GPU worker stopped unexpectedly (exit code {evt.get('code')}).",
                                          msg="Worker crashed")
                self.running_id = None
            else:
                j = self.jobs.get(evt.get("job") or "")
                if j is None:
                    return
                if t == "state":
                    j.update(msg=evt.get("msg", ""), frac=evt.get("frac", 0.0), eta=evt.get("eta"),
                             phase=evt.get("phase"))
                    if evt.get("total"):
                        j["total"] = evt["total"]
                    if evt.get("done") is not None:
                        j["done"] = evt["done"]
                    self.worker_state = "busy"
                elif t == "dl":
                    j["dl"] = {k: evt.get(k) for k in ("file", "done_bytes", "total_bytes", "speed_bps", "eta_s", "index",
                                                       "count")}
                    done, tot = evt.get("done_bytes") or 0, evt.get("total_bytes") or 0
                    sp = (evt.get("speed_bps") or 0) / 1e6
                    name = os.path.basename(str(evt.get("file") or ""))
                    verb = "Verifying (SHA-256)" if evt.get("phase") == "verify" else "Downloading"
                    j["msg"] = f"{verb} {name}: {done / 1e9:.2f}/{tot / 1e9:.2f} GB at {sp:.0f} MB/s"
                    j["frac"] = (done / tot) if tot else 0.0
                    j["phase"] = "download"
                elif t == "item":
                    item = {k: evt.get(k) for k in ("index", "total", "input", "outputs", "matte", "seconds", "model",
                                                    "label", "precision", "candidates", "found", "exports", "screen",
                                                    "coverage")}
                    j.setdefault("items", []).append(item)
                    j["items"] = j["items"][-500:]
                    j["done"] = evt.get("index", j.get("done", 0))
                elif t == "done":
                    st = evt.get("status", "done")
                    j.update(status=st, finished=time.time(), summary=evt.get("summary") or {},
                             error=evt.get("error", ""), frac=1.0 if st == "done" else j.get("frac", 0.0), eta=None)
                    j["msg"] = {"done": "Finished", "cancelled": "Cancelled", "error": "Failed"}.get(st, st)
                    if evt.get("trace"):
                        self.logs.append(evt["trace"])
                    if self.running_id == j["id"]:
                        self.running_id = None
                    self.worker_state = "ready"
            if restart:
                self.worker_state = "stopped"
            self._changed()
        if restart:
            # the worker ends itself after a CUDA error: stop it now so the next job starts a fresh worker
            self.worker.force_stop()
        if t in ("done", "exit", "ready"):
            self._dispatch()

    def shutdown(self):
        self.worker.shutdown()
