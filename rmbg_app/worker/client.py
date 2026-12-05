"""Manages the GPU worker process: start on demand, send jobs, cancel, force stop (kills and restarts)."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
from typing import Callable, Optional

from .worker_main import worker_entry


class WorkerClient:
    def __init__(self, on_event: Callable[[dict], None], env: Optional[dict] = None):
        self.on_event = on_event
        self.env = dict(env or {})
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self.req_q = None
        self.evt_q = None
        self.cancel_evt = None
        self.device = None
        self._lock = threading.Lock()
        self._reader = None
        self._gen = 0

    def alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def start(self):
        with self._lock:
            if self.alive():
                return
            self._gen += 1
            self.req_q = self.ctx.Queue()
            self.evt_q = self.ctx.Queue()
            self.cancel_evt = self.ctx.Event()
            self.proc = self.ctx.Process(target=worker_entry, args=(self.req_q, self.evt_q, self.cancel_evt, self.env),
                                         daemon=True, name="rmbg-gpu-worker")
            self.proc.start()
            gen = self._gen
            self._reader = threading.Thread(target=self._read, args=(gen, self.evt_q, self.proc), daemon=True)
            self._reader.start()

    def _read(self, gen: int, evt_q, proc):
        while True:
            try:
                evt = evt_q.get(timeout=0.5)
            except queue.Empty:
                if not proc.is_alive():
                    if gen == self._gen:
                        self.on_event({"t": "exit", "code": proc.exitcode})
                    return
                continue
            except (EOFError, OSError):
                return
            if evt.get("t") == "ready":
                self.device = evt.get("device")
            try:
                self.on_event(evt)
            except Exception as exc:  # never let a UI bug kill the reader
                print(f"[worker client] event handler error: {exc}", flush=True)

    def submit(self, job: dict):
        self.start()
        self.req_q.put(job)

    def cancel(self):
        if self.cancel_evt is not None:
            self.cancel_evt.set()

    def force_stop(self):
        """Kill the worker at once (frees all VRAM). The next job starts a fresh worker."""
        with self._lock:
            p = self.proc
            self._gen += 1  # the old reader must not report this exit as a crash
            if p is not None and p.is_alive():
                p.kill()
                p.join(timeout=10)
            self.proc = None

    def shutdown(self):
        try:
            if self.alive():
                self.req_q.put(None)
                self.proc.join(timeout=5)
        finally:
            self.force_stop()
