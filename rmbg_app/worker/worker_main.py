"""GPU worker process entry point (started with multiprocessing 'spawn')."""
from __future__ import annotations

import os
import threading
import time


def _device_info() -> dict:
    import torch

    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, total_gb=round(p.total_memory / 2**30, 1), cc=f"{p.major}.{p.minor}")
        try:
            from ..engines.int8_convrot import int8_supported

            info["int8"] = int8_supported()[0]
        except Exception:
            info["int8"] = False
        try:
            import sageattention  # noqa: F401

            info["sage"] = True
        except Exception:
            info["sage"] = False
    return info


def worker_entry(req_q, evt_q, cancel_evt, env: dict):
    os.environ.update({k: str(v) for k, v in (env or {}).items()})
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import warnings

    # read-only views of decoded images are only read, never written: the notice is noise in the console
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    busy = {"on": False}

    def emit(evt: dict):
        try:
            evt_q.put(evt)
        except Exception:
            pass

    def heartbeat():
        import torch

        while True:
            time.sleep(1.0)
            if busy["on"] and torch.cuda.is_available():
                try:
                    free, total = torch.cuda.mem_get_info()
                    emit({"t": "gpu", "alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
                          "used_gb": round((total - free) / 2**30, 2), "total_gb": round(total / 2**30, 1)})
                except Exception:
                    pass

    def parent_watch():
        """Exit when the app process is gone (killed, crashed, pod restart), so no orphan keeps holding VRAM."""
        import multiprocessing as mp

        parent = mp.parent_process()
        start_ppid = os.getppid()
        while True:
            time.sleep(2.0)
            try:
                gone = (parent is not None and not parent.is_alive()) or (os.name != "nt" and os.getppid() != start_ppid)
            except Exception:
                gone = False
            if gone:
                os._exit(0)

    threading.Thread(target=parent_watch, daemon=True).start()
    try:
        import torch  # noqa: F401

        from .runner import Runner

        emit({"t": "ready", "pid": os.getpid(), "device": _device_info()})
        threading.Thread(target=heartbeat, daemon=True).start()
        runner = Runner(emit, cancel_evt)
        while True:
            job = req_q.get()
            if job is None:
                break
            busy["on"] = True
            try:
                runner.run(job)
            finally:
                busy["on"] = False
    except Exception as exc:  # pragma: no cover - start-up failure
        import traceback

        emit({"t": "fatal", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
