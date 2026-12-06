"""The queue survives restarts: queued and running jobs come back, and a paused queue stays paused."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rmbg_app import queue_manager as qmod  # noqa: E402


class FakeWorker:
    def __init__(self, on_event, env=None):
        self.sent = []

    def submit(self, job):
        self.sent.append(job["id"])

    def alive(self):
        return True

    def force_stop(self):
        pass


def _job(jid, status):
    return {"id": jid, "kind": "images", "status": status, "title": jid, "settings": {}, "inputs": ["a.png"],
            "items": [], "msg": "", "created": time.time()}


def _start(monkeypatch, tmp_path, state):
    f = tmp_path / "queue.json"
    f.write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(qmod, "STATE_FILE", f)
    monkeypatch.setattr(qmod, "WorkerClient", FakeWorker)
    return qmod.QueueManager(), f


def test_paused_queue_stays_paused_after_restart(monkeypatch, tmp_path):
    qm, f = _start(monkeypatch, tmp_path, {"paused": True, "jobs": [_job("a", "queued"), _job("b", "running")]})
    assert qm.paused
    assert qm.worker.sent == []
    assert qm.jobs["b"]["status"] == "queued"  # the interrupted job waits again
    qm.set_paused(False)
    assert qm.worker.sent == ["a"]


def test_unpaused_queue_resumes_and_saves_the_pause(monkeypatch, tmp_path):
    qm, f = _start(monkeypatch, tmp_path, {"jobs": [_job("a", "running")]})  # older state files: no "paused"
    assert not qm.paused and qm.worker.sent == ["a"]
    qm.set_paused(True)
    for _ in range(40):  # the saver writes about once a second
        time.sleep(0.1)
        if json.loads(f.read_text(encoding="utf-8")).get("paused") is True:
            break
    assert json.loads(f.read_text(encoding="utf-8"))["paused"] is True
