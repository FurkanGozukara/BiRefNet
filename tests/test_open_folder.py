"""📂 Open output folder on every tab that writes files (V1.0 had it on Pictures and Batch only).

Video, Object Studio, Green Screen Keyer and Motion Capture open their last finished job's folder (the job summary's
output_dir), else the tab's outputs root (<output folder>/videos, sam3, keyer, mocap)."""
import os
import platform

import pytest

from rmbg_app.ui import pickers


class Queue:
    def __init__(self, jobs):
        self.jobs = jobs

    def get(self, jid):
        return self.jobs.get(jid)


def test_job_folder_prefers_the_finished_jobs_own_folder(tmp_path):
    done = tmp_path / "out" / "mocap" / "clip_120000"
    done.mkdir(parents=True)
    qm = Queue({"a": {"status": "done", "summary": {"output_dir": str(done)}},
                "run": {"status": "running", "summary": {}},
                "gone": {"status": "done", "summary": {"output_dir": str(tmp_path / "moved_away")}},
                "own": {"status": "running", "output_dir": str(tmp_path / "batch_out")}})
    root = str(tmp_path / "out")
    assert pickers.job_folder(qm, "a", root, "mocap") == str(done)
    # no job yet, a running job, a job whose folder is gone: the tab's outputs root
    assert pickers.job_folder(qm, "", root, "mocap") == os.path.join(root, "mocap")
    assert pickers.job_folder(qm, "missing", root, "videos") == os.path.join(root, "videos")
    assert pickers.job_folder(qm, "run", root, "sam3") == os.path.join(root, "sam3")
    assert pickers.job_folder(qm, "gone", root, "keyer") == os.path.join(root, "keyer")
    assert pickers.job_folder(qm, "own", root, "keyer") == os.path.join(str(tmp_path / "batch_out"), "keyer")
    assert pickers.job_folder(None, "a", root, "videos") == os.path.join(root, "videos")


def test_open_folder_uses_explorer_on_windows_and_the_file_manager_elsewhere(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pickers.gr, "Info", lambda m: ("info", m))
    monkeypatch.setattr(pickers.gr, "Warning", lambda m: ("warn", m))
    monkeypatch.setattr(os, "startfile", lambda p: calls.append(("startfile", p)), raising=False)
    monkeypatch.setattr(pickers.subprocess, "Popen", lambda a, **k: calls.append(tuple(a)))
    target = tmp_path / "new" / "sam3"
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert pickers.open_folder(str(target))[0] == "info" and target.is_dir()  # created first
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    pickers.open_folder(str(target))
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    pickers.open_folder(str(target))
    assert calls == [("startfile", str(target)), ("xdg-open", str(target)), ("open", str(target))]


@pytest.mark.parametrize("tab,sub,eid", [("studio", "sam3", "rm-studio-open"), ("keyer", "keyer", "rm-keyer-open"),
                                         ("mocap", "mocap", "rm-mc-open")])
def test_tab_has_an_open_output_folder_button(tab, sub, eid, tmp_path, monkeypatch):
    import importlib

    import gradio as gr

    from rmbg_app.settings import AppSettings

    mod = importlib.import_module(f"rmbg_app.ui.{tab}")
    done = tmp_path / sub / "job1"
    done.mkdir(parents=True)
    qm = Queue({"j1": {"status": "done", "summary": {"output_dir": str(done)}}})
    opened = []
    monkeypatch.setattr(mod, "open_folder", lambda p: opened.append(p))
    S = {}
    with gr.Blocks() as demo:
        S["output_dir"] = gr.Textbox()
        st = gr.State()
        c = mod.build(S, AppSettings(), lambda *a, **k: gr.HTML(""))
        args = (c, S, qm, lambda vals: AppSettings(), list(S.values()))
        if tab == "mocap":
            mod.wire(*args, st, lambda v: {})
        else:
            mod.wire(*args, gr.State(), st, lambda v: {})
    assert c.open.value == "📂 Open output folder" and c.open.elem_id == eid and "rm-small" in c.open.elem_classes
    dep = next(f for f in demo.fns.values() if any(t[0] == c.open._id and t[1] == "click" for t in f.targets))
    assert [b._id for b in dep.inputs] == [st._id, S["output_dir"]._id]
    dep.fn("j1", str(tmp_path))
    dep.fn("", str(tmp_path))
    assert opened == [str(done), os.path.join(str(tmp_path), sub)]


def test_video_tab_has_an_open_output_folder_button():
    """The Video tab is built in app.py: same label, under the Result card, opening <job> or <output folder>/videos."""
    from pathlib import Path

    src = (Path(pickers.__file__).with_name("app.py")).read_text(encoding="utf-8")
    assert src.count('"📂 Open output folder"') == 2  # Pictures and Video
    i = src.index('video_files = gr.File(label="All outputs"')
    assert src.index('elem_id="rm-video-open"') > i
    assert 'open_folder(job_folder(qm, jid, d, "videos"))' in src
    assert 'inputs=[st_video_job, S["output_dir"]]' in src
