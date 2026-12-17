"""Native folder pickers for path fields (ported from SECourses Premium Upscaler).

The Tk dialog runs in its own short Python process (never inside Gradio's threads), one at a time. Without a
display (RunPod, Colab, SSH) or tkinter the buttons are hidden and typing paths works as before.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import gradio as gr

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_SCRIPT = r"""
import json, sys
args = json.loads(sys.argv[1])
import tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw()
if args.get("selftest"):
    root.destroy(); sys.stdout.write(json.dumps({"ok": True})); raise SystemExit(0)
root.attributes("-topmost", True); root.update_idletasks(); root.lift(); root.focus_force()
kw = {"parent": root, "title": args["title"]}
if args.get("initialdir"):
    kw["initialdir"] = args["initialdir"]
res = filedialog.askdirectory(mustexist=False, **kw)
root.destroy()
sys.stdout.write(json.dumps({"path": res or ""}))
"""
_lock = threading.Lock()
_available: Optional[bool] = None


def _python() -> str:
    exe = Path(sys.executable)
    if os.name == "nt" and exe.with_name("pythonw.exe").is_file():
        return str(exe.with_name("pythonw.exe"))
    return str(exe)


def _run(args: dict, timeout=None) -> Optional[dict]:
    try:
        cp = subprocess.run([_python(), "-I", "-c", _SCRIPT, json.dumps(args)], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout, creationflags=_NO_WINDOW)
        if cp.returncode != 0:
            return None
        return json.loads((cp.stdout or "").strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def available() -> bool:
    global _available
    if _available is None:
        if any(k in os.environ for k in ("COLAB_GPU", "RUNPOD_POD_ID")) or sys.platform == "darwin":
            _available = False
        elif sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            _available = False
        else:
            r = _run({"selftest": True, "title": ""}, timeout=30)
            _available = bool(r and r.get("ok"))
    return _available


def pick_folder(current: str = "", title: str = "Select a folder") -> str:
    if not available() or not _lock.acquire(blocking=False):
        return current
    try:
        start = ""
        p = Path(str(current or "").strip().strip('"'))
        for c in (p, *p.parents):
            try:
                if str(c) not in ("", ".") and c.is_dir():
                    start = str(c)
                    break
            except OSError:
                continue
        r = _run({"title": title, "initialdir": start})
    finally:
        _lock.release()
    sel = str((r or {}).get("path") or "").strip()
    return os.path.normpath(sel) if sel else current


def folder_field(label: str, value: str = "", placeholder: str = "", info: Optional[str] = None,
                 scale: int = 1) -> gr.Textbox:
    """A Textbox with a 📂 button that opens the native folder picker (hidden when unavailable)."""
    with gr.Row(elem_classes=["rm-path-row"], equal_height=True):
        box = gr.Textbox(value=value, label=label, placeholder=placeholder, info=info, scale=8)
        btn = gr.Button("📂", elem_classes=["rm-pick"], scale=0, min_width=48, visible=available())
    btn.click(lambda cur: pick_folder(cur, f"Select: {label}"), inputs=[box], outputs=[box], queue=False,
              show_progress="hidden")
    return box


def frame_folders_note(items) -> str:
    """' · PNG frames: <b>name</b> (N files)' for each frame-folder output (PNG sequence) of a job's items.

    "All outputs" lists files only and a browser cannot download a folder, so the result line names the folder
    (it sits in the output folder the line already shows)."""
    import html

    notes = []
    for it in items or []:
        for p in (it.get("outputs") or {}).values():
            if p and os.path.isdir(str(p)):
                try:
                    n = sum(1 for e in os.scandir(p) if e.is_file())
                except OSError:
                    continue
                notes.append(f' · PNG frames: <b>{html.escape(Path(p).name)}</b> ({n} files)')
    return "".join(dict.fromkeys(notes))


def open_folder(path: str):
    """Open a folder in the system file manager (Explorer on Windows); creates it first."""
    from ..config import OUTPUTS_DIR

    path = os.path.abspath(path or OUTPUTS_DIR)
    os.makedirs(path, exist_ok=True)
    try:
        if platform.system() == "Windows":
            os.startfile(path)  # noqa: S606
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return gr.Info(f"Opened {path}")
    except Exception as exc:
        return gr.Warning(f"Could not open the folder ({exc}). Path: {path}")


def job_folder(qm, jid: str, output_dir: str, sub: str) -> str:
    """The folder to open for a tab: its last job's own folder (summary output_dir) once that job has finished and
    the folder exists, else the tab's outputs root, <job or settings output folder>/<sub>."""
    from ..config import OUTPUTS_DIR

    j = (qm.get(jid) if (qm is not None and jid) else None) or {}
    done = str((j.get("summary") or {}).get("output_dir") or "")
    if done and os.path.isdir(done):
        return done
    return str(Path(j.get("output_dir") or output_dir or OUTPUTS_DIR) / sub)
