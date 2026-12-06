"""The result line names PNG-sequence folders, which "All outputs" (files only) cannot list."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rmbg_app.ui.pickers import frame_folders_note  # noqa: E402


def test_names_frame_folders_once_with_their_count(tmp_path):
    frames = tmp_path / "clip_png"
    frames.mkdir()
    for i in range(3):
        (frames / f"clip_{i:06d}.png").write_bytes(b"x")
    (frames / "sub").mkdir()  # not a frame
    webm = tmp_path / "clip_alpha.webm"
    webm.write_bytes(b"x")
    items = [{"outputs": {"webm_alpha": str(webm)}}, {"outputs": {"png_sequence": str(frames)}},
             {"outputs": {"png_sequence": str(frames)}}, {"outputs": {"png_sequence": str(tmp_path / "gone")}},
             {"outputs": None}, {}]
    note = frame_folders_note(items)
    assert note == " · PNG frames: <b>clip_png</b> (3 files)"


def test_no_folders_no_note(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    assert frame_folders_note([{"outputs": {"greenscreen_mp4": str(f)}}]) == ""
    assert frame_folders_note(None) == ""
