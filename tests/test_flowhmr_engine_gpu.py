"""FlowHMR engine GPU smoke test: load the hosted files, reconstruct a short clip, check the MotionResult contract
(skipped without CUDA or the flowhmr files in RMBG_MODELS_DIR/flowhmr, RMBG_FLOWHMR_DIR or dev_work/hosted)."""
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from rmbg_app.engines.flowhmr import Cancelled, FlowHmrEngine
from rmbg_app.mocap.result import MotionResult

HAS_CUDA = torch.cuda.is_available()
DEV = Path(__file__).resolve().parents[2] / "dev_work"
FILES = {"sam3d": "flowhmr_sam3d_body_fp16.safetensors", "flow": "flowhmr_0.46b_fp16.safetensors",
         "calibration": "flowhmr_soma_calibration.npz"}


def _paths():
    dirs = []
    try:
        from rmbg_app.config import MODELS_DIR
        dirs.append(Path(MODELS_DIR) / "flowhmr")
    except Exception:
        pass
    if os.environ.get("RMBG_FLOWHMR_DIR"):
        dirs.insert(0, Path(os.environ["RMBG_FLOWHMR_DIR"]))
    dirs.append(DEV / "hosted/RMBG_BiRefNet/flowhmr")
    for d in dirs:
        if all((d / f).is_file() for f in FILES.values()):
            paths = {k: str(d / f) for k, f in FILES.items()}
            for t in [os.environ.get("RMBG_SOMA_TEMPLATE", ""), d / "SOMA_template_rig.usda",
                      Path.home() / "cutout_mocap/flowhmr/weights/orig/nvidia__SOMA-X/SOMA_template_rig.usda"]:
                if t and Path(t).is_file():
                    paths["soma_template"] = str(t)  # optional: per-frame vertices
                    break
            return paths
    return None


def _clip(n=40):
    """A real clip if the dev media is present (first n frames, its SAM 3.1 boxes), else a synthetic one."""
    for root in (DEV / "mocap_flowhmr/media", Path.home() / "cutout_mocap/flowhmr/media"):
        video, boxes = root / "dancer30.mp4", root / "dancer30_boxes.npz"
        if video.is_file() and boxes.is_file():
            import cv2
            cap = cv2.VideoCapture(str(video))
            frames = []
            while len(frames) < n:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frames) == n:
                return frames, np.load(boxes)["boxes"][:n].astype(np.float32)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(n)]
    return frames, np.tile(np.array([220, 30, 420, 350], np.float32), (n, 1))


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_flowhmr_gpu_smoke(out_dir):
    paths = _paths()
    if paths is None:
        pytest.skip("FlowHMR hosted files not found")
    eng = FlowHmrEngine("cuda", log=print)
    eng.load(paths, precision="fp16")
    frames, boxes = _clip()
    boxes[5] = np.nan  # one frame without the person
    seen = []
    result = eng.reconstruct(lambda: iter(frames), fps=30.0, boxes=boxes, options={"hand_sampling": 4},
                             progress=lambda msg, frac: seen.append(frac))
    T = len(frames)
    assert result.world.shape == (T, 77, 4, 4) and np.isfinite(result.world).all()
    assert result.rig.names[0] == "Hips" and result.rig.faces.shape == (36108, 3)
    R = result.world[..., :3, :3].astype(np.float64)
    assert np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3)).max() < 1e-4
    assert result.camera["mode"] == "static" and result.camera["world_to_cam"].shape == (4, 4)
    assert result.params["rot6d"].shape == (T, 52, 6) and result.params["foot_contacts"].shape == (T, 4)
    if "soma_template" in paths:
        assert result.vertices.shape == (T, 18056, 3) and np.isfinite(result.vertices).all()
        hips = result.world[:, 0, :3, 3]
        assert np.abs(result.vertices.mean(1) - hips).max() < 0.5  # the surface follows the skeleton
    else:
        assert result.vertices is None
    assert seen and seen[-1] == 1.0 and all(b >= a for a, b in zip(seen, seen[1:]))
    path = result.save(out_dir / "flowhmr_smoke.npz")
    back = MotionResult.load(path)
    assert np.allclose(back.world, result.world)
    # Low Memory (CPU block offload) gives the same motion up to batch-size rounding
    low = eng.reconstruct(frames, fps=30.0, boxes=boxes, options={"hand_sampling": 4, "low_memory": True,
                                                                   "vertices": False})
    assert np.abs(low.world[..., :3, 3] - result.world[..., :3, 3]).max() < 0.01
    # cancellation is honoured between frames
    stop = threading.Event()
    stop.set()
    with pytest.raises(Cancelled):
        eng.reconstruct(frames, fps=30.0, boxes=boxes, cancel=stop)
    with pytest.raises(NotImplementedError):
        eng.reconstruct(frames, fps=30.0, boxes=boxes, options={"camera": "moving"})
    eng.unload()
