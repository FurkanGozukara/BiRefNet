"""GEM-X engine GPU smoke test: load the hosted half-precision files, reconstruct a short clip, check the
MotionResult contract (skipped without CUDA or the gemx files in RMBG_MODELS_DIR / dev_work/hosted)."""
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from rmbg_app.engines.gemx import Cancelled, GemxEngine

HAS_CUDA = torch.cuda.is_available()
DEV = Path(__file__).resolve().parents[2] / "dev_work"
FILES = {"detector": "gemx_vitpose77_fp16.safetensors", "pose": "gemx_pose_body_fp16.safetensors",
         "motion": "gemx_motion_native77_fp16.safetensors", "soma": "soma_mid.safetensors"}


def _paths():
    dirs = []
    try:
        from rmbg_app.config import MODELS_DIR
        dirs.append(Path(MODELS_DIR) / "gemx")
    except Exception:
        pass
    if os.environ.get("RMBG_GEMX_DIR"):
        dirs.insert(0, Path(os.environ["RMBG_GEMX_DIR"]))
    dirs.append(DEV / "hosted/RMBG_BiRefNet/gemx")
    for d in dirs:
        if all((d / f).is_file() for f in FILES.values()):
            return {k: str(d / f) for k, f in FILES.items()}
    return None


def _clip(n=24):
    """A real clip if the dev media is present (first n frames), else a synthetic one."""
    for p in (DEV / "mocap_gemx/media/squats_1080p30.mp4", Path.home() / "cutout_mocap/gemx/media/squats_1080p30.mp4"):
        if p.is_file():
            import cv2
            cap = cv2.VideoCapture(str(p))
            frames = []
            while len(frames) < n:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frames) == n:
                h, w = frames[0].shape[:2]
                box = np.array([w * 0.35, h * 0.1, w * 0.65, h * 0.95], np.float32)
                return frames, np.tile(box, (n, 1))
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(n)]
    return frames, np.tile(np.array([200, 40, 440, 350], np.float32), (n, 1))


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_gemx_gpu_smoke():
    paths = _paths()
    if paths is None:
        pytest.skip("GEM-X hosted files not available")
    eng = GemxEngine("cuda", log=lambda m: None)
    eng.load(paths, precision="fp16")
    frames, boxes = _clip()
    boxes[3] = np.nan  # a frame without the person is interpolated
    seen = []
    res = eng.reconstruct(frames, 30.0, boxes=boxes, options={"smoothing": "normal"},
                          progress=lambda m, f: seen.append(f))
    res.validate()
    T = len(frames)
    assert res.world.shape == (T, 77, 4, 4) and res.vertices.shape == (T, 18056, 3)
    assert res.rig.names[0] == "Hips" and res.rig.parents[0] == -1 and res.rig.faces.shape[1] == 3
    assert res.rig.skin_joints.shape == (18056, 8) and np.allclose(res.rig.skin_weights.sum(1), 1, atol=1e-4)
    assert res.camera["world_to_cam"].shape == (T, 4, 4) and res.camera["K"].shape == (3, 3)
    assert res.person["boxes"].shape == (T, 4) and not res.person["observed"][3]
    assert set(res.params) == {"global_orient", "body_pose", "transl", "identity_coeffs", "scale_params"}
    assert np.isfinite(res.vertices).all() and seen[-1] == 1.0 and all(b >= a for a, b in zip(seen, seen[1:]))
    # 5th-percentile lowest surface point on the floor
    assert abs(np.percentile(res.vertices[:, :, 1].min(1), 5)) < 1e-4
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        eng.reconstruct(frames, 30.0, boxes=boxes, cancel=ev)
    eng.unload()
    assert not eng.loaded
