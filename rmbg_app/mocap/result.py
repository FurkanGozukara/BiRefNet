"""Motion capture result: one person's SOMA Native77 motion, the contract between mocap engines and exporters.

Layout follows RGB MoCap's committed GEM-X result (github.com/toyxyz/toyxyz_RGBMocap @ 5aae274, mocap/gemx_result.py):
metres, native Y-up, joint-to-world 4x4 transforms, 77 joints with names[0] == "Hips" and parents[i] < i.
Saved as one .npz without pickles.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

JOINT_COUNT = 77
VERTEX_COUNT = 18056


@dataclass
class SomaRig:
    names: np.ndarray    # (77,) str
    parents: np.ndarray  # (77,) int32, parents[0] == -1
    rest: np.ndarray     # (77, 4, 4) float32 joint-to-world rest transforms for this actor's shape
    ends: np.ndarray     # (77, 3) float32 bone end points (display)
    faces: np.ndarray    # (F, 3) uint32 SOMA MID surface triangles
    skin_joints: np.ndarray | None = None   # (V, K) int16 skin influences (Native77 indices), optional
    skin_weights: np.ndarray | None = None  # (V, K) float32 skin weights (rows sum to 1), optional

    def validate(self):
        n = len(self.names)
        if (self.parents.shape != (n,) or self.parents[0] != -1 or (self.parents[1:] < 0).any()
                or (self.parents[1:] >= np.arange(1, n)).any() or self.rest.shape != (n, 4, 4)
                or self.ends.shape != (n, 3) or self.faces.ndim != 2 or self.faces.shape[1] != 3):
            raise ValueError("Invalid SOMA rig.")
        if (self.skin_joints is None) != (self.skin_weights is None):
            raise ValueError("Skin joints and weights must be given together.")
        if self.skin_joints is not None and (
                self.skin_joints.ndim != 2 or self.skin_weights.shape != self.skin_joints.shape
                or self.skin_joints.min(initial=0) < 0 or self.skin_joints.max(initial=0) >= n
                or not np.isfinite(self.skin_weights).all()):
            raise ValueError("Invalid SOMA skin weights.")


@dataclass
class MotionResult:
    rig: SomaRig
    world: np.ndarray                     # (T, 77, 4, 4) float32 joint-to-world transforms per frame
    fps: float                            # motion rate (frames of `world`)
    vertices: np.ndarray | None = None    # (T, V, 3) float32 evaluated surface, optional
    frame_index: np.ndarray | None = None  # (T,) source video frame index of each motion frame
    params: dict = field(default_factory=dict)   # native engine parameters (numpy arrays), for re-evaluation
    camera: dict = field(default_factory=dict)   # {"mode": "static"|"moving", "K": (3,3), "world_to_cam": (4,4)|(T,4,4), "width", "height"}
    person: dict = field(default_factory=dict)   # {"id": int, "label": str, "boxes": (T,4) xyxy or None}
    meta: dict = field(default_factory=dict)     # engine, version, options, timings (JSON-serialisable)

    @property
    def frames(self) -> int:
        return int(self.world.shape[0])

    @property
    def joints(self) -> np.ndarray:
        """(T, 77, 3) world joint positions."""
        return self.world[:, :, :3, 3]

    def validate(self):
        self.rig.validate()
        n = len(self.rig.names)
        if self.world.ndim != 4 or self.world.shape[1:] != (n, 4, 4) or not np.isfinite(self.world).all():
            raise ValueError("Invalid motion transforms.")
        if self.vertices is not None and (self.vertices.ndim != 3 or len(self.vertices) != self.frames):
            raise ValueError("Invalid surface animation.")
        if (self.vertices is not None and self.rig.skin_joints is not None
                and self.vertices.shape[1] != len(self.rig.skin_joints)):
            raise ValueError("Skin weights do not match the surface.")

    def save(self, path) -> Path:
        path = Path(path)
        arrays = {"rig_names": self.rig.names.astype("U64"), "rig_parents": self.rig.parents.astype(np.int32),
                  "rig_rest": self.rig.rest.astype(np.float32), "rig_ends": self.rig.ends.astype(np.float32),
                  "rig_faces": self.rig.faces.astype(np.uint32), "world": self.world.astype(np.float32),
                  "fps": np.float64(self.fps)}
        if self.rig.skin_joints is not None and self.rig.skin_weights is not None:
            arrays["rig_skin_joints"] = self.rig.skin_joints.astype(np.int16)
            arrays["rig_skin_weights"] = self.rig.skin_weights.astype(np.float32)
        if self.vertices is not None:
            arrays["vertices"] = self.vertices.astype(np.float32)
        if self.frame_index is not None:
            arrays["frame_index"] = np.asarray(self.frame_index, np.int64)
        for group in ("params", "camera", "person"):
            for key, value in getattr(self, group).items():
                if isinstance(value, np.ndarray):
                    arrays[f"{group}__{key}"] = value
        scalars = {g: {k: v for k, v in getattr(self, g).items() if not isinstance(v, np.ndarray)}
                   for g in ("params", "camera", "person")}
        arrays["json"] = np.array(json.dumps({"meta": self.meta, **scalars}, default=_jsonable))
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path) -> "MotionResult":
        with np.load(path, allow_pickle=False) as data:
            d = {k: data[k] for k in data.files}
        extra = json.loads(str(d.pop("json")))
        groups = {g: dict(extra.get(g, {})) for g in ("params", "camera", "person")}
        for key in list(d):
            if "__" in key:
                g, k = key.split("__", 1)
                groups[g][k] = d.pop(key)
        rig = SomaRig(d["rig_names"], d["rig_parents"], d["rig_rest"], d["rig_ends"], d["rig_faces"],
                      d.get("rig_skin_joints"), d.get("rig_skin_weights"))
        return cls(rig=rig, world=d["world"], fps=float(d["fps"]), vertices=d.get("vertices"),
                   frame_index=d.get("frame_index"), meta=extra.get("meta", {}), **groups)


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")
