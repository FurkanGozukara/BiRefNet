"""Read the SOMA-X template rig (HF nvidia/SOMA-X @ d281db2d01553f7230c56e764cec00fe27ef23f7, SOMA_template_rig.usda).

Plain-text USDA parsing (no pxr): the 77-joint Native skeleton (Root dropped, Hips first), its bind transforms and the
MID skin mesh (c_skin_mid: 18056 points, up to 11 joint influences per vertex). Used for skinned GLB / FBX surfaces
and for synthetic test motion. Units are converted from centimetres to metres; matrices to column convention.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

TEMPLATE_SHA256 = "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856"


def _array(text: str, attribute: str, start: int = 0, stop: int | None = None) -> tuple[np.ndarray, int]:
    """Numbers of ``attribute = [...]`` inside text[start:stop] (brackets and parentheses ignored)."""
    at = text.index(attribute + " = [", start, stop)
    begin = at + len(attribute) + 4
    end = text.index("]", begin)
    body = re.sub(r"[()]", " ", text[begin:end]).replace(",", " ")
    return np.array(body.split(), dtype=np.float64), end


def _tokens(text: str, attribute: str, start: int = 0, stop: int | None = None) -> list[str]:
    begin = text.index(attribute + " = [", start, stop) + len(attribute) + 4
    end = text.index("]", begin)
    return re.findall(r'"([^"]*)"', text[begin:end])


def read_template(path) -> dict:
    """Return names (77,), parents (77,) int32, bind (77, 4, 4) float64 joint-to-world in metres,
    points (V, 3) float32 metres, skin_joints (V, K) int16 (Native77 indices), skin_weights (V, K) float32."""
    text = Path(path).read_text(encoding="utf-8")
    skel = text.index('def Skeleton "Root"')
    skel_end = text.index("def SkelAnimation", skel)
    joints = _tokens(text, "uniform token[] joints", skel, skel_end)
    bind, _ = _array(text, "uniform matrix4d[] bindTransforms", skel, skel_end)
    bind = bind.reshape(-1, 4, 4).transpose(0, 2, 1).copy()  # USD row-vector matrices -> column convention
    if joints[0] != "Root" or len(joints) != len(bind):
        raise ValueError("Unexpected SOMA template skeleton.")
    paths = joints[1:]
    index = {p: i for i, p in enumerate(paths)}
    names = np.array([p.rsplit("/", 1)[-1] for p in paths])
    parents = np.array([index.get(p.rsplit("/", 1)[0], -1) for p in paths], dtype=np.int32)
    bind = bind[1:]
    bind[:, :3, 3] *= 0.01
    mesh = text.index('def Mesh "c_skin_mid"')
    mesh_end = text.index("def Mesh", mesh + 10)
    points, _ = _array(text, "point3f[] points", mesh, mesh_end)
    ji, _ = _array(text, "int[] primvars:skel:jointIndices", mesh, mesh_end)
    jw, _ = _array(text, "float[] primvars:skel:jointWeights", mesh, mesh_end)
    size = int(re.search(r"elementSize = (\d+)", text[mesh:mesh_end]).group(1))
    mesh_joints = _tokens(text, "uniform token[] skel:joints", mesh, mesh_end)
    # Native77 drops the 32 procedural twist joints (leaves); their skin weights go to the twisted bone.
    keep = np.array(["Twist" not in n for n in names])
    owner = np.arange(len(names))
    owner[~keep] = parents[~keep]
    new_index = np.cumsum(keep) - 1
    remap = new_index[owner[[index[p] for p in mesh_joints]]].astype(np.int16)
    parents = np.where(parents[keep] >= 0, new_index[parents[keep]], -1).astype(np.int32)
    names, bind = names[keep], bind[keep]
    points = (points.reshape(-1, 3) * 0.01).astype(np.float32)
    skin_joints = remap[ji.reshape(-1, size).astype(np.int64)]
    skin_weights = jw.reshape(-1, size).astype(np.float32)
    if (names[0] != "Hips" or parents[0] != -1 or len(names) != 77 or len(skin_joints) != len(points)
            or not keep[owner].all()):
        raise ValueError("Unexpected SOMA template skin.")
    skin_joints, skin_weights = _merge(skin_joints, skin_weights)
    return dict(names=names, parents=parents, bind=bind, points=points,
                skin_joints=skin_joints, skin_weights=skin_weights)


def _merge(joints: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum duplicate joint entries per vertex (after the twist merge), largest first."""
    v, k = joints.shape
    dense = np.zeros((v, int(joints.max()) + 1), np.float32)
    np.add.at(dense, (np.repeat(np.arange(v), k), joints.reshape(-1).astype(np.int64)), weights.reshape(-1))
    order = np.argsort(-dense, axis=1)[:, :k]
    return order.astype(np.int16), np.take_along_axis(dense, order, 1)


def top_influences(joints: np.ndarray, weights: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Keep the k largest influences per vertex, renormalised (glTF uses sets of 4); pads to k columns."""
    if joints.shape[1] < k:
        pad = k - joints.shape[1]
        joints = np.pad(joints, ((0, 0), (0, pad)))
        weights = np.pad(weights, ((0, 0), (0, pad)))
    order = np.argsort(-weights, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(weights, order, 1).astype(np.float32)
    j = np.take_along_axis(joints, order, 1)
    j = np.where(w > 0, j, 0)
    total = w.sum(1, keepdims=True)
    w = np.where(total > 0, w / np.maximum(total, 1e-12), np.eye(k, dtype=np.float32)[0])
    return j.astype(np.int16), w.astype(np.float32)
