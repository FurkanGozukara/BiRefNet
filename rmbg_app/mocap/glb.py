"""Animated glTF binary (GLB) of SOMA Native77 motion for in-browser playback (gr.Model3D / Babylon.js) and DCC import.

Written with numpy + struct. Per person: a 77-joint skin, one shared animation (joint rotations + Hips translation),
and either the SOMA surface skinned to the joints (needs result.vertices and rig skin weights; the bind mesh comes
from inverse skinning of the first frame) or octahedral bone shapes when no surface is available.
glTF and SOMA native agree: metres, Y up.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .result import MotionResult

_PALETTE = [(0.78, 0.80, 0.84), (0.90, 0.62, 0.38), (0.45, 0.70, 0.90), (0.62, 0.84, 0.52), (0.85, 0.55, 0.80)]
_BONE_COLOR = (0.95, 0.75, 0.15)


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []

    def add(self, array, *, component, kind, target=None, normalized=False, minmax=False):
        array = np.ascontiguousarray(array)
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.data.extend(array.tobytes())
        self.views.append(view)
        count = array.shape[0]
        acc = {"bufferView": len(self.views) - 1, "componentType": component, "count": int(count), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            flat = array.reshape(count, -1)
            acc["min"] = [float(v) for v in flat.min(0)]
            acc["max"] = [float(v) for v in flat.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _quat(matrices):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat().reshape(*matrices.shape[:-2], 4)  # xyzw
    # One hemisphere per track so linear interpolation never takes the long way round.
    if q.ndim == 3:
        flip = np.sum(q[1:] * q[:-1], -1) < 0
        q[1:] *= np.cumprod(np.where(flip, -1., 1.), axis=0)[..., None]
    return q


def _octahedra(rest, parents, ends):
    """Bone shapes in the rest pose: one octahedron per joint, fully weighted to it."""
    from .bvh import reference_frame
    verts, faces, joints = [], [], []
    for j in range(len(parents)):
        children = np.flatnonzero(parents == j)
        delta = rest[children].mean(0) - rest[j] if len(children) else np.asarray(ends[j], float)
        length = float(np.linalg.norm(delta))
        if length < 1e-3:
            delta, length = np.array([0., .02, 0.]), .02
        frame = reference_frame(delta)
        r = .1 * length
        ring = [rest[j] + frame @ np.array([sx * r, .15 * length, sz * r]) for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        base = len(verts)
        verts += [rest[j], rest[j] + delta, *ring]
        for i in range(4):
            a, b = 2 + i, 2 + (i + 1) % 4
            faces += [(base, base + b, base + a), (base + 1, base + a, base + b)]
        joints += [j] * 6
    return np.asarray(verts), np.asarray(faces), np.asarray(joints)


def _flat(vertices, faces):
    """Unshared vertices with face normals (crisp bone shapes)."""
    v = vertices[faces].reshape(-1, 3)
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return v, np.repeat(n, 3, 0), np.arange(len(v)).reshape(-1, 3)


def export_glb(results: list[MotionResult], path, *, mesh: bool = True, skeleton: bool | None = None,
               max_frames: int = 3600, place_at_origin: bool = False, overwrite: bool = True) -> list[Path]:
    """One GLB for all people. mesh: skinned SOMA surface when available; skeleton: bone shapes (default: when there
    is no surface). Frames beyond max_frames are subsampled evenly (timing kept)."""
    from .export import _atomic, bind_mesh, origin_transform, vertex_normals
    buf = _Buffer()
    nodes, meshes, skins, materials, channels, samplers, scene = [], [], [], [], [], [], []
    starts = [int(r.frame_index[0]) if r.frame_index is not None else 0 for r in results]
    origin = min(starts)
    for person, result in enumerate(results):
        result.validate()
        rig = result.rig
        parents = np.asarray(rig.parents, int)
        rest = np.asarray(rig.rest, np.float64)
        world = np.asarray(result.world, np.float64).copy()
        world[:, :, :3, 3] += origin_transform(result, place_at_origin)[:3, 3]
        n = len(world)
        keep = np.unique(np.linspace(0, n - 1, min(n, max_frames)).round().astype(int))
        if result.frame_index is not None and n > 1:
            fi = np.asarray(result.frame_index, np.float64)
            step = max(float(np.median(np.diff(fi))), 1e-9)
            times = (fi - origin) / (result.fps * step)
        else:
            times = np.arange(n) / result.fps
        times = times[keep].astype(np.float32)
        world = world[keep]
        # Joint nodes: rest-local TRS; animation: local rotations of all joints, translation of the root.
        local_rest = np.empty_like(rest)
        local = np.empty_like(world)
        for j, p in enumerate(parents):
            local_rest[j] = rest[j] if p < 0 else np.linalg.inv(rest[p]) @ rest[j]
            local[:, j] = world[:, j] if p < 0 else np.linalg.inv(world[:, p]) @ world[:, j]
        first = len(nodes)
        rest_q = _quat(local_rest[:, :3, :3])
        for j, name in enumerate(rig.names):
            node = {"name": f"{name}" if person == 0 else f"{name}.{person}",
                    "translation": [float(v) for v in local_rest[j, :3, 3]],
                    "rotation": [float(v) for v in rest_q[j]]}
            children = [first + int(c) for c in np.flatnonzero(parents == j)]
            if children:
                node["children"] = children
            nodes.append(node)
        scene.append(first)
        joints_list = list(range(first, first + len(parents)))
        inverse = np.linalg.inv(rest)
        inverse[:, 3] = (0., 0., 0., 1.)  # exact affine row (glTF validators reject rounding noise here)
        ibm = buf.add(inverse.transpose(0, 2, 1).astype(np.float32).reshape(-1, 16), component=5126, kind="MAT4")
        skins.append({"joints": joints_list, "inverseBindMatrices": ibm, "skeleton": first})
        t_acc = buf.add(times, component=5126, kind="SCALAR", minmax=True)
        q = _quat(local[:, :, :3, :3]).astype(np.float32)  # (T, J, 4)
        for j in range(len(parents)):
            out = buf.add(q[:, j], component=5126, kind="VEC4")
            samplers.append({"input": t_acc, "output": out, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": first + j, "path": "rotation"}})
        out = buf.add(local[:, 0, :3, 3].astype(np.float32), component=5126, kind="VEC3")
        samplers.append({"input": t_acc, "output": out, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": first, "path": "translation"}})
        primitives = []
        surface = None
        if mesh and result.vertices is not None and rig.skin_joints is not None and rig.skin_weights is not None:
            from .soma_assets import top_influences
            surface = bind_mesh(result)
            sj, sw = top_influences(np.asarray(rig.skin_joints), np.asarray(rig.skin_weights), 4)
            color = _PALETTE[person % len(_PALETTE)]
            materials.append({"name": f"person{person}", "pbrMetallicRoughness": {
                "baseColorFactor": [*color, 1.], "metallicFactor": 0., "roughnessFactor": .75}, "doubleSided": True})
            v = surface["vertices"].astype(np.float32)
            nrm = vertex_normals(surface["vertices"], surface["faces"]).astype(np.float32)
            w8 = np.round(sw * 255).astype(np.int32)
            w8[:, 0] += 255 - w8.sum(1)  # exact sum 255 after rounding
            sj = np.where(w8 > 0, sj, 0)  # unused slots point at joint 0
            idx_type = (5123, np.uint16) if len(v) < 65536 else (5125, np.uint32)
            primitives.append({"attributes": {
                "POSITION": buf.add(v, component=5126, kind="VEC3", target=34962, minmax=True),
                "NORMAL": buf.add(nrm, component=5126, kind="VEC3", target=34962),
                "JOINTS_0": buf.add(sj.astype(np.uint8), component=5121, kind="VEC4", target=34962),
                "WEIGHTS_0": buf.add(w8.astype(np.uint8), component=5121, kind="VEC4", target=34962, normalized=True)},
                "indices": buf.add(surface["faces"].astype(idx_type[1]).reshape(-1), component=idx_type[0], kind="SCALAR",
                                   target=34963),
                "material": len(materials) - 1})
        if skeleton or (skeleton is None and surface is None):
            ov, of, oj = _octahedra(rest[:, :3, 3], parents, rig.ends)
            fv, fn, ff = _flat(ov, of)
            fj = np.repeat(oj[of.reshape(-1)], 1)
            materials.append({"name": f"bones{person}", "pbrMetallicRoughness": {
                "baseColorFactor": [*_BONE_COLOR, 1.], "metallicFactor": 0., "roughnessFactor": .5}})
            primitives.append({"attributes": {
                "POSITION": buf.add(fv.astype(np.float32), component=5126, kind="VEC3", target=34962, minmax=True),
                "NORMAL": buf.add(fn.astype(np.float32), component=5126, kind="VEC3", target=34962),
                "JOINTS_0": buf.add(np.stack([fj, 0 * fj, 0 * fj, 0 * fj], 1).astype(np.uint8), component=5121,
                                    kind="VEC4", target=34962),
                "WEIGHTS_0": buf.add(np.tile(np.array([255, 0, 0, 0], np.uint8), (len(fv), 1)), component=5121,
                                     kind="VEC4", target=34962, normalized=True)},
                "indices": buf.add(ff.astype(np.uint16).reshape(-1), component=5123, kind="SCALAR", target=34963),
                "material": len(materials) - 1})
        meshes.append({"name": str(result.person.get("label") or f"person{person}"), "primitives": primitives})
        nodes.append({"name": meshes[-1]["name"], "mesh": len(meshes) - 1, "skin": len(skins) - 1})
        scene.append(len(nodes) - 1)
    gltf = {"asset": {"version": "2.0", "generator": "SECourses Cutout Studio mocap"}, "scene": 0,
            "scenes": [{"nodes": scene}], "nodes": nodes, "meshes": meshes, "skins": skins, "materials": materials,
            "animations": [{"name": "Motion", "channels": channels, "samplers": samplers}],
            "accessors": buf.accessors, "bufferViews": buf.views, "buffers": [{"byteLength": len(buf.data)}]}

    def write(tmp):
        blob = json.dumps(gltf, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 4)
        data = bytes(buf.data) + b"\0" * (-len(buf.data) % 4)
        with open(tmp, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(blob) + 8 + len(data)))
            f.write(struct.pack("<I4s", len(blob), b"JSON") + blob)
            f.write(struct.pack("<I4s", len(data), b"BIN\0") + data)
    return [_atomic(path, write, overwrite)]
