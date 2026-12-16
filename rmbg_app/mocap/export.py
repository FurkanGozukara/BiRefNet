# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1,
# mocap/gemx_skeleton_export.py (write), mocap/export_options.py (centered_transform); project/receipt plumbing removed.
"""Export SOMA Native77 motion (MotionResult) to BVH, FBX, UE5 mannequin FBX and animated GLB.

All exporters take a list of MotionResult (one per person). BVH / FBX / UE5 write one file per person, as RGB MoCap
does (``name.fbx`` for one person, ``name_<person>.fbx`` for several); GLB puts every person in one scene.
Each function returns the list of written paths.
"""
from __future__ import annotations

import os
import re
import uuid
import warnings
from pathlib import Path

import numpy as np

from .result import MotionResult


# ----------------------------------------------------------------------------------------------- shared helpers

def person_paths(results, path) -> list[Path]:
    """One output path per result: the given path for one person, ``stem_<label>`` for several."""
    path = Path(path)
    if len(results) == 1:
        return [path]
    out, used = [], set()
    for i, r in enumerate(results):
        label = str(r.person.get("label") or f"person{r.person.get('id', i + 1)}")
        label = re.sub(r'[<>:"/\\|?*\s]+', "_", label).strip(" ._") or f"person{i + 1}"
        name, k = label, 2
        while name.lower() in used:
            name, k = f"{label}_{k}", k + 1
        used.add(name.lower())
        out.append(path.with_name(f"{path.stem}_{name}{path.suffix}"))
    return out


def _atomic(path, write, overwrite=True):
    """Call write(tmp_path) and move the finished file into place (no partial outputs)."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.partial{path.suffix}")
    try:
        write(tmp)
    except BaseException as error:  # the hidden .partial file stays for the caller's cleanup policy
        if tmp.exists():
            error.add_note(f"partial output left at {tmp}")
        raise
    os.replace(tmp, path)
    return path


def origin_transform(result: MotionResult, place_at_origin: bool) -> np.ndarray:
    """RGB MoCap 'Place at origin': move the first root position to X=0, Z=0 (height, facing and travel kept)."""
    matrix = np.eye(4)
    if place_at_origin:
        root = result.world[0, 0, :3, 3].astype(float)
        if not np.isfinite(root).all():
            raise ValueError("Non-finite initial root")
        matrix[:3, 3] -= np.array([root[0], 0., root[2]])
    return matrix


def native_frames(result: MotionResult):
    """names, parents, rest positions, rest axes, frames (world rotations relative to the rest axes), world rotations."""
    rig = result.rig
    names = [str(n) for n in rig.names]
    if any(not n.isascii() or any(c.isspace() or c in "{}:\0\1" for c in n) for n in names):
        raise ValueError("Invalid SOMA joint name.")
    parents = np.asarray(rig.parents, int)
    rest = rig.rest[:, :3, 3].astype(float)
    basis = rig.rest[:, :3, :3].astype(float)
    frames = np.asarray(result.world, float).copy()
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite SOMA animation.")
    rotations = frames[:, :, :3, :3].copy()
    for axes in (basis, rotations):
        if (not np.allclose(axes.swapaxes(-1, -2) @ axes, np.eye(3), rtol=0, atol=1e-4)
                or not np.allclose(np.linalg.det(axes), 1., rtol=0, atol=1e-4)):
            raise ValueError("Invalid SOMA rotation basis.")
    # Express every world rotation relative to the corresponding native rest axes.
    frames[:, :, :3, :3] = rotations @ basis.transpose(0, 2, 1)
    return names, parents, rest, basis, frames, rotations


def rest_display(names, parents, rest, ends):
    """FBX display axes per joint (bone tails along local +Y), as RGB MoCap's GEM-X FBX export."""
    from .bvh import reference_frame
    directions = np.asarray(ends, float).copy()
    primary = {"Hips": "Spine1", "Head": "HeadEnd"}
    indices = {name: index for index, name in enumerate(names)}
    for joint, name in enumerate(names):
        children = np.flatnonzero(parents == joint)
        if len(children):
            child = indices.get(primary.get(name))
            tail = rest[child] if child in children else rest[children].mean(axis=0)
            directions[joint] = tail - rest[joint]
    directions[np.linalg.norm(directions, axis=1) < .001] = (0., .02, 0.)
    display = np.stack([reference_frame(direction) for direction in directions])
    tips = np.einsum("nji,nj->ni", display, directions)
    return display, tips


# ----------------------------------------------------------------------------------------------- BVH

def export_bvh(results: list[MotionResult], path, *, place_at_origin: bool = False, leading_rest_frame: bool = False,
               profile: str = "generic", overwrite: bool = True, progress=None) -> list[Path]:
    """Generic / Blender BVH: SOMA Native77 hierarchy, metres, Y up, ZXY channels, native rest offsets.

    Blender import: Scale 1, Forward -Z, Up Y. leading_rest_frame inserts the native rest pose (at the first root
    position) before the motion. profile: only "generic" (RGB MoCap offers no Biped profile for SOMA).
    """
    from scipy.spatial.transform import Rotation
    from .bvh import continuous_angles, write_channels
    if profile != "generic":
        raise ValueError("SOMA BVH supports the Generic / Blender profile only.")
    written = []
    for result, out in zip(results, person_paths(results, path)):
        result.validate()
        names, parents, rest, basis, frames, _ = native_frames(result)
        transform = origin_transform(result, place_at_origin)
        parent = parents[1:]
        positions = frames[:, :, :3, 3]
        world = frames[:, :, :3, :3]
        offsets = positions[:, 1:] - positions[:, parent]
        fixed = np.einsum("tnji,tnj->tni", world[:, parent], offsets)
        if np.max(abs(fixed - (rest[1:] - rest[parent]))) > 2e-5:
            raise ValueError("Non-rigid bone offset in SOMA animation.")
        local = world.copy()
        local[:, 1:] = world[:, parent].swapaxes(-1, -2) @ world[:, 1:]
        roots = positions[:, 0] + transform[:3, 3]
        if leading_rest_frame:
            roots = np.concatenate((roots[:1], roots))
            local = np.concatenate((np.broadcast_to(np.eye(3), (1, len(names), 3, 3)), local))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected")
            angles = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_euler("ZXY").reshape(len(roots), len(names), 3)
        angles = continuous_angles(angles)  # all joints at once (same result as joint by joint)
        ends = np.asarray(result.rig.ends, float)
        written.append(_atomic(out, lambda tmp: write_channels(
            tmp, names, parents, rest, ends, roots, np.degrees(angles), ["ZXY"] * len(names), result.fps),
            overwrite))
        if progress:
            progress(f"BVH written: {out.name}", len(written) / len(results))
    return written


# ----------------------------------------------------------------------------------------------- FBX

def export_fbx(results: list[MotionResult], path, *, rest_pose: str = "native", place_at_origin: bool = False,
               leading_rest_frame: bool = False, include_mesh: bool = False, overwrite: bool = True,
               progress=None) -> list[Path]:
    """Generic / Blender binary FBX 7.4 (pure Python): 77-bone SOMA skeleton + animation, metres, Y up.

    rest_pose: "native" (SOMA bind), "t" (horizontal upper arms) or "a" (arms 54 degrees down); the recorded poses
    and bone lengths are unchanged. leading_rest_frame inserts that rest pose before the motion.
    include_mesh: add the SOMA surface as a skinned mesh (needs rig skin weights and the evaluated vertices).
    Blender import: Scale 1, Automatic Bone Orientation off, Use Pre/Post Rotation on, Ignore Leaf Bones on.
    """
    from .fbx_writer import write as write_fbx
    if rest_pose not in ("native", "t", "a"):
        raise ValueError("rest_pose must be native, t or a")
    written = []
    for result, out in zip(results, person_paths(results, path)):
        result.validate()
        names, parents, rest, basis, frames, _ = native_frames(result)
        transform = origin_transform(result, place_at_origin)
        display, tips = rest_display(names, parents, rest, result.rig.ends)
        mesh = None
        if include_mesh:
            mesh = bind_mesh(result)
        label = str(result.person.get("label") or "SOMA")[:60]
        written.append(_atomic(out, lambda tmp: write_fbx(
            tmp, names, parents, rest, display, display, tips, frames, result.fps, transform=transform,
            rig_name=label, prepend_tpose=leading_rest_frame, expected_bones=len(names),
            rest_pose=None if rest_pose == "native" else rest_pose, mesh=mesh), overwrite))
        if progress:
            progress(f"FBX written: {out.name}", len(written) / len(results))
    return written


def bind_mesh(result: MotionResult, frame: int = 0) -> dict:
    """The person's surface in the rig's rest pose, by inverse skinning of one evaluated frame.

    Needs result.vertices and rig.skin_joints / skin_weights. Returns dict(name, vertices, faces, joints, weights,
    normals) for the FBX / GLB writers (vertices in the rest pose, metres).
    """
    rig = result.rig
    if result.vertices is None or rig.skin_joints is None or rig.skin_weights is None:
        raise ValueError("The surface mesh needs the evaluated vertices and the SOMA skin weights in the result.")
    skin = np.asarray(result.world[frame], float) @ np.linalg.inv(np.asarray(rig.rest, float))
    joints = np.asarray(rig.skin_joints, np.int64)
    weights = np.asarray(rig.skin_weights, np.float64)
    m = np.einsum("vk,vkij->vij", weights, skin[joints])
    posed = np.asarray(result.vertices[frame], np.float64)
    vertices = np.linalg.solve(m[:, :3, :3], (posed - m[:, :3, 3])[..., None])[..., 0]
    faces = np.asarray(rig.faces, np.int64)
    return dict(name=str(result.person.get("label") or "SOMA") + "_surface", vertices=vertices, faces=faces,
                joints=joints, weights=weights, normals=vertex_normals(vertices, faces))


def vertex_normals(vertices, faces):
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
