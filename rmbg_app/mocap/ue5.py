# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/ue5_fbx.py,
# mocap/ue5_reference.py and mocap/ue5_fbx_scene.py: the Blender scene step is replaced by fbx_writer.write_local().
"""UE5 Manny / Quinn retarget FBX: stock mannequin skeleton (89 bones, centimetres, Z up) + baked animation.

Reference rigs: rmbg_app/mocap/data/ue5_mannequin/reference.json (RGB MoCap third_party/ue5_mannequin, 35,878 bytes,
sha256 4e133ce1...3a27). Optional skinned meshes (manny.npz / quinn.npz, derived from the UE 5.7.4 Third Person
template by RGB MoCap) are looked up in ``assets_dir`` (default <models>/mocap/ue5_mannequin).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .result import MotionResult

TARGETS = ("manny", "quinn")
REFERENCE = Path(__file__).with_name("data") / "ue5_mannequin" / "reference.json"
MESH_SHA256 = {"manny.npz": "0b74c554a3d59daf4b6999b6b13a25674f0d0af9e763508af727b63ffd542139",
               "quinn.npz": "6ba9cc87276c7c02644fb038af6d8daf3de66fd1ab9d77ededa2e3930cd1244c"}
# Blender's Z-up right-handed coordinates differ from Unreal by a Y reflection (RGB MoCap ue5_fbx.py).
_UNREAL_TO_FILE = np.diag([1., -1., 1.])
# Blender's FBX export with forward -Y / up Z (RGB MoCap's settings) turns the scene 180 degrees about Z
# (axis_conversion from Blender's +Y forward). Writing the same rotation keeps our file identical in Unreal.
_EXPORT_TURN = np.diag([-1., -1., 1.])


@lru_cache(maxsize=1)
def load_profiles() -> dict:
    from .ue5_retarget import target_rig
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if data.get("version") != 1 or set(data["profiles"]) != set(TARGETS):
        raise ValueError("Invalid mannequin reference.")
    return {target: target_rig(data["profiles"][target]) for target in TARGETS}


def default_assets_dir() -> Path:
    from ..config import MODELS_DIR
    return Path(MODELS_DIR) / "mocap" / "ue5_mannequin"


def _skin(target: str, assets_dir, names) -> dict:
    path = Path(assets_dir or default_assets_dir()) / f"{target}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"The {target.title()} mesh is missing ({path}). Download the UE5 mannequin meshes "
                                "or export the skeleton only.")
    with np.load(path, allow_pickle=False) as d:
        vertices, faces = d["vertices"].astype(np.float64), d["triangles"].astype(np.int64)
        normals, uv = d["normals"].astype(np.float64), d["uv"].astype(np.float64)
        pairs, weights = d["indices"].astype(np.int64), d["weights"].astype(np.float64)
    per_vertex = np.bincount(pairs[:, 0], minlength=len(vertices))
    k = int(per_vertex.max())
    order = np.lexsort((-weights, pairs[:, 0]))
    pairs, weights = pairs[order], weights[order]
    slot = np.arange(len(pairs)) - np.repeat(np.cumsum(per_vertex) - per_vertex, per_vertex)
    joints = np.zeros((len(vertices), k), np.int64)
    w = np.zeros((len(vertices), k))
    joints[pairs[:, 0], slot] = pairs[:, 1]
    w[pairs[:, 0], slot] = weights
    turn = _EXPORT_TURN  # mesh sits at the scene root: same export turn as the skeleton root
    return dict(name=f"SKM_{target.title()}_Simple", vertices=vertices @ turn.T, faces=faces, normals=normals @ turn.T,
                uv=uv, joints=joints, weights=w)


def retarget_result(result: MotionResult, target: str = "manny", *, in_place: bool = False):
    """Parent-local mannequin tracks (Unreal centimetres): (rig, local_positions (T,J,3), local_rotations (T,J,3,3))."""
    from .export import native_frames
    from .ue5_retarget import retarget
    if target not in TARGETS:
        raise ValueError("Choose manny or quinn as the UE5 target.")
    names, parents, rest, basis, frames, rotations = native_frames(result)
    rig = load_profiles()[target]
    tip_local = np.einsum("nji,nj->ni", basis, np.asarray(result.rig.ends, float))
    local_p, local_r = retarget(names, rest, basis, frames[:, :, :3, 3], rotations, rig,
                                in_place=in_place, source_tip_local=tip_local)
    return rig, local_p, local_r


def export_ue5(results: list[MotionResult], path, *, target: str = "manny", include_mesh: bool = False,
               in_place: bool = False, assets_dir=None, overwrite: bool = True, progress=None) -> list[Path]:
    """UE5 mannequin FBX per person (stock Manny / Quinn bind pose, the take's frame rate and frame count).

    in_place: remove horizontal travel from the root bone (Root Motion otherwise). include_mesh: add the skinned
    Simple mesh (geometry, normals, UVs, skin weights; assign materials in Unreal).
    Unreal: with an existing SK_Mannequin import animation only and pick that skeleton; with include_mesh import as a
    Skeletal Mesh with Import Animations on.
    """
    from .export import _atomic, person_paths
    from .fbx_writer import write_local
    written = []
    B = _UNREAL_TO_FILE
    for result, out in zip(results, person_paths(results, path)):
        result.validate()
        if result.frames < 2:
            raise ValueError("UE5 mannequin export needs at least two motion frames.")
        rig, local_p, local_r = retarget_result(result, target, in_place=in_place)
        rest_local = np.tile(np.eye(4), (len(rig.names), 1, 1))
        rest_local[:, :3, :3] = B @ rig.rotations @ B
        rest_local[:, :3, 3] = rig.positions @ B
        rotations = B @ local_r @ B
        translations = local_p @ B
        Z = _EXPORT_TURN
        rest_local[0, :3, :3] = Z @ rest_local[0, :3, :3]
        rest_local[0, :3, 3] = Z @ rest_local[0, :3, 3]
        rotations[:, 0] = Z @ rotations[:, 0]
        translations[:, 0] = translations[:, 0] @ Z.T
        moving = [j for j in range(len(rig.names))
                  if np.abs(translations[:, j] - rest_local[j, :3, 3]).max() > 1e-4]
        mesh = _skin(target, assets_dir, rig.names) if include_mesh else None
        written.append(_atomic(out, lambda tmp: write_local(
            tmp, list(rig.names), rig.parents, rest_local, rotations, translations, result.fps,
            rig_name="root", animated_translation=moving, mesh=mesh, axis_system="z_up", unit=1.), overwrite))
        if progress:
            progress(f"UE5 FBX written: {out.name}", len(written) / len(results))
    return written
