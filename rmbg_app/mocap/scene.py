# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/scene_export.py
# (context(): every take is mapped into the anchor take's world through the shared camera).
"""Several people of one fixed-camera clip in one scene.

Each person is reconstructed in a world of their own (GEM-X starts every person at the origin), so side by side
they overlap. The camera is shared: person i's world goes into person 1's world by
``inv(world_to_cam_1) @ world_to_cam_i`` (the best-fit static cameras), as RGB MoCap does for a people scene. With
``reground`` every moved person is put back on the floor by the engine's rule (5th percentile of the lowest surface
point per frame on y = 0). Cameras are updated so overlays still line up with the source video.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .result import MotionResult


def static_world_to_cam(result: MotionResult) -> np.ndarray:
    """The person's fixed camera: the engine's best fit, else the first per-frame camera."""
    m = result.meta.get("world_to_cam_static")
    if m is not None:
        return np.asarray(m, np.float64)
    w2c = np.asarray(result.camera["world_to_cam"], np.float64)
    return w2c[0] if w2c.ndim == 3 else w2c


def _floor_offset(result: MotionResult, world: np.ndarray, vertices) -> float:
    lowest = (vertices[..., 1] if vertices is not None else world[:, :, 1, 3]).min(1)
    return -float(np.percentile(lowest, 5))


def shared_world(results: list[MotionResult], reground: bool = True) -> list[MotionResult]:
    """Person 2..N moved into person 1's world (new results; the inputs are not changed)."""
    if len(results) < 2:
        return list(results)
    anchor = np.linalg.inv(static_world_to_cam(results[0]))
    out = [results[0]]
    for r in results[1:]:
        move = anchor @ static_world_to_cam(r)
        world = np.einsum("ij,tnjk->tnik", move, np.asarray(r.world, np.float64))
        verts = None
        if r.vertices is not None:
            verts = np.asarray(r.vertices, np.float64) @ move[:3, :3].T + move[:3, 3]
        lift = np.eye(4)
        if reground:
            lift[1, 3] = _floor_offset(r, world, verts)
            world[:, :, 1, 3] += lift[1, 3]
            if verts is not None:
                verts[..., 1] += lift[1, 3]
        total_inv = np.linalg.inv(lift @ move)
        camera = dict(r.camera)
        if "world_to_cam" in camera:
            camera["world_to_cam"] = (np.asarray(camera["world_to_cam"], np.float64) @ total_inv).astype(np.float32)
        meta = dict(r.meta)
        if meta.get("world_to_cam_static") is not None:
            meta["world_to_cam_static"] = (static_world_to_cam(r) @ total_inv).tolist()
        meta["scene_transform"] = (lift @ move).tolist()
        out.append(dataclasses.replace(r, world=world.astype(np.float32),
                                       vertices=None if verts is None else verts.astype(np.float32),
                                       camera=camera, meta=meta))
    return out


def view_radius(results: list[MotionResult], fov_deg: float = 45.0) -> float:
    """Orbit distance (metres) that fits every person's whole motion in a 3D viewer."""
    pts = np.concatenate([np.asarray(r.world, np.float64)[:, :, :3, 3].reshape(-1, 3) for r in results])
    half = 0.5 * float(np.linalg.norm(pts.max(0) - pts.min(0))) + 0.3
    return round(float(max(2.0, half / np.tan(np.radians(fov_deg) / 2))), 2)  # plain float: it goes to the browser


def view_camera(results: list[MotionResult]) -> tuple[float, float, float]:
    """(alpha, beta, radius) of an orbit camera (degrees, metres) that starts where the video camera stood:
    alpha = direction of the source camera around the people, beta = its height angle (kept between 55 and 85
    degrees from straight up so the floor stays readable)."""
    pts = np.concatenate([np.asarray(r.world, np.float64)[:, :, :3, 3].reshape(-1, 3) for r in results])
    center = 0.5 * (pts.max(0) + pts.min(0))
    w2c = static_world_to_cam(results[0])
    eye = -w2c[:3, :3].T @ w2c[:3, 3]
    d = eye - center
    alpha = float(np.degrees(np.arctan2(d[2], d[0])))
    beta = float(np.degrees(np.arccos(np.clip(d[1] / max(np.linalg.norm(d), 1e-9), -1, 1))))
    return round(float(alpha), 1), round(float(min(85.0, max(55.0, beta))), 1), view_radius(results)


def _translated(r: MotionResult, shift: np.ndarray) -> MotionResult:
    move = np.eye(4)
    move[:3, 3] = shift
    world = np.asarray(r.world, np.float64).copy()
    world[:, :, :3, 3] += shift
    verts = None if r.vertices is None else (np.asarray(r.vertices, np.float64) + shift).astype(np.float32)
    inv = np.linalg.inv(move)
    camera = dict(r.camera)
    if "world_to_cam" in camera:
        camera["world_to_cam"] = (np.asarray(camera["world_to_cam"], np.float64) @ inv).astype(np.float32)
    meta = dict(r.meta)
    if meta.get("world_to_cam_static") is not None:
        meta["world_to_cam_static"] = (np.asarray(meta["world_to_cam_static"], np.float64) @ inv).tolist()
    return dataclasses.replace(r, world=world.astype(np.float32), vertices=verts, camera=camera, meta=meta)


def to_origin(results: list[MotionResult]) -> list[MotionResult]:
    """RGB MoCap 'Place at origin' for a whole scene: person 1's first root position goes to X = Z = 0 and everyone
    moves with them (height, facing, travel and the distances between people kept)."""
    if not results:
        return []
    root = np.asarray(results[0].world[0, 0, :3, 3], np.float64)
    if not np.isfinite(root).all():
        raise ValueError("Non-finite initial root")
    shift = np.array([-root[0], 0.0, -root[2]])
    return [_translated(r, shift) for r in results]
