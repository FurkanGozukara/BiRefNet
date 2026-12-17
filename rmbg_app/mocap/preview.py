"""Preview video frames for finished motion: skeleton (and SOMA surface) over the source video, plus a 3D side view.

RGB MoCap's File > Export Preview puts the source video on the left and its OpenGL viewport on the right. Here both
are drawn with numpy / OpenCV / torch (no OpenGL): a small z-buffer triangle rasteriser (torch, CPU or CUDA) for the
surfaces (all people of a view share one z-buffer) and anti-aliased OpenCV lines for the bones. The caller encodes the yielded frames (e.g. VideoOutputs).

Camera contract (MotionResult.camera): K (3,3) pixels for (width, height); world_to_cam (4,4) or (T,4,4) in the
OpenCV convention (x right, y down, z forward), metres.
"""
from __future__ import annotations

from typing import Iterable, Iterator

import cv2
import numpy as np

from . import scene
from .result import MotionResult

_PERSON_COLORS = [(200, 205, 215), (235, 160, 100), (115, 180, 230), (160, 215, 135), (215, 140, 205)]
_LEFT, _RIGHT, _CENTER = (60, 170, 255), (255, 110, 70), (245, 245, 245)
_MINOR = ("Thumb", "Index", "Middle", "Ring", "Pinky", "Eye", "Jaw")


def _even(v: float) -> int:
    return max(2, int(round(v)) // 2 * 2)


class Rasterizer:
    """z-buffer triangle rasteriser in torch (CPU or CUDA).

    Every triangle tests exactly the pixel centres of its clipped bounding box, all triangles of a view in one batch
    (split only when the fragment count exceeds `budget`). Barycentric planes are set up relative to each triangle's
    own box corner so float32 stays exact at any image size. Depth is interpolated linearly in screen space.
    """

    def __init__(self, device=None, budget: int | None = None):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.budget = int(budget or 2_000_000)  # fragments per batch: about 250 MB of temporaries

    def render(self, xy, z, faces, width: int, height: int):
        """xy (V,2) pixel coordinates and z (V,) depths as tensors on self.device, faces (F,3) int64 tensor.

        Returns (face ids (h, w) int64 tensor, -1 = empty, x0, y0) for the covered crop, or None."""
        torch = self.torch
        dev = self.device
        p = xy[faces]  # (F,3,2)
        zf = z[faces]  # (F,3)
        lo, hi = p.min(1).values, p.max(1).values
        x0 = torch.ceil(lo[:, 0] - .5).clamp_(min=0)
        x1 = torch.floor(hi[:, 0] - .5).clamp_(max=width - 1)
        y0 = torch.ceil(lo[:, 1] - .5).clamp_(min=0)
        y1 = torch.floor(hi[:, 1] - .5).clamp_(max=height - 1)
        q = p - torch.stack([x0, y0], 1)[:, None]  # vertices relative to the box corner
        a, b, c = q[:, 0], q[:, 1], q[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        valid = (zf > 1e-3).all(1) & (x1 >= x0) & (y1 >= y0) & (area.abs() > 1e-8)
        ids = torch.nonzero(valid).squeeze(1)
        if ids.numel() == 0:
            return None
        a, b, c, zf, area = a[ids], b[ids], c[ids], zf[ids], area[ids]
        x0, x1, y0, y1 = x0[ids].long(), x1[ids].long(), y0[ids].long(), y1[ids].long()
        inv = 1 / area
        # Barycentric l0, l1 = A*x + B*y + C (l2 = 1 - l0 - l1); depth = P*x + Q*y + R.
        A0, B0, C0 = (b[:, 1] - c[:, 1]) * inv, (c[:, 0] - b[:, 0]) * inv, (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]) * inv
        A1, B1, C1 = (c[:, 1] - a[:, 1]) * inv, (a[:, 0] - c[:, 0]) * inv, (c[:, 0] * a[:, 1] - c[:, 1] * a[:, 0]) * inv
        za, zb, zc = zf[:, 0] - zf[:, 2], zf[:, 1] - zf[:, 2], zf[:, 2]
        coef = torch.stack([A0, B0, C0, A1, B1, C1, za * A0 + zb * A1, za * B0 + zb * B1, zc + za * C0 + zb * C1], 1)
        box_w = x1 - x0 + 1
        counts = box_w * (y1 - y0 + 1)
        cum = counts.cumsum(0)
        first = cum - counts
        total = int(cum[-1])
        cx0, cy0 = int(x0.min()), int(y0.min())
        cw, ch = int(x1.max()) - cx0 + 1, int(y1.max()) - cy0 + 1
        ox, oy = x0 - cx0, y0 - cy0
        zbuf = torch.full((ch * cw,), float("inf"), device=dev)
        fid = torch.full((ch * cw,), -1, dtype=torch.int64, device=dev)
        n_faces = len(ids)
        bounds = [0, n_faces]
        if total > self.budget:
            marks = torch.arange(self.budget, total, self.budget, device=dev)
            bounds = sorted({0, n_faces, *torch.searchsorted(cum, marks).clamp_(1, n_faces).tolist()})
        for s, e in zip(bounds[:-1], bounds[1:]):
            n = int(cum[e - 1] - first[s])
            face = torch.repeat_interleave(torch.arange(s, e, device=dev), counts[s:e], output_size=n)
            local = torch.arange(n, device=dev) + first[s] - first[face]
            width_f = box_w[face]
            lx = local % width_f
            ly = torch.div(local, width_f, rounding_mode="floor")
            X, Y = lx.float() + .5, ly.float() + .5
            k = coef[face]
            l0 = k[:, 0] * X + k[:, 1] * Y + k[:, 2]
            l1 = k[:, 3] * X + k[:, 4] * Y + k[:, 5]
            inside = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
            d = (k[:, 6] * X + k[:, 7] * Y + k[:, 8])[inside]
            face = face[inside]
            pix = ((oy[face] + ly[inside]) * cw + ox[face] + lx[inside])
            zbuf.scatter_reduce_(0, pix, d, reduce="amin")
            win = d <= zbuf[pix]
            fid[pix[win]] = ids[face[win]]
        return fid.view(ch, cw), cx0, cy0


def _project(points, K, w2c):
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[..., 2]
    uv = cam[..., :2] / np.maximum(z, 1e-6)[..., None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z, cam


_LIGHT = np.array([0.3, -0.5, -1.0]) / np.linalg.norm([0.3, -0.5, -1.0])


def _bone_color(name: str):
    return _LEFT if name.startswith("Left") else _RIGHT if name.startswith("Right") else _CENTER


def _draw_skeleton(img, uv, z, names, parents, scale=1.0, fingers=True):
    h, w = img.shape[:2]
    thick = max(1, int(round(2 * scale)))
    for j, p in enumerate(parents):
        if p < 0 or z[j] <= 1e-3 or z[p] <= 1e-3:
            continue
        name = str(names[j])
        small = "Hand" in name and name not in ("LeftHand", "RightHand")
        if small and not fingers:
            continue
        a = tuple(int(round(v * 16)) for v in uv[p])
        b = tuple(int(round(v * 16)) for v in uv[j])
        cv2.line(img, a, b, _bone_color(name), 1 if small else thick, cv2.LINE_AA, shift=4)
    for j in range(len(parents)):
        name = str(names[j])
        if z[j] > 1e-3 and not name.endswith("End") and not any(k in name for k in _MINOR):
            c = tuple(int(round(v * 16)) for v in uv[j])
            cv2.circle(img, c, int(round(2.5 * scale * 16)), _bone_color(str(names[j])), -1, cv2.LINE_AA, shift=4)


def _view_direction(results: list[MotionResult], azimuth_deg: float) -> np.ndarray:
    """Horizontal viewing direction: the source camera's, turned by azimuth_deg about the vertical."""
    forward = np.array([0., 0., -1.])
    src = results[0].camera
    if src.get("world_to_cam") is not None:
        w2c = np.asarray(src["world_to_cam"], float)
        w2c = w2c[0] if w2c.ndim == 3 else w2c
        forward = w2c[2, :3].copy()  # source camera viewing direction in world
    forward[1] = 0
    forward /= max(np.linalg.norm(forward), 1e-9)
    a = np.radians(azimuth_deg)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return rot @ forward


def _look_at(view, center, extent, width, height):
    f = 1.1 * height
    eye = center - view * (extent * 1.15 + 0.6) + np.array([0., 0.3 * extent, 0.])
    z = center - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0., 1., 0.])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([x, y, z])
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    return K, w2c


def _grid(img, K, w2c, floor, center, extent, step=0.5, near=0.05):
    """Floor grid on world-aligned lines (they move under a following camera), clipped at the near plane."""
    half = np.ceil(extent * 2.0 / step) * step
    base = np.round(np.asarray(center)[[0, 2]] / step) * step
    for v in np.arange(-half, half + 1e-9, step):
        for a, b in (((base[0] + v, floor, base[1] - half), (base[0] + v, floor, base[1] + half)),
                     ((base[0] - half, floor, base[1] + v), (base[0] + half, floor, base[1] + v))):
            a, b = np.asarray(a, float), np.asarray(b, float)
            za = (w2c[2, :3] @ a) + w2c[2, 3]
            zb = (w2c[2, :3] @ b) + w2c[2, 3]
            if za < near and zb < near:
                continue
            if za < near:
                a = a + (b - a) * (near - za) / (zb - za)
            elif zb < near:
                b = b + (a - b) * (near - zb) / (za - zb)
            uv, _, _ = _project(np.array([a, b]), K, w2c)
            uv = np.clip(uv, -1e5, 1e5)
            cv2.line(img, tuple(int(c * 16) for c in uv[0]), tuple(int(c * 16) for c in uv[1]), (85, 85, 85), 1,
                     cv2.LINE_AA, shift=4)


def _outward(faces: np.ndarray, vertices: np.ndarray) -> int:
    """+1 / -1 when the surface is closed (every edge shared by exactly two faces) with outward / inward winding,
    0 otherwise (no back-face culling)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if len(faces) == 0 or (counts != 2).any():
        return 0
    v = vertices[faces]
    volume = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum())
    return 1 if volume > 0 else -1 if volume < 0 else 0


def _draw_meshes(img, items, raster: Rasterizer, faces_cache: dict, alpha: float):
    """Rasterise the surfaces of several people into one z-buffer and blend them into img (uint8, in place)."""
    torch = raster.torch
    dev = raster.device
    xy, depth, faces, rgb = [], [], [], []
    offset = 0
    h, w = img.shape[:2]
    for person, result, t, K, w2c in items:
        if person not in faces_cache:
            faces_np = np.asarray(result.rig.faces, np.int64)
            faces_cache[person] = (torch.as_tensor(faces_np, device=dev),
                                   _outward(faces_np, np.asarray(result.vertices[t], np.float64)))
        f, outward = faces_cache[person]
        v = torch.as_tensor(np.asarray(result.vertices[t], np.float32), device=dev)
        R = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=dev)
        T = torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=dev)
        cam = v @ R.T + T
        z = cam[:, 2]
        uv = cam[:, :2] / z.clamp(min=1e-6)[:, None]
        uv = uv * torch.tensor([K[0, 0], K[1, 1]], dtype=torch.float32, device=dev) + torch.tensor(
            [K[0, 2], K[1, 2]], dtype=torch.float32, device=dev)
        tri = cam[f]
        n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if outward:  # closed surface: faces turned away from the camera are always hidden
            front = (n * tri[:, 0]).sum(1) * outward < 0
            f, tri, n = f[front], tri[front], n[front]
        lam = (n @ torch.as_tensor(_LIGHT, dtype=torch.float32, device=dev)).abs() / n.norm(dim=1).clamp(min=1e-12)
        color = torch.tensor(_PERSON_COLORS[person % len(_PERSON_COLORS)], dtype=torch.float32, device=dev)
        rgb.append((0.35 + 0.65 * lam)[:, None] * color)  # double-sided Lambert per face
        xy.append(uv)
        depth.append(z)
        faces.append(f + offset)
        offset += len(v)
    out = raster.render(torch.cat(xy), torch.cat(depth), torch.cat(faces), w, h)
    if out is None:
        return
    fid, x0, y0 = out
    mask = fid >= 0
    colors = torch.cat(rgb)[fid.clamp(min=0)].round_().clamp_(0, 255).to(torch.uint8)
    mask_np, colors_np = mask.cpu().numpy(), colors.cpu().numpy()
    region = img[y0:y0 + mask_np.shape[0], x0:x0 + mask_np.shape[1]]
    if alpha >= 1:
        region[mask_np] = colors_np[mask_np]
    else:
        region[mask_np] = (region[mask_np] * (1 - alpha) + colors_np[mask_np] * alpha).astype(np.uint8)


def _frame_lookup(result: MotionResult) -> dict:
    index = result.frame_index if result.frame_index is not None else np.arange(result.frames)
    return {int(f): t for t, f in enumerate(np.asarray(index))}


def render_preview(frames: Iterable, results: list[MotionResult], *, mode: str = "overlay", size=None,
                   mesh: bool = True, skeleton: bool = True, mesh_alpha: float = 0.55, side_azimuth: float = 90.,
                   follow: bool = True, start: int | None = None, device=None,
                   cpu_threads: int = 8) -> Iterator[np.ndarray]:
    """Yield uint8 RGB preview frames.

    frames: iterable of uint8 RGB (H, W, 3) source frames, or (source_frame_index, frame) pairs; plain frames are
    numbered from ``start`` (default: the first motion frame_index). Each person is drawn on the frames its
    frame_index covers. mode: "overlay" (source + overlay) or "side_by_side" (overlay | 3D side view).
    size: None (source size), an int (longest side) or (width, height) of the overlay panel.
    mesh: draw the SOMA surface when the result has vertices; skeleton: draw the bones.
    side_azimuth: 3D view direction relative to the source camera (90 = from the side); follow: the 3D view follows
    the people (otherwise it frames the whole clip). device: torch device of the rasteriser (default CUDA when
    available). cpu_threads: torch threads while rasterising on the CPU (many threads slow these small ops down
    a lot: 62 threads 1.2 s/frame, 8 threads 0.05 s/frame on auk); process-wide, restored afterwards.
    """
    import torch
    on_cpu = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")).type == "cpu"
    previous = torch.get_num_threads()
    if on_cpu and cpu_threads:
        torch.set_num_threads(min(previous, int(cpu_threads)))
    try:
        yield from _render(frames, results, mode, size, mesh, skeleton, mesh_alpha, side_azimuth, follow, start, device)
    finally:
        if on_cpu and cpu_threads:
            torch.set_num_threads(previous)


def _render(frames, results, mode, size, mesh, skeleton, mesh_alpha, side_azimuth, follow, start, device):
    if mode not in ("overlay", "side_by_side"):
        raise ValueError("mode must be overlay or side_by_side")
    lookups = [_frame_lookup(r) for r in results]
    if start is None:
        start = min(min(lk) for lk in lookups) if lookups else 0
    raster = Rasterizer(device)
    faces_cache = {}
    view_dir = _view_direction(results, side_azimuth) if results else np.array([0., 0., -1.])
    # framing only trusts the frames where each person was seen: while someone is out of the shot the engine
    # fills their motion in, and one far-off filled frame made every frame frame a scene 76 m wide
    seen = [scene.observed(r) for r in results]
    every = scene.valid_points(results) if results else np.zeros((1, 3))
    floor = float(np.percentile(every[:, 1], 0.5))
    body = max(1.0, float(np.percentile(every[:, 1], 99.5)) - floor)
    clip_lo, clip_hi = np.percentile(every, 1, 0), np.percentile(every, 99, 0)
    counter = start
    for item in frames:
        if isinstance(item, tuple):
            index, frame = int(item[0]), item[1]
        else:
            index, frame = counter, item
        counter = index + 1
        frame = np.asarray(frame)
        h0, w0 = frame.shape[:2]
        if size is None:
            w, h = w0, h0
        elif isinstance(size, (int, np.integer)):
            s = size / max(w0, h0)
            w, h = _even(w0 * s), _even(h0 * s)
        else:
            w, h = int(size[0]), int(size[1])
        w, h = _even(w), _even(h)
        panel = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != (w0, h0) else frame.copy()
        canvas = panel
        side = None
        if mode == "side_by_side":
            present = [(r, lk[index], ok) for r, lk, ok in zip(results, lookups, seen) if index in lk]
            visible = [r.joints[t] for r, t, ok in present if ok[t]] or [r.joints[t] for r, t, _ok in present]
            visible = [v[np.isfinite(v).all(1)] for v in visible if np.isfinite(v).any()]
            if follow and visible:
                pts = np.concatenate(visible)
                center = (pts.min(0) + pts.max(0)) / 2
                center[1] = floor + body / 2
                extent = max(body, float(np.linalg.norm((pts.max(0) - pts.min(0))[[0, 2]])))
            else:
                center, extent = (clip_lo + clip_hi) / 2, max(body, float(np.linalg.norm((clip_hi - clip_lo)[[0, 2]])))
            view = _look_at(view_dir, center, extent, w, h)
            side = np.full((h, w, 3), 32, np.uint8)
            _grid(side, view[0], view[1], floor, center, extent)
        overlay_bones = []
        side_bones = []
        meshes = {"overlay": [], "side": []}
        for person, (result, lookup) in enumerate(zip(results, lookups)):
            t = lookup.get(index)
            if t is None:
                continue
            cam = result.camera
            joints = result.joints[t].astype(np.float64)
            targets = []
            if cam.get("K") is not None and cam.get("world_to_cam") is not None:
                K = np.asarray(cam["K"], np.float64).copy()
                cw, ch = float(cam.get("width") or w0), float(cam.get("height") or h0)
                K[0] *= w / cw
                K[1] *= h / ch
                w2c = np.asarray(cam["world_to_cam"], np.float64)
                w2c = w2c[min(t, len(w2c) - 1)] if w2c.ndim == 3 else w2c
                targets.append(("overlay", K, w2c))
            if side is not None:
                targets.append(("side", view[0], view[1]))
            for which, K, w2c in targets:
                if mesh and result.vertices is not None:
                    meshes[which].append((person, result, t, K, w2c))
                if skeleton:
                    uv, z, _ = _project(joints, K, w2c)
                    (overlay_bones if which == "overlay" else side_bones).append((uv, z, result.rig))
        for which, items in meshes.items():
            if items:
                _draw_meshes(canvas if which == "overlay" else side, items, raster, faces_cache,
                             mesh_alpha if which == "overlay" else 1.0)
        out = canvas
        scale = max(w, h) / 1280
        for uv, z, rig in overlay_bones:
            _draw_skeleton(out, uv, z, rig.names, rig.parents, scale)
        if side is not None:
            side_img = side
            for uv, z, rig in side_bones:
                _draw_skeleton(side_img, uv, z, rig.names, rig.parents, scale)
            out = np.concatenate([out, side_img], 1)
        yield out
