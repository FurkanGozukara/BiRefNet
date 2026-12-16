# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/flow_soma/surface.py (template, _hand, fit_surface, skin_block); scipy RBFInterpolator replaced by the same thin-plate-spline system in numpy
"""Calibrated SOMA MID surface for a FlowHMR Native77 pose (the RGB MoCap preview skin), without scipy.

fit_surface(bind, template_path) deforms the SOMA-X template skin (SOMA_template_rig.usda, sha256 pinned) to the actor's
bind joints; skin_frames(...) poses it with the same world deltas RGB MoCap's preview uses (joint transforms unchanged).
"""
import hashlib
import json
from pathlib import Path

import numpy as np



class _Skeleton:
    """The calibrated skeleton module, imported on first use (it needs the configured calibration pack)."""

    def __getattr__(self, name):
        from . import skeleton
        return getattr(skeleton, name)


sk = _Skeleton()
TEMPLATE_SHA256 = "a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856"
_CACHE = {}


def _array(text, key):
    # Only the pinned, single-line arrays in the template are supported.
    return text.split(" " + key + " = [", 1)[1].split("]", 1)[0]


def _numbers(text, key, width):
    raw = _array(text, key).replace("(", "").replace(")", "")
    return np.array(raw.split(","), dtype=np.float64).reshape(-1, width)


def _names(text, key):
    return [n.rsplit("/", 1)[-1] for n in json.loads("[" + _array(text, key) + "]")]


def template(path):
    """Template skin in the pelvis-centred calibration T pose: base (V,3), weights (V,77), faces (F,3)."""
    key = str(Path(path).resolve())
    if key in _CACHE:
        return _CACHE[key]
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"Unsupported SOMA template: {path}")
    text = data.decode("utf8")
    from .assets import extra
    faces = np.asarray(extra("soma_faces"))
    order = _names(text, "joints")
    transforms = _numbers(text, "bindTransforms", 16).reshape(-1, 4, 4)
    native = sk.tr(transforms[[order.index(n) for n in sk.names]])
    left, _, right = np.linalg.svd(native[:, :3, :3])
    axes = left @ right
    centers = native[:, :3, 3] * .01
    mesh = text.split("def Mesh", 1)[1]
    points = _numbers(mesh, "points", 3) * .01
    # The output rig has no separate procedural twist drivers.
    joints = [sk.names.index(n.split("Twist")[0]) for n in _names(mesh, "skel:joints")]
    indices = np.array(_array(mesh, "primvars:skel:jointIndices").split(","), dtype=np.int64)
    ids = np.asarray(joints)[indices.reshape(len(points), -1)]
    values = np.array(_array(mesh, "primvars:skel:jointWeights").split(","), dtype=np.float64).reshape(ids.shape)
    weights = np.zeros((len(points), len(sk.names)))
    np.add.at(weights, (np.arange(len(points))[:, None], ids), values)
    if (points.shape != (18056, 3) or faces.shape != (36108, 3)
            or weights.min() < 0 or not np.allclose(weights.sum(1), 1, atol=1e-4)):
        raise ValueError("Invalid SOMA skin")
    weights /= weights.sum(1, keepdims=True)
    base = np.zeros_like(points)
    for j in range(len(sk.names)):
        use = weights[:, j] > 0
        base[use] += weights[use, j, None] * ((points[use] - centers[j]) @ axes[j] @ sk.T[j].T + sk.B[j])
    for array in (base, weights, faces):
        array.setflags(write=False)
    _CACHE.clear()
    _CACHE[key] = (base, weights, faces)
    return base, weights, faces


def _tps_kernel(x, y):
    r = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = r * r * np.log(r)
    k[r == 0] = 0.0
    return k


def rbf(source, values, smoothing):
    """Thin-plate-spline interpolant with a linear polynomial term and diagonal smoothing; the same linear system as
    scipy.interpolate.RBFInterpolator(source, values, smoothing=smoothing) with its default kernel and degree."""
    y = np.asarray(source, np.float64)
    d = np.asarray(values, np.float64)
    p = len(y)
    mins, maxs = y.min(0), y.max(0)
    shift, scale = (maxs + mins) / 2, (maxs - mins) / 2
    scale[scale == 0.0] = 1.0

    def poly(x):
        return np.hstack((np.ones((len(x), 1)), (x - shift) / scale))

    lhs = np.zeros((p + 4, p + 4))
    lhs[:p, :p] = _tps_kernel(y, y) + smoothing * np.eye(p)
    lhs[:p, p:] = poly(y)
    lhs[p:, :p] = poly(y).T
    rhs = np.zeros((p + 4, d.shape[1]))
    rhs[:p] = d
    coef = np.linalg.solve(lhs, rhs)

    def evaluate(x):
        x = np.asarray(x, np.float64)
        return _tps_kernel(x, y) @ coef[:p] + poly(x) @ coef[p:]
    return evaluate


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _hand(base, skin, weights, bind, wrist):
    # Pin the wrist and smoothly fit the hand, excluding internal palm helpers.
    side = np.sign(sk.B[wrist, 0])
    ids = np.flatnonzero((base[:, 0] - sk.B[wrist, 0]) * side > -.06)
    local = base[ids] - sk.B[wrist]
    pins = np.array([(x * side, y, z) for x in (-.06, -.02, 0.) for y in (0., .03, -.03) for z in (0., .035, -.035)])
    digits = [i for i in range(wrist + 1, wrist + 25) if not sk.names[i].endswith("1") or "Thumb" in sk.names[i]]
    source = np.vstack((pins, sk.B[digits] - sk.B[wrist]))
    target = np.vstack((pins, bind[digits] - bind[wrist]))
    fitted = bind[wrist] + local + rbf(source, target - source, .00028)(local)
    # Keep finger cross sections rigid while allowing changes in segment length.
    for first in range(wrist + 1, wrist + 22, 5):
        influence = weights[ids, first:first + 4].sum(1)
        for i in range(first, first + 3):
            old = sk.B[i + 1] - sk.B[i]
            new = bind[i + 1] - bind[i]
            axis = sk.unit(old)
            cross = np.cross(axis, sk.unit(new))
            rel = base[ids] - sk.B[i]
            t = rel @ axis
            radial = rel - t[:, None] * axis
            turn = np.cross(cross, radial)
            radial += turn + np.cross(cross, turn) / max(1e-8, 1 + axis @ sk.unit(new))
            point = bind[i] + np.outer(t / sk.norm(old), new) + radial
            weight = influence * np.clip((t + .009) / .018, 0, 1)
            if i == first:
                weight *= np.clip(t / .032, 0, 1)
            fitted += (point - fitted) * weight[:, None]
    skin[ids] += np.clip((local[:, 0] * side + .06) / .08, 0, 1)[:, None] * (fitted - skin[ids])


def fit_surface(bind, template_path):
    """Rest skin (V,3) for this actor's bind joints, dense weights (V,77) and faces (F,3)."""
    base, original, faces = template(template_path)
    anchors = sk.m[[0, 4, 5, 7, 8, 10, 11, 15, 16, 17, 18, 19, 20, 21]]
    delta = bind - sk.B
    loc, shift = list(sk.B[anchors]), list(delta[anchors])
    for j in (0, 4, 5, 7, 8, 15, 16, 17, 18, 19, 20, 21):
        for axis in ((0, 2) if j <= 15 else (1, 2)):
            for sign in (-1, 1):
                loc.append(sk.B[sk.m[j]] + sign * np.eye(3)[axis] * (.095 if j in (0, 15) else .045))
                shift.append(delta[sk.m[j]])
    for j in sk.shoulders:
        loc.append(sk.B[j] * [.4, 1., 1.])
        shift.append(delta[j] * [.4, 1., 1.])
    skin = base + rbf(np.array(loc), np.array(shift), .0004)(base)
    for wrist in sk.m[[20, 21]]:
        _hand(base, skin, original, bind, wrist)
    # Preserve the native head shape above the collar. Only its rigid pose changes.
    height = base[:, 1]
    collar = _smooth((height - sk.B[sk.neck, 1] + .053) / .098)
    skin += collar[:, None] * (base + delta[sk.neck] - skin)
    weights = original.copy()
    skull = _smooth(weights[:, sk.region[2:]].sum(1) / .72)
    skull = np.maximum(skull, _smooth((height - .548) / .050))
    skull = np.maximum(skull, _smooth((base[:, 2] - .066) / .034) * _smooth((height - .501) / .033))
    keep = np.maximum(weights[:, sk.region].sum(1), _smooth((height - .464) / .070))
    weights[:, sk.region] = 0
    rest = weights.sum(1)
    weights *= np.divide(1 - keep, rest, out=np.zeros_like(rest), where=rest > 1e-12)[:, None]
    weights[:, sk.neck] = keep * (1 - skull)
    weights[:, sk.head] = keep * skull
    if not np.isfinite(skin).all() or not np.allclose(weights.sum(1), 1):
        raise ValueError("Invalid calibrated SOMA surface")
    return skin, weights, faces


def skin_block(skin, weights, bind, pos, rot):
    """World deltas rotate each skin point about its calibrated pivot. pos (t,77,3), rot (t,77,3,3) -> (t,V,3)."""
    shift = pos - sk.apply(rot, bind)
    transforms = np.concatenate((rot, shift[..., None]), axis=-1)
    blend = weights @ transforms.swapaxes(0, 1).reshape(len(bind), -1)
    blend = blend.reshape(len(skin), len(pos), 3, 4)
    points = np.einsum("vtij,vj->tvi", blend[..., :3], skin) + blend[..., 3].swapaxes(0, 1)
    if not np.isfinite(points).all():
        raise ValueError("Invalid SOMA surface frame")
    return np.ascontiguousarray(points, dtype=np.float32)


def skin_frames(skin, weights, bind, pos, rot, out=None, block=32, cancel=None):
    """All frames into out (T,V,3) float32, block by block."""
    T = len(pos)
    out = np.empty((T, len(skin), 3), np.float32) if out is None else out
    for a in range(0, T, block):
        if cancel is not None and cancel():
            return None
        out[a:a + block] = skin_block(skin, weights, bind, pos[a:a + block], rot[a:a + block])
    return out
