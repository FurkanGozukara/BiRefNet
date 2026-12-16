# Vendored from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/flow_soma/motion.py
"""Numerical FlowHMR to SOMA-X binding. All world positions are in meters."""
import numpy as np

from . import skeleton as sk
from .morph import revised, settings
from .prior import assemble


def convert(rot6d, shapes, pelvis_world, *, rotation=None, offset=None):
    r, shape, pelvis = (np.asarray(x, dtype=np.float64) for x in (rot6d, shapes, pelvis_world))
    if r.ndim != 3 or r.shape[1:] != (52, 6) or not len(r):
        raise ValueError('Expected a non-empty sequence of 52 six-dimensional rotations')
    if shape.shape != (1, 16) or pelvis.shape != (len(r), 3):
        raise ValueError('Invalid clip shape or pelvis dimensions')
    basis = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    delta = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    if not all(np.isfinite(x).all() for x in (r, shape, pelvis, basis, delta)):
        raise ValueError('Non-finite FlowHMR input')
    if (basis.shape != (3, 3) or delta.shape != (3,) or
            not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7) or np.linalg.det(basis) < 0):
        raise ValueError('Invalid rigid placement')
    g = sk.world(r)
    if not np.allclose(sk.tr(g) @ g, np.eye(3), atol=1e-7):
        raise ValueError('Degenerate FlowHMR rotation')
    g = basis @ g
    root = pelvis @ basis.T + delta
    clip = {'shapes': shape}
    vectors = revised(assemble(None, clip), clip, settings)
    bind, positions, rotations = sk.build(vectors, g, root)
    if not all(np.isfinite(v).all() for v in (bind, positions, rotations)):
        raise ValueError('Non-finite SOMA pose')
    if not np.allclose(rotations[:, sk.m], g, atol=1e-8, rtol=0):
        raise ValueError('SOMA rotation mapping failed')
    parents = sk.q[1:]
    rigid = sk.apply(rotations[:, parents], bind[1:] - bind[parents])
    if not np.allclose(positions[:, 1:] - positions[:, parents], rigid, atol=1e-7, rtol=0):
        raise ValueError('Non-rigid SOMA pose')
    return dict(names=np.asarray(sk.names), parents=sk.q.copy(), mapping=sk.m.copy(),
                bind=bind, basis=sk.T.copy(), positions=positions, rotations=rotations)


def display_tails(bind, parents):
    """Short terminal markers for display only, without extra pose channels."""
    tails = np.zeros_like(bind)
    leaves = np.setdiff1d(np.arange(len(bind)), parents)
    tails[leaves] = .4 * (bind[leaves] - bind[parents[leaves]])
    return tails


