# Source: github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/source_bvh.py
# (continuous_angles, write_channels) and mocap/bone_overlay.py (reference_frame); reformatted, logic unchanged.
"""BVH channel writing and the zero-roll +Y bone reference frame shared by the BVH / FBX exporters."""
import numpy as np


def continuous_angles(angles):
    """Choose equivalent Euler triples without changing any keyed rotation.

    angles: (T, 3) or (T, ..., 3); the trailing tracks are processed together (same result as one by one).
    """
    a = np.array(angles, dtype=np.float64, copy=True)
    previous = np.zeros(a.shape[1:])
    two_pi = 2 * np.pi
    for t in range(len(a)):
        x = a[t].copy()
        y = x.copy()
        y[..., 0] += np.pi
        y[..., 1] = np.pi - y[..., 1]
        y[..., 2] += np.pi
        x += two_pi * np.round((previous - x) / two_pi)
        y += two_pi * np.round((previous - y) / two_pi)
        keep = np.linalg.norm(x - previous, axis=-1) <= np.linalg.norm(y - previous, axis=-1)
        a[t] = np.where(keep[..., None], x, y)
        previous = a[t]
    return a


def write_channels(path, names, parents, rest, ends, roots, angles, orders, fps, *, exclusive=False):
    """Write the hierarchy and precomputed Euler channels in depth-first order."""
    order = []
    lines = ['HIERARCHY']

    def visit(j, depth):
        pad = '  ' * depth
        order.append(j)
        parent = parents[j]
        lines.extend([pad + ('ROOT ' if parent < 0 else 'JOINT ') + names[j], pad + '{'])
        offset = rest[j] if parent < 0 else rest[j] - rest[parent]
        lines.append(pad + '  OFFSET ' + ' '.join(f'{v:.9f}' for v in offset))
        lines.append(pad + '  CHANNELS ' + ('6 Xposition Yposition Zposition ' if parent < 0 else '3 ')
                     + ' '.join(c + 'rotation' for c in orders[j]))
        children = np.flatnonzero(parents == j)
        for c in children:
            visit(int(c), depth + 1)
        if not len(children):
            lines.extend([pad + '  End Site', pad + '  {',
                          pad + '    OFFSET ' + ' '.join(f'{v:.9f}' for v in ends[j]), pad + '  }'])
        lines.append(pad + '}')

    visit(0, 0)
    lines.extend(['MOTION', f'Frames: {len(roots)}', f'Frame Time: {1 / fps:.10f}'])
    with open(path, 'x' if exclusive else 'w', encoding='ascii') as f:
        f.write('\n'.join(lines) + '\n')
        for root, angle in zip(roots, angles):
            f.write(' '.join(f'{v:.9f}' for v in np.r_[root, angle[order].reshape(-1)]) + '\n')


def reference_frame(delta):
    """Zero-roll +Y bone frame in the BVH's own coordinate system.

    Blender creates BVH edit bones before applying the import axis conversion.
    A shortest-arc rotation from +Y reproduces that reference frame; constructing
    a frame from the animated direction would discard the committed bone roll.
    """
    direction = np.asarray(delta, dtype=np.float64) / np.linalg.norm(delta)
    x, y, z = direction
    transverse = np.hypot(x, z)
    # Match the stable, symmetric reference used at the -Y singularity.
    if transverse <= 2.5e-4 and y < 0:
        return np.diag([-1., -1., 1.])
    if transverse < 1e-12:
        return np.diag([-1., -1., 1.]) if y < 0 else np.eye(3)
    axis = np.array([z, 0., -x]) / transverse
    angle = np.arctan2(transverse, y)
    s = np.sin(angle)
    c = np.cos(angle)
    cross = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    return c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * cross
