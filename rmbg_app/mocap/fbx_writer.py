# Source: github.com/toyxyz/toyxyz_RGBMocap @ 5aae274434c49b8d85554a9645a1adf967abcef1, mocap/fbx_writer.py
# (write/_arm_bind/_element/_property kept; app helpers inlined; added: optional skinned mesh, ObjectType definitions,
# write_local() for parent-local tracks such as the UE5 mannequin).
"""Small binary FBX 7.4 skeleton/animation writer (pure Python, no SDK or Blender).

Node defaults carry the registered rest pose; PreRotation carries its axes.
Humanoid takes animate Hips translation. End markers preserve terminal lengths.
An optional skinned mesh (Geometry + Skin + Clusters) can ride on the skeleton.
"""
import struct
import warnings
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from .bvh import continuous_angles

TICKS = 46186158000
# Mean upper-arm depression in Epic's two MetaHuman DNA Calibration body binds (RGB MoCap export_options.py).
FBX_A_POSE_DEGREES = 54


def node(name, *props, children=()):
    return name, props, children


def prop(name, kind, *values, flags=''):
    subtype = {'int': 'Integer', 'double': 'Number'}.get(kind, '')
    if kind in ('int', 'enum', 'bool'):
        values = tuple(np.int32(v) for v in values)
    return node('P', name, kind, subtype, flags, *values)


def properties(*items):
    return node('Properties70', children=items)


def _property(value):
    if isinstance(value, str):
        raw = value.encode('utf-8')
        return b'S' + struct.pack('<I', len(raw)) + raw
    if isinstance(value, bytes):
        return b'R' + struct.pack('<I', len(value)) + value
    if isinstance(value, (bool, np.bool_)):
        return b'C' + struct.pack('<?', value)
    if isinstance(value, np.int32):
        return b'I' + struct.pack('<i', value)
    if isinstance(value, (int, np.integer)):
        return b'L' + struct.pack('<q', value)
    if isinstance(value, (float, np.floating)):
        return b'D' + struct.pack('<d', value)
    value = np.ascontiguousarray(value)
    codes = {np.dtype('int64'): b'l', np.dtype('int32'): b'i', np.dtype('float64'): b'd', np.dtype('float32'): b'f'}
    if value.dtype not in codes:
        raise ValueError('Unsupported FBX array')
    raw = zlib.compress(value.tobytes(), 1)
    return codes[value.dtype] + struct.pack('<III', value.size, 1, len(raw)) + raw


def _element(out, item):
    name, props, children = item
    name = name.encode('ascii')
    start = out.tell()
    out.write(b'\0' * 13 + name)
    prop_start = out.tell()
    for value in props:
        out.write(_property(value))
    prop_size = out.tell() - prop_start
    for child in children:
        _element(out, child)
    if children:
        out.write(b'\0' * 13)
    end = out.tell()
    if end >= 2**32:
        raise ValueError('FBX exceeds the 4 GiB format limit; split the clip')
    out.seek(start)
    out.write(struct.pack('<IIIB', end, len(props), prop_size, len(name)))
    out.seek(end)


def _euler(matrix):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Rotation.from_matrix(matrix).as_euler('xyz', degrees=True)


def validate_name(value):
    value = str(value).strip()
    if not value or any(ord(c) < 32 for c in value) or len(value.encode('utf-8')) > 60:
        raise ValueError('Invalid rig name (1-60 UTF-8 bytes, no control characters).')
    return value


def validate_transform(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all() or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid export transform')
    rotation = value[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-4):
        raise ValueError('Export transform must be rigid, without scale changes')
    return value


def _arm_bind(names, parents, rest, basis, rest_pose):
    """Rotate each arm subtree while leaving parent-relative translations fixed."""
    if rest_pose not in ('a', 't'):
        raise ValueError('Unknown FBX rest pose.')
    target = np.radians(-FBX_A_POSE_DEGREES if rest_pose == 'a' else 0.)
    positions, axes = rest.copy(), basis.copy()
    defaults = {}
    indices = {name: index for index, name in enumerate(names)}
    for side in ('Left', 'Right'):
        arm, elbow = indices.get(side + 'Arm'), indices.get(side + 'ForeArm')
        if arm is None or elbow is None or parents[elbow] != arm:
            raise ValueError('FBX rest pose requires named upper arms and forearms.')
        direction = rest[elbow] - rest[arm]
        horizontal = np.hypot(direction[0], direction[2])
        if horizontal < 1e-10 and abs(direction[1]) < 1e-10:
            raise ValueError('FBX rest pose requires a nonzero upper-arm length.')
        # Tilt about a horizontal axis perpendicular to the arm's heading.
        # Use the anatomical outward direction when the arm is vertical.
        axis = (np.array((-direction[2], 0., direction[0])) / horizontal if horizontal >= 1e-10
                else np.array((0., 0., 1. if side == 'Left' else -1.)))
        rotation = Rotation.from_rotvec(axis * (target - np.arctan2(direction[1], horizontal))).as_matrix()
        subtree = np.zeros(len(parents), dtype=bool)
        subtree[arm] = True
        for joint in range(arm + 1, len(parents)):
            subtree[joint] = subtree[parents[joint]]
        positions[subtree] = (rest[subtree] - rest[arm]) @ rotation.T + rest[arm]
        axes[subtree] = rotation @ basis[subtree]
        defaults[arm] = basis[arm].T @ axes[arm]
    return positions, axes, defaults


def _mesh_nodes(mesh, bone_ids, bind_matrices, link):
    """Geometry + Model(Mesh) + Skin + Clusters for a mesh bound to the skeleton (all matrices column convention).

    mesh: name, vertices (V,3) in the bind pose, faces (F,3), joints (V,K) int, weights (V,K) float,
    optional normals (V,3), uv (V,2).
    """
    name = mesh['name']
    vertices = np.asarray(mesh['vertices'], np.float64)
    faces = np.asarray(mesh['faces'], np.int64)
    polygon = faces.astype(np.int32).copy()
    polygon[:, 2] = -polygon[:, 2] - 1
    layers = []
    geometry = [node('Vertices', vertices.reshape(-1)), node('PolygonVertexIndex', polygon.reshape(-1)),
                node('GeometryVersion', np.int32(124))]
    normals = mesh.get('normals')
    corners = 3 * len(faces)
    if normals is not None:
        mapping = 'ByPolygonVertex' if len(normals) == corners and len(normals) != len(vertices) else 'ByVertice'
        geometry.append(node('LayerElementNormal', np.int32(0), children=[
            node('Version', np.int32(101)), node('Name', ''), node('MappingInformationType', mapping),
            node('ReferenceInformationType', 'Direct'), node('Normals', np.asarray(normals, np.float64).reshape(-1))]))
        layers.append(node('LayerElement', children=[node('Type', 'LayerElementNormal'), node('TypedIndex', np.int32(0))]))
    uv = mesh.get('uv')
    if uv is not None:
        geometry.append(node('LayerElementUV', np.int32(0), children=[
            node('Version', np.int32(101)), node('Name', 'UVMap'), node('MappingInformationType', 'ByPolygonVertex'),
            node('ReferenceInformationType', 'IndexToDirect'), node('UV', np.asarray(uv, np.float64).reshape(-1)),
            node('UVIndex', (np.arange(corners, dtype=np.int32) if len(uv) == corners and len(uv) != len(vertices)
                             else faces.astype(np.int32).reshape(-1)))]))
        layers.append(node('LayerElement', children=[node('Type', 'LayerElementUV'), node('TypedIndex', np.int32(0))]))
    if layers:
        geometry.append(node('Layer', np.int32(0), children=[node('Version', np.int32(100)), *layers]))
    gid, mid, sid = 7000, 7001, 7002
    objects = [node('Geometry', gid, name + '\0\1Geometry', 'Mesh', children=geometry),
               node('Model', mid, name + '\0\1Model', 'Mesh', children=[
                   node('Version', np.int32(232)), properties(), node('Shading', True), node('Culling', 'CullingOff')]),
               node('Deformer', sid, 'Skin\0\1Deformer', 'Skin', children=[
                   node('Version', np.int32(101)), node('Link_DeformAcuracy', 50.)])]
    link(gid, mid)
    link(sid, gid)
    joints = np.asarray(mesh['joints'], np.int64)
    weights = np.asarray(mesh['weights'], np.float64)
    for j, bone in enumerate(bone_ids):
        hit = (joints == j) & (weights > 0)
        index = np.flatnonzero(hit.any(1))
        if not len(index):
            continue
        value = (weights * hit).sum(1)[index]
        cid = 7100 + j
        bind = np.asarray(bind_matrices[j], np.float64)
        objects.append(node('Deformer', cid, f'Cluster{j}\0\1SubDeformer', 'Cluster', children=[
            node('Version', np.int32(100)), node('UserData', '', ''), node('Indexes', index.astype(np.int32)),
            node('Weights', value), node('Transform', np.linalg.inv(bind).T.reshape(-1)),
            node('TransformLink', bind.T.reshape(-1))]))
        link(cid, sid)
        link(int(bone), cid)
    return objects, mid


def _definitions(objects, curve_nodes):
    counts = {}
    for item in objects:
        counts[item[0]] = counts.get(item[0], 0) + 1
    counts['AnimationCurveNode'] = curve_nodes
    counts['AnimationCurve'] = 3 * curve_nodes
    types = [node('ObjectType', 'GlobalSettings', children=[node('Count', np.int32(1))])]
    types += [node('ObjectType', kind, children=[node('Count', np.int32(n))]) for kind, n in counts.items()]
    return node('Definitions', children=[node('Version', np.int32(100)), node('Count', np.int32(sum(counts.values()) + 1)),
                                          *types])


# The FBX SDK (Unreal Engine, Maya, Unity) checks the footer id against the top-level FileId / CreationTime records
# ("File is corrupted" without them); these are the fixed pair Blender's exporter writes with this same footer.
FILE_ID = bytes.fromhex('28b32aebb624ccc2bfc8b02aa92bfcf1')
CREATION_TIME = '1970-01-01 10:00:00:000'
CREATOR = 'SECourses Cutout Studio'
# FBX GlobalSettings TimeMode of the standard rates (14 = custom, read with CustomFrameRate); Unreal's Interchange
# importer refuses a custom 30 fps take ("not compatible with import frame-rate").
TIME_MODES = {120.: 1, 100.: 2, 60.: 3, 50.: 4, 48.: 5, 30.: 6, 25.: 10, 24.: 11}
TIME_MODE_CUSTOM = 14


def time_mode(fps) -> int:
    """GlobalSettings TimeMode of an export frame rate: the standard enum, else custom (14)."""
    for rate, mode in TIME_MODES.items():
        if abs(float(fps) - rate) < 1e-6:
            return mode
    return TIME_MODE_CUSTOM


def _header(out, fps, stop, up_axis=1, front_axis=2, front_sign=1, coord_sign=1, unit=100.):
    out.write(b'Kaydara FBX Binary  \0\x1a\0' + struct.pack('<I', 7400))
    _element(out, node('FBXHeaderExtension', children=[node('FBXHeaderVersion', np.int32(1003)),
                                                        node('FBXVersion', np.int32(7400)),
                                                        node('Creator', CREATOR)]))
    _element(out, node('FileId', FILE_ID))
    _element(out, node('CreationTime', CREATION_TIME))
    _element(out, node('Creator', CREATOR))
    settings = properties(*(prop(k, 'int', v) for k, v in [
        ('UpAxis', up_axis), ('UpAxisSign', 1), ('FrontAxis', front_axis), ('FrontAxisSign', front_sign),
        ('CoordAxis', 0), ('CoordAxisSign', coord_sign)]),
        prop('UnitScaleFactor', 'double', float(unit)), prop('OriginalUnitScaleFactor', 'double', float(unit)),
        prop('TimeMode', 'enum', time_mode(fps)), prop('CustomFrameRate', 'double', float(fps)),
        prop('TimeSpanStart', 'KTime', 0), prop('TimeSpanStop', 'KTime', stop))
    _element(out, node('GlobalSettings', children=[node('Version', np.int32(1000)), settings]))
    _element(out, node('Documents', children=[node('Count', np.int32(1)), node('Document', 800, 'Scene', 'Scene', children=[
        properties(), node('RootNode', 0)])]))
    _element(out, node('References'))


def _footer(out):
    out.write(b'\0' * 13)
    out.write(bytes.fromhex('fabcab09d0c8d466b176fb831cf7267e'))
    out.write(b'\0' * ((-out.tell()) % 16))
    out.write(struct.pack('<I', 7400))
    out.write(b'\0' * 120)
    out.write(bytes.fromhex('f85a8c6adef5d97eece90ce3758f290b'))


def _anim_stack(objects, link, stop, take='Motion'):
    stack, layer = 6000, 6001
    objects.append(node('AnimationStack', stack, take + '\0\1AnimStack', '', children=[properties(
        prop('LocalStart', 'KTime', 0), prop('LocalStop', 'KTime', stop), prop('ReferenceStart', 'KTime', 0),
        prop('ReferenceStop', 'KTime', stop))]))
    objects.append(node('AnimationLayer', layer, 'BaseLayer\0\1AnimLayer', '', children=[properties()]))
    link(layer, stack)
    return layer


def _curve_writer(out, link, layer, times, key_count):
    state = {'next': 10000}

    def curves(model_id, kind, values):
        cid = state['next']
        state['next'] += 1
        _element(out, node('AnimationCurveNode', cid, ('T' if kind.endswith('Translation') else 'R') + '\0\1AnimCurveNode',
                           '', children=[properties(*(prop('d|' + a, 'Number', 0.) for a in 'XYZ'))]))
        link(cid, layer)
        link(cid, model_id, kind)
        for axis, a in enumerate('XYZ'):
            uid = state['next']
            state['next'] += 1
            _element(out, node('AnimationCurve', uid, '\0\1AnimCurve', '', children=[
                node('Default', float(values[0, axis])), node('KeyVer', np.int32(4008)), node('KeyTime', times),
                node('KeyValueFloat', values[:, axis].astype(np.float32)),
                node('KeyAttrFlags', np.array([4], np.int32)), node('KeyAttrDataFloat', np.zeros(4, np.float32)),
                node('KeyAttrRefCount', np.array([key_count], np.int32))]))
            link(uid, cid, 'd|' + a)
    return curves


def write(path, names, parents, rest, rest_frames, display, tip_local, frames, fps,
          transform=None, progress=lambda *args: None, rig_name='SourceAnimation', prepend_tpose=False,
          expected_bones=77, rest_pose=None, mesh=None):
    """Write one take; frames are (T, J, 4, 4) world transforms whose rotations are relative to the rest axes.

    mesh (optional): dict(name, vertices (V,3) in the native rest pose, faces, joints, weights[, normals, uv]).
    """
    rig_name = validate_name(rig_name)
    n = len(frames)
    parents = np.asarray(parents)
    rest = np.asarray(rest, float)
    if n < 1 or frames.shape != (n, expected_bones, 4, 4) or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid FBX frame dimensions/timing')
    if (len(names) != expected_bones or len(set(names)) != expected_bones or parents.shape != (expected_bones,)
            or parents[0] != -1 or names[0] != 'Hips'):
        raise ValueError(f'Invalid {expected_bones}-bone FBX hierarchy')
    if any(not name.isascii() or any(c in name for c in ':\0\1') for name in names):
        raise ValueError('Invalid FBX bone name')
    if (rest.shape != (expected_bones, 3) or np.shape(rest_frames) != (expected_bones, 3, 3)
            or np.shape(display) != (expected_bones, 3, 3) or np.shape(tip_local) != (expected_bones, 3)):
        raise ValueError('Invalid FBX rest dimensions')
    if any(not 0 <= parents[j] < j for j in range(1, expected_bones)):
        raise ValueError('Invalid FBX parents')
    for a in (rest, rest_frames, display, tip_local):
        if not np.isfinite(a).all():
            raise ValueError('Invalid FBX rest data')
    for a in (rest_frames, display):
        if np.max(abs(a.swapaxes(-1, -2) @ a - np.eye(3))) > 1e-5 or np.linalg.det(a).min() < .99999:
            raise ValueError('Invalid FBX rest rotation')
    source_display = display
    source_offsets = [rest[j] if p < 0 else rest_frames[p].T @ (rest[j] - rest[p]) for j, p in enumerate(parents)]
    bind_positions, bind_axes, rest_defaults = rest, rest_frames, {}
    if rest_pose is not None:
        bind_positions, bind_axes, rest_defaults = _arm_bind(names, parents, rest, rest_frames, rest_pose)
    transform = validate_transform(np.eye(4) if transform is None else transform)
    ids = np.arange(1000, 1000 + expected_bones)
    objects = []
    connections = []

    def link(a, b, p=None):
        connections.append(node('C', 'OO' if p is None else 'OP', int(a), int(b), *(() if p is None else (p,))))

    # Empty parent is an FBX armature container, not an extra animated bone.
    objects.append(node('Model', 900, rig_name + '\0\1Model', 'Null', children=[node('Version', np.int32(232)), properties()]))
    link(900, 0)
    local_rest = []
    for j, p in enumerate(parents):
        R = rest_frames[j] if p < 0 else rest_frames[p].T @ rest_frames[j]
        t = rest[j] if p < 0 else rest_frames[p].T @ (rest[j] - rest[p])
        local_rest.append(R)
        # The bind change lives in the static rotation. Keeping PreRotation and
        # the original Euler keys preserves the complete animated curve.
        default = _euler(rest_defaults[j]) if j in rest_defaults else (0., 0., 0.)
        children = [node('Version', np.int32(232)), properties(
            prop('Lcl Translation', 'Lcl Translation', *map(float, t), flags='A'),
            prop('Lcl Rotation', 'Lcl Rotation', *map(float, default), flags='A'),
            prop('Lcl Scaling', 'Lcl Scaling', 1., 1., 1., flags='A'),
            prop('PreRotation', 'Vector3D', *map(float, _euler(R))),
            prop('RotationActive', 'bool', True), prop('RotationOrder', 'enum', 0),
            prop('InheritType', 'enum', 1))]
        objects.append(node('Model', int(ids[j]), names[j] + '\0\1Model', 'LimbNode', children=children))
        objects.append(node('NodeAttribute', 2000 + j, names[j] + '\0\1NodeAttribute', 'LimbNode',
                            children=[node('TypeFlags', 'Skeleton')]))
        link(2000 + j, ids[j])
        link(ids[j], 900 if p < 0 else ids[p])
    for j in range(expected_bones):
        if j in parents:
            continue
        marker = 3000 + j
        objects.append(node('Model', marker, names[j] + '_end\0\1Model', 'LimbNode', children=[
            node('Version', np.int32(232)), properties(prop('Lcl Translation', 'Lcl Translation', *map(float, tip_local[j]), flags='A'))]))
        objects.append(node('NodeAttribute', 4000 + j, names[j] + '_end\0\1NodeAttribute', 'LimbNode',
                            children=[node('TypeFlags', 'Skeleton')]))
        link(4000 + j, marker)
        link(marker, ids[j])
    bind_world = []
    for j in range(expected_bones):
        M = np.eye(4)
        M[:3, :3] = bind_axes[j]
        M[:3, 3] = bind_positions[j]
        bind_world.append(M)
    # Store an explicit bind-pose table in addition to the node defaults.
    pose_nodes = [node('PoseNode', children=[node('Node', 900), node('Matrix', np.eye(4).T.reshape(-1))])]
    pose_nodes += [node('PoseNode', children=[node('Node', int(ids[j])), node('Matrix', bind_world[j].T.reshape(-1))])
                   for j in range(expected_bones)]
    if mesh is not None:
        mesh = dict(mesh)
        if rest_pose is not None:
            # Re-pose the native-rest mesh into the A/T bind with the same skin (rest axes = rest_frames).
            native = np.zeros((expected_bones, 4, 4))
            native[:, :3, :3], native[:, :3, 3], native[:, 3, 3] = rest_frames, rest, 1.
            skin = np.stack(bind_world) @ np.linalg.inv(native)
            mesh['vertices'] = _lbs(mesh['vertices'], mesh['joints'], mesh['weights'], skin)
            mesh.pop('normals', None)
        mesh_objects, mesh_id = _mesh_nodes(mesh, ids, bind_world, link)
        objects.extend(mesh_objects)
        link(mesh_id, 0)
        pose_nodes.append(node('PoseNode', children=[node('Node', mesh_id), node('Matrix', np.eye(4).reshape(-1))]))
    objects.append(node('Pose', 5000, 'BindPose\0\1Pose', 'BindPose', children=[
        node('Type', 'BindPose'), node('Version', np.int32(100)), node('NbPoseNodes', np.int32(len(pose_nodes))), *pose_nodes]))
    # Zero-based file times import at frame 1 with Blender's default offset 1.
    key_count = n + int(bool(prepend_tpose))
    times = np.rint(np.arange(key_count) * TICKS / fps).astype(np.int64)
    stop = int(times[-1])
    layer = _anim_stack(objects, link, stop)
    # Stream nodes/curves individually so serialized animation never accumulates.
    with open(path, 'xb') as out:
        _header(out, fps, stop)
        _element(out, _definitions(objects, expected_bones + 1))
        start = out.tell()
        out.write(b'\0' * 13 + b'Objects')
        for item in objects:
            _element(out, item)
        curves = _curve_writer(out, link, layer, times, key_count)
        # Pass 1: parent-local rotations of every joint (Euler unwrapping then runs on all joints at once).
        eulers, root_positions = [], None
        for j, p in enumerate(parents):
            world = np.asarray(frames[:, j, :3, :3], float) @ display[j]
            if p < 0:
                local = transform[:3, :3] @ world
                positions = np.asarray(frames[:, j, :3, 3], float) @ transform[:3, :3].T + transform[:3, 3]
                if not np.isfinite(positions).all():
                    raise ValueError('Non-finite FBX root')
                if prepend_tpose:
                    positions = np.concatenate((positions[:1], positions))
                root_positions = positions
            else:
                parent = np.asarray(frames[:, p, :3, :3], float) @ display[p]
                local = parent.swapaxes(-1, -2) @ world
                source_parent = np.asarray(frames[:, p, :3, :3], float) @ source_display[p]
                actual = np.einsum('tji,tj->ti', source_parent, np.asarray(frames[:, j, :3, 3], float) - frames[:, p, :3, 3])
                if not np.isfinite(actual).all():
                    raise ValueError('Non-finite FBX joint offset')
                if np.max(abs(actual - source_offsets[j])) > 2e-5:
                    raise ValueError('Non-rigid bone offset in committed source animation')
            if not np.isfinite(local).all():
                raise ValueError('Non-finite FBX animation')
            if prepend_tpose and rest_pose is None:
                pose = transform[:3, :3] @ display[j] if p < 0 else display[p].T @ display[j]
                local = np.concatenate((pose[None], local))
            eulers.append(np.radians(_euler(local_rest[j].T @ local)))
        all_angles = continuous_angles(np.stack(eulers, 1))
        # Pass 2: stream the curves.
        for j, p in enumerate(parents):
            if p < 0:
                curves(ids[j], 'Lcl Translation', root_positions)
            pre = local_rest[j]
            angles = all_angles[:, j]
            if prepend_tpose and rest_pose is not None:
                leading = pre.T @ transform[:3, :3] @ bind_axes[j] if p < 0 else rest_defaults.get(j, np.eye(3))
                # Choose an equivalent leading key near the first motion key
                # without shifting or rewrapping any of the motion keys.
                pair = np.vstack((angles[0], np.radians(_euler(leading))))
                angles = np.vstack((continuous_angles(pair)[1], angles))
            curves(ids[j], 'Lcl Rotation', np.degrees(angles))
            progress(j + 1, expected_bones)
        out.write(b'\0' * 13)
        end = out.tell()
        out.seek(start)
        out.write(struct.pack('<IIIB', end, 0, 0, 7))
        out.seek(end)
        _element(out, node('Connections', children=connections))
        _element(out, node('Takes', children=[node('Current', 'Motion')]))
        _footer(out)


def _lbs(vertices, joints, weights, skin):
    vertices = np.asarray(vertices, np.float64)
    m = np.einsum('vk,vkij->vij', np.asarray(weights, np.float64), skin[np.asarray(joints, np.int64)])
    return np.einsum('vij,vj->vi', m[:, :3, :3], vertices) + m[:, :3, 3]


def write_local(path, names, parents, rest_local, rotations, translations, fps, *, rig_name='Armature',
                animated_translation=(), mesh=None, axis_system='z_up', unit=1., progress=lambda *a: None):
    """Write parent-local tracks for an arbitrary hierarchy (e.g. the UE5 mannequin).

    rest_local: (J, 4, 4) parent-local bind transforms (root relative to the scene); rotations (T, J, 3, 3) and
    translations (T, J, 3) parent-local animation. Joints listed in animated_translation get translation curves.
    axis_system 'z_up' declares Blender's Z-up / -Y forward axes (as Blender's own UE5 exports); 'y_up' the Y-up default.
    unit: centimetres per file unit (UnitScaleFactor; 1 for centimetre files, 100 for metres).
    """
    rig_name = validate_name(rig_name)
    parents = np.asarray(parents)
    count = len(names)
    n = len(rotations)
    if (n < 1 or rotations.shape != (n, count, 3, 3) or translations.shape != (n, count, 3)
            or rest_local.shape != (count, 4, 4) or not np.isfinite(fps) or fps <= 0):
        raise ValueError('Invalid FBX local tracks')
    if parents[0] != -1 or any(not 0 <= parents[j] < j for j in range(1, count)):
        raise ValueError('Invalid FBX parents')
    for a in (rest_local, rotations, translations):
        if not np.isfinite(a).all():
            raise ValueError('Non-finite FBX local tracks')
    ids = np.arange(1000, 1000 + count)
    objects, connections = [], []

    def link(a, b, p=None):
        connections.append(node('C', 'OO' if p is None else 'OP', int(a), int(b), *(() if p is None else (p,))))

    bind_world = []
    for j, p in enumerate(parents):
        bind_world.append(rest_local[j] if p < 0 else bind_world[p] @ rest_local[j])
        t = rest_local[j, :3, 3]
        r = _euler(rest_local[j, :3, :3])
        objects.append(node('Model', int(ids[j]), names[j] + '\0\1Model', 'LimbNode', children=[
            node('Version', np.int32(232)), properties(
                prop('Lcl Translation', 'Lcl Translation', *map(float, t), flags='A'),
                prop('Lcl Rotation', 'Lcl Rotation', *map(float, r), flags='A'),
                prop('Lcl Scaling', 'Lcl Scaling', 1., 1., 1., flags='A'),
                prop('RotationActive', 'bool', True), prop('RotationOrder', 'enum', 0), prop('InheritType', 'enum', 1))]))
        objects.append(node('NodeAttribute', 2000 + j, names[j] + '\0\1NodeAttribute', 'LimbNode',
                            children=[node('TypeFlags', 'Skeleton')]))
        link(2000 + j, ids[j])
        link(ids[j], 0 if p < 0 else ids[p])
    pose_nodes = [node('PoseNode', children=[node('Node', int(ids[j])), node('Matrix', bind_world[j].T.reshape(-1))])
                  for j in range(count)]
    if mesh is not None:
        mesh_objects, mesh_id = _mesh_nodes(mesh, ids, bind_world, link)
        objects.extend(mesh_objects)
        link(mesh_id, 0)
        pose_nodes.append(node('PoseNode', children=[node('Node', mesh_id), node('Matrix', np.eye(4).reshape(-1))]))
    objects.append(node('Pose', 5000, 'BindPose\0\1Pose', 'BindPose', children=[
        node('Type', 'BindPose'), node('Version', np.int32(100)), node('NbPoseNodes', np.int32(len(pose_nodes))), *pose_nodes]))
    times = np.rint(np.arange(n) * TICKS / fps).astype(np.int64)
    stop = int(times[-1])
    layer = _anim_stack(objects, link, stop)
    animated_translation = sorted(set(int(j) for j in animated_translation))
    with open(path, 'xb') as out:
        if axis_system == 'z_up':
            # Blender's FBX axes for forward -Y / up Z (io_scene_fbx RIGHT_HAND_AXES[('Z', '-Y')]).
            _header(out, fps, stop, up_axis=2, front_axis=1, front_sign=1, coord_sign=-1, unit=unit)
        else:
            _header(out, fps, stop, unit=unit)
        _element(out, _definitions(objects, count + len(animated_translation)))
        start = out.tell()
        out.write(b'\0' * 13 + b'Objects')
        for item in objects:
            _element(out, item)
        curves = _curve_writer(out, link, layer, times, n)
        rot = np.asarray(rotations, float)
        all_angles = continuous_angles(np.radians(_euler(rot.reshape(-1, 3, 3))).reshape(n, count, 3))
        for j in range(count):
            if j in animated_translation:
                curves(ids[j], 'Lcl Translation', np.asarray(translations[:, j], float))
            curves(ids[j], 'Lcl Rotation', np.degrees(all_angles[:, j]))
            progress(j + 1, count)
        out.write(b'\0' * 13)
        end = out.tell()
        out.seek(start)
        out.write(struct.pack('<IIIB', end, 0, 0, 7))
        out.seek(end)
        _element(out, node('Connections', children=connections))
        _element(out, node('Takes', children=[node('Current', 'Motion')]))
        _footer(out)
