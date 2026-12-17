"""Fast CPU tests of rmbg_app.mocap exports, smoothing and preview on a small procedural SOMA Native77 motion."""
import copy
import json
import struct

import numpy as np
import pytest

from rmbg_app.mocap.result import MotionResult, SomaRig

# Native77 hierarchy (names, parents) with joint positions rounded to 1 cm; rest rotations are identity here.
_RIG = [
    ("Hips", -1, (0, 1.00, -.05)), ("Spine1", 0, (0, 1.05, -.05)), ("Spine2", 1, (0, 1.12, -.05)),
    ("Chest", 2, (0, 1.19, -.06)), ("Neck1", 3, (0, 1.46, -.06)), ("Neck2", 4, (0, 1.53, -.04)),
    ("Head", 5, (0, 1.60, -.02)), ("HeadEnd", 6, (0, 1.76, -.03)), ("Jaw", 6, (0, 1.60, .01)),
    ("LeftEye", 6, (.03, 1.65, .06)), ("RightEye", 6, (-.03, 1.65, .06)),
]
for _side, _s in (("Left", 1), ("Right", -1)):
    _base = len(_RIG)
    _RIG += [(f"{_side}Shoulder", 3, (.02 * _s, 1.43, -.01)), (f"{_side}Arm", _base, (.16 * _s, 1.40, -.06)),
             (f"{_side}ForeArm", _base + 1, (.34 * _s, 1.18, -.05)), (f"{_side}Hand", _base + 2, (.53 * _s, 1.02, .06))]
    _hand = _base + 3
    for _k, (_finger, _count) in enumerate((("Thumb", 3), ("Index", 4), ("Middle", 4), ("Ring", 4), ("Pinky", 4))):
        _parent = _hand
        for _i in range(_count + 1):
            _label = "End" if _i == _count else str(_i + 1)
            _RIG.append((f"{_side}Hand{_finger}{_label}", _parent,
                         ((.53 + .02 * _i) * _s, 1.01 - .025 * _i, .10 - .01 * _k)))
            _parent = len(_RIG) - 1
for _side, _s in (("Left", 1), ("Right", -1)):
    _base = len(_RIG)
    _RIG += [(f"{_side}Leg", 0, (.10 * _s, .92, -.03)), (f"{_side}Shin", _base, (.13 * _s, .48, 0)),
             (f"{_side}Foot", _base + 1, (.16 * _s, .07, -.10)), (f"{_side}ToeBase", _base + 2, (.18 * _s, .02, .03)),
             (f"{_side}ToeEnd", _base + 3, (.19 * _s, 0, .09))]


def _rotation(axis_angle):
    v = np.asarray(axis_angle, float)
    out = np.empty(v.shape[:-1] + (3, 3))
    theta = np.linalg.norm(v, axis=-1)
    k = v / np.maximum(theta, 1e-12)[..., None]
    x, y, z = k[..., 0], k[..., 1], k[..., 2]
    K = np.zeros_like(out)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -z, y, z, -x, -y, x
    s, c = np.sin(theta)[..., None, None], np.cos(theta)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * K @ K


def make_result(frames=12, fps=30., seed=0, surface=True, noise=0.) -> MotionResult:
    """Procedural walk-like motion with optional cube-per-joint surface and rigid skin weights."""
    rng = np.random.default_rng(seed)
    names = np.array([r[0] for r in _RIG])
    parents = np.array([r[1] for r in _RIG], np.int32)
    pos = np.array([r[2] for r in _RIG], float)
    n = len(names)
    assert n == 77
    rest = np.tile(np.eye(4), (n, 1, 1))
    rest[:, :3, 3] = pos
    t = np.arange(frames) / fps
    rotvec = 0.25 * np.sin(2 * np.pi * (t[:, None, None] * rng.uniform(.5, 1.5, (1, n, 3)) + rng.uniform(0, 1, (1, n, 3))))
    rotvec += noise * rng.normal(size=rotvec.shape)
    local = np.tile(np.eye(4), (frames, n, 1, 1))
    local[:, :, :3, :3] = _rotation(rotvec)
    for j in range(1, n):
        local[:, j, :3, 3] = pos[j] - pos[parents[j]]
    local[:, 0, :3, 3] = pos[0] + np.stack([0.3 * t, 0.02 * np.sin(6 * t), 0.8 * t], 1)
    world = local.copy()
    for j in range(1, n):
        world[:, j] = world[:, parents[j]] @ local[:, j]
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * .015
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    faces = np.concatenate([tri + 8 * j for j in range(n)]).astype(np.uint32)
    rig = SomaRig(names=names, parents=parents, rest=rest.astype(np.float32),
                  ends=np.tile([0., .02, 0.], (n, 1)).astype(np.float32), faces=faces)
    vertices = None
    if surface:
        bind = (pos[:, None] + cube[None]).reshape(-1, 3)
        joint = np.repeat(np.arange(n), 8)
        rig.skin_joints = np.stack([joint, np.zeros_like(joint)], 1).astype(np.int16)
        rig.skin_weights = np.tile([1., 0.], (len(bind), 1)).astype(np.float32)
        skin = world @ np.linalg.inv(rest)
        posed = skin[:, joint]
        vertices = (np.einsum("tvij,vj->tvi", posed[..., :3, :3], bind) + posed[..., :3, 3]).astype(np.float32)
    K = np.array([[300., 0, 160], [0, 300., 90], [0, 0, 1]])
    w2c = np.eye(4)
    w2c[:3, :3] = np.diag([1., -1., -1.])  # OpenCV camera looking down -Z of the world
    w2c[:3, 3] = [0., 1., 4.]
    return MotionResult(rig=rig, world=world.astype(np.float32), fps=fps, vertices=vertices,
                        frame_index=np.arange(frames), camera={"mode": "static", "K": K, "world_to_cam": w2c,
                                                               "width": 320, "height": 180},
                        person={"id": 0, "label": "person"}, meta={"engine": "test"})


# ----------------------------------------------------------------------------------------------- result

def test_result_skin_roundtrip_and_backward_compat(tmp_path):
    r = make_result(4)
    r.save(tmp_path / "a.npz")
    back = MotionResult.load(tmp_path / "a.npz")
    assert np.array_equal(back.rig.skin_joints, r.rig.skin_joints)
    assert np.allclose(back.rig.skin_weights, r.rig.skin_weights)
    old = make_result(4, surface=False)
    old.save(tmp_path / "b.npz")
    back = MotionResult.load(tmp_path / "b.npz")
    assert back.rig.skin_joints is None and back.rig.skin_weights is None
    bad = make_result(4)
    bad.rig.skin_weights = bad.rig.skin_weights[:-1]
    with pytest.raises(ValueError):
        bad.validate()


def test_atomic_writer_keeps_target_on_failure(tmp_path):
    from rmbg_app.mocap.export import _atomic
    target = tmp_path / "out.bin"

    def fail(tmp):
        tmp.write_bytes(b"x")
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        _atomic(target, fail)
    assert not target.exists()
    _atomic(target, lambda tmp: tmp.write_bytes(b"ok"))
    assert target.read_bytes() == b"ok"


# ----------------------------------------------------------------------------------------------- BVH

def _read_bvh(path):
    from scipy.spatial.transform import Rotation
    names, parents, offsets, stack, pending = [], [], [], [], None
    lines = path.read_text().splitlines()
    i = 0
    while lines[i].strip() != "MOTION":
        words = lines[i].split()
        if words[0] in ("ROOT", "JOINT"):
            pending = words[1]
        elif words[0] == "End":
            pending = None
        elif words[0] == "{":
            if pending is not None:
                names.append(pending)
                parents.append(next((s for s in reversed(stack) if s is not None), -1))
                stack.append(len(names) - 1)
            else:
                stack.append(None)
            pending = None
        elif words[0] == "}":
            stack.pop()
        elif words[0] == "OFFSET" and stack[-1] is not None:
            offsets.append([float(v) for v in words[1:]])
        i += 1
    frames = np.array([[float(v) for v in line.split()] for line in lines[i + 3:] if line.strip()])
    n = len(names)
    angles = frames[:, 3:].reshape(len(frames), n, 3)
    rot = Rotation.from_euler("ZXY", angles.reshape(-1, 3), degrees=True).as_matrix().reshape(len(frames), n, 3, 3)
    world_r = rot.copy()
    pos = np.zeros((len(frames), n, 3))
    pos[:, 0] = frames[:, :3]
    for j in range(1, n):
        p = parents[j]
        world_r[:, j] = world_r[:, p] @ rot[:, j]
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", world_r[:, p], offsets[j])
    return names, pos


def test_bvh_reproduces_joint_positions(tmp_path):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.export import export_bvh
    r = make_result(10)
    (path,) = export_bvh([r], tmp_path / "m.bvh")
    names, pos = _read_bvh(path)
    assert names[0] == "Hips" and len(names) == 77
    order = [list(r.rig.names).index(n) for n in names]
    assert np.abs(pos - r.joints[:, order]).max() < 1e-5
    (path,) = export_bvh([r], tmp_path / "o.bvh", place_at_origin=True, leading_rest_frame=True)
    _, pos = _read_bvh(path)
    assert len(pos) == 11 and abs(pos[1, 0, 0]) < 1e-6 and abs(pos[1, 0, 2]) < 1e-6


def test_person_paths_for_several_people(tmp_path):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.export import export_bvh
    a, b = make_result(3), make_result(3, seed=1)
    b.person = {"id": 1, "label": "person"}
    paths = export_bvh([a, b], tmp_path / "take.bvh")
    assert len({p.name for p in paths}) == 2 and all(p.exists() for p in paths)


# ----------------------------------------------------------------------------------------------- FBX / UE5

@pytest.mark.parametrize("rest_pose,mesh", [("native", False), ("t", False), ("a", True)])
def test_fbx_binary_header_and_bones(tmp_path, rest_pose, mesh):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.export import export_fbx
    r = make_result(6)
    (path,) = export_fbx([r], tmp_path / "m.fbx", rest_pose=rest_pose, include_mesh=mesh, leading_rest_frame=True)
    data = path.read_bytes()
    assert data.startswith(b"Kaydara FBX Binary  \x00\x1a\x00")
    assert struct.unpack("<I", data[23:27])[0] == 7400
    for name in ("LeftHandPinkyEnd", "RightToeEnd", "AnimationCurve"):
        assert name.encode() in data
    assert (b"Cluster" in data) == mesh


@pytest.mark.parametrize("target", ["manny", "quinn"])
def test_ue5_bones_only(tmp_path, target):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.ue5 import export_ue5
    r = make_result(6)
    (path,) = export_ue5([r], tmp_path / f"{target}.fbx", target=target)
    data = path.read_bytes()
    assert data.startswith(b"Kaydara FBX Binary")
    for name in ("pelvis", "thigh_l", "hand_r", "ball_l", "root", "AnimationCurve"):
        assert name.encode() in data


def _ue5_world(rig, local_p, local_r):
    T, J = local_p.shape[:2]
    wp, wr = np.zeros((T, J, 3)), np.zeros((T, J, 3, 3))
    for j, p in enumerate(rig.parents):
        if p < 0:
            wp[:, j], wr[:, j] = local_p[:, j], local_r[:, j]
        else:
            wp[:, j] = wp[:, p] + np.einsum("tij,tj->ti", wr[:, p], local_p[:, j])
            wr[:, j] = wr[:, p] @ local_r[:, j]
    return wp


@pytest.mark.parametrize("target", ["manny", "quinn"])
def test_ue5_feet_stand_on_the_floor_whatever_the_rest_pose_height(target):
    """V1.0: FlowHMR's rest pose is centred on the hips (feet 1 m below it), GEM-X's stands on its floor. Heights
    were mapped from the rest pose, so the FlowHMR mannequin floated about 1 m (Blender: lowest foot +1.07 m) while
    its plain FBX / BVH stood on the floor. The same take with the rest pose 1 m lower must retarget the same."""
    pytest.importorskip("scipy")
    from rmbg_app.mocap.ue5 import retarget_result
    r = make_result(24)
    world = np.asarray(r.world, np.float64)
    feet = [list(r.rig.names).index(n) for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")]
    world[:, :, 1, 3] -= world[:, feet, 1, 3].min()  # the take's lowest foot joint touches y = 0
    r.world = world.astype(np.float32)
    hip_centred = copy.deepcopy(r)
    hip_centred.rig.rest = np.asarray(r.rig.rest).copy()
    hip_centred.rig.rest[:, 1, 3] -= hip_centred.rig.rest[0, 1, 3]  # rest Hips at y = 0, feet about 1 m below
    rig, p0, r0 = retarget_result(r, target)
    _, p1, r1 = retarget_result(hip_centred, target)
    assert np.allclose(p0, p1, atol=1e-3) and np.allclose(r0, r1, atol=1e-6)
    names = list(rig.names)
    balls = _ue5_world(rig, p1, r1)[:, [names.index("ball_l"), names.index("ball_r")], 2].min(1)
    assert abs(float(np.percentile(balls, 5))) < 6.0  # centimetres: on the floor, not 100 cm up

def _fbx_nodes(data: bytes):
    """Top-level (name, first property raw bytes) records and the GlobalSettings P rows of a 7400 binary FBX."""
    def parse(pos):
        end, count, size, length = struct.unpack_from("<IIIB", data, pos)
        if end == 0:
            return None, pos + 13
        name = data[pos + 13:pos + 13 + length].decode()
        props = data[pos + 13 + length:pos + 13 + length + size]
        p, kids = pos + 13 + length + size, []
        while p < end:
            kid, p = parse(p)
            if kid is None:
                break
            kids.append(kid)
        return (name, props, kids), end

    top, pos = [], 27
    while True:
        item, pos = parse(pos)
        if item is None:
            return top
        top.append(item)


def _fbx_string(raw: bytes) -> str:
    assert raw[:1] == b"S"
    return raw[5:5 + struct.unpack_from("<I", raw, 1)[0]].decode()


def _global_settings(top) -> dict:
    """{property name: raw value bytes} of GlobalSettings > Properties70."""
    gs = next(t for t in top if t[0] == "GlobalSettings")
    rows = next(k for k in gs[2] if k[0] == "Properties70")[2]
    out = {}
    for _name, raw, _kids in rows:
        fields, p = [], 0
        for _ in range(4):  # name, type, subtype, flags
            n = struct.unpack_from("<I", raw, p + 1)[0]
            fields.append(raw[p + 5:p + 5 + n].decode())
            p += 5 + n
        out[fields[0]] = raw[p:]
    return out


@pytest.mark.parametrize("fps,mode", [(24., 11), (25., 10), (30., 6), (50., 4), (60., 3), (29.97, 14)])
@pytest.mark.parametrize("kind", ["fbx", "ue5"])
def test_fbx_file_id_and_time_mode(tmp_path, fps, mode, kind):
    """V1.0: Unreal Engine 5.9 (FBX SDK) called the files corrupted (footer id without the FileId / CreationTime
    records) and Interchange refused 30 fps stored as custom TimeMode 14."""
    pytest.importorskip("scipy")
    from rmbg_app.mocap import fbx_writer
    from rmbg_app.mocap.export import export_fbx
    from rmbg_app.mocap.ue5 import export_ue5
    r = make_result(6, fps=fps)
    (path,) = (export_fbx([r], tmp_path / "m.fbx") if kind == "fbx" else
               export_ue5([r], tmp_path / "m_ue5_manny.fbx", target="manny"))
    data = path.read_bytes()
    top = _fbx_nodes(data)
    names = [t[0] for t in top]
    assert names[:4] == ["FBXHeaderExtension", "FileId", "CreationTime", "Creator"]
    file_id = top[1][1]
    assert file_id[:1] == b"R" and struct.unpack_from("<I", file_id, 1)[0] == 16
    assert file_id[5:21] == fbx_writer.FILE_ID == bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
    assert _fbx_string(top[2][1]) == "1970-01-01 10:00:00:000"
    assert _fbx_string(top[3][1]) == "SECourses Cutout Studio"
    # Blender's footer id, which the FBX SDK checks against FileId / CreationTime
    assert bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e") in data[-200:]
    settings = _global_settings(top)
    assert settings["TimeMode"][:1] == b"I" and struct.unpack_from("<i", settings["TimeMode"], 1)[0] == mode
    assert abs(struct.unpack_from("<d", settings["CustomFrameRate"], 1)[0] - fps) < 1e-9
    assert fbx_writer.time_mode(fps) == mode


def test_ue5_mesh_needs_assets(tmp_path):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.ue5 import export_ue5
    with pytest.raises(FileNotFoundError):
        export_ue5([make_result(3)], tmp_path / "m.fbx", include_mesh=True, assets_dir=tmp_path / "missing")


# ----------------------------------------------------------------------------------------------- GLB

def _read_glb(path):
    data = path.read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and length == len(data)
    size, kind = struct.unpack("<I4s", data[12:20])
    gltf = json.loads(data[20:20 + size])
    bsize, bkind = struct.unpack("<I4s", data[20 + size:28 + size])
    assert kind == b"JSON" and bkind == b"BIN\0"
    return gltf, data[28 + size:28 + size + bsize]


def _accessor(gltf, binary, index):
    a = gltf["accessors"][index]
    v = gltf["bufferViews"][a["bufferView"]]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    dtype = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(binary, dtype, a["count"] * width, start).reshape(a["count"], width)


def _quat_matrix(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


@pytest.mark.parametrize("mesh", [True, False])
def test_glb_animation_reproduces_joints(tmp_path, mesh):
    pytest.importorskip("scipy")
    from rmbg_app.mocap.glb import export_glb
    r = make_result(9)
    (path,) = export_glb([r], tmp_path / "m.glb", mesh=mesh, max_frames=5)
    gltf, binary = _read_glb(path)
    assert len(gltf["skins"][0]["joints"]) == 77
    channels = gltf["animations"][0]["channels"]
    samplers = gltf["animations"][0]["samplers"]
    assert len(channels) == 78
    times = _accessor(gltf, binary, samplers[0]["input"])[:, 0]
    assert len(times) == 5 and abs(times[-1] - 8 / 30) < 1e-5
    parents = np.asarray(r.rig.parents)
    local = np.tile(np.eye(4), (77, 1, 1))
    for j, node in enumerate(gltf["nodes"][:77]):
        local[j, :3, 3] = node["translation"]
    for c in channels:
        value = _accessor(gltf, binary, samplers[c["sampler"]]["output"])[-1]
        j = c["target"]["node"]
        if c["target"]["path"] == "rotation":
            local[j, :3, :3] = _quat_matrix(value[None].astype(float))[0]
        else:
            local[j, :3, 3] = value
    world = local.copy()
    for j in range(1, 77):
        world[j] = world[parents[j]] @ local[j]
    assert np.abs(world[:, :3, 3] - r.joints[-1]).max() < 1e-4
    prims = gltf["meshes"][0]["primitives"]
    assert len(prims) == 1 and ("NORMAL" in prims[0]["attributes"])
    count = gltf["accessors"][prims[0]["attributes"]["POSITION"]]["count"]
    assert count == (r.vertices.shape[1] if mesh else count)


# ----------------------------------------------------------------------------------------------- smoothing

def test_smoothing_keeps_bones_and_reduces_jitter():
    pytest.importorskip("scipy")
    from rmbg_app.mocap.smoothing import smooth_motion
    r = make_result(40, noise=0.05)
    s = smooth_motion(r, "strong")
    assert s is not r and s.world.shape == r.world.shape and np.isfinite(s.world).all()
    parents = np.asarray(r.rig.parents)
    length = lambda m: np.linalg.norm(m.joints[:, 1:] - m.joints[:, parents[1:]], axis=-1)
    assert np.abs(length(s) - length(r)).max() < 1e-5
    jerk = lambda m: np.abs(np.diff(m.joints, 2, axis=0)).mean()
    assert jerk(s) < 0.8 * jerk(r)
    assert s.vertices is not None and s.vertices.shape == r.vertices.shape
    assert np.allclose(r.world, make_result(40, noise=0.05).world)  # input untouched


def test_smoothing_constant_motion_is_unchanged():
    pytest.importorskip("scipy")
    from rmbg_app.mocap.smoothing import smooth_fingers, smooth_motion
    r = make_result(12)
    r.world[:] = r.world[:1]
    r.vertices[:] = r.vertices[:1]
    for out in (smooth_motion(r, "normal"), smooth_fingers(r)):
        assert np.abs(out.world - r.world).max() < 1e-5
        assert np.abs(out.vertices - r.vertices).max() < 1e-5


def test_smoothing_without_skin_drops_surface():
    pytest.importorskip("scipy")
    from rmbg_app.mocap.smoothing import smooth_motion
    r = make_result(8)
    r.rig.skin_joints = r.rig.skin_weights = None
    s = smooth_motion(r)
    assert s.vertices is None and "surface_dropped" in s.meta


def test_resample_roundtrip_and_gaps():
    pytest.importorskip("scipy")
    from rmbg_app.mocap.smoothing import resample, segments
    r = make_result(13)
    up = resample(r, 60.)
    assert up.frames == 25 and up.fps == 60.
    back = resample(up, 30.)
    assert np.abs(back.joints - r.joints).max() < 1e-5
    g = make_result(10)
    g.frame_index = np.array([0, 1, 2, 3, 4, 20, 21, 22, 23, 24])
    assert segments(g) == [(0, 5), (5, 10)]
    assert resample(g, 60.).frames == 18


# ----------------------------------------------------------------------------------------------- preview

@pytest.mark.parametrize("mode", ["overlay", "side_by_side"])
def test_render_preview_cpu(mode):
    pytest.importorskip("torch")
    from rmbg_app.mocap.preview import render_preview
    r = make_result(4)
    background = np.full((180, 320, 3), 40, np.uint8)
    frames = list(render_preview((background for _ in range(4)), [r], mode=mode, device="cpu"))
    assert len(frames) == 4
    width = 320 if mode == "overlay" else 640
    assert all(f.shape == (180, width, 3) and f.dtype == np.uint8 for f in frames)
    changed = np.abs(frames[0][:, :320].astype(int) - 40).sum(-1) > 0
    assert 0.002 < changed.mean() < 0.5  # the person is drawn, the frame is not flooded
