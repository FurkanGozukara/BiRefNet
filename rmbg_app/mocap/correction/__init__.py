"""Motion Correction for a SOMA Native77 MotionResult: RGB MoCap's foot / hand contact locking, in numpy + scipy.

Glue around the vendored RGB MoCap solver (github.com/toyxyz/toyxyz_RGBMocap @ 5aae274, the GEM-X route of
mocap/gemx_correct.py + mocap/gemx_contact_solver.py): the 77 joints are read as the solver's 22 semantic roles, sole
probes come from the SOMA surface (or from the foot joints), ``correction.correct_arrays`` plans contacts, grounding,
pelvis height and contact transitions and runs the anatomical leg IK (numpy port of the native SolveLegs), the
optional palm lock moves the arms, and the solved roles are baked back into all 77 joints (descendants follow with
their original bone offsets). The surface is re-skinned by delta linear blend skinning.

GEM-X gives no contact logits: every contact score is 1 and the solver classifies contacts from low, slow soles,
exactly as RGB MoCap does for GEM-X. Body Contact (knee / shin / seat / elbow supports), its Hand Floor Guard and
Knee Pin are not ported.

    from rmbg_app.mocap.correction import correct
    fixed = correct(result, foot=True, hand=False, flat_ground=True, preset="normal")
    fixed.meta["correction"]["sole_speed_after_p95_mps"]
"""
from __future__ import annotations

import copy
import dataclasses
import time

import numpy as np

from ..result import MotionResult

PRESETS = ("weak", "normal", "strong")
NOT_PORTED = ("body_contact", "hand_floor_guard", "knee_pin")
FK_TOLERANCE_M = .002


def available() -> bool:
    """True when scipy (the solver's only extra dependency) can be imported."""
    try:
        import scipy  # noqa: F401
    except ImportError:
        return False
    return True


def role_indices(names) -> list[int]:
    """Native77 index of each of the solver's 22 semantic roles."""
    from .soma_contacts import BODY
    names = [str(n) for n in names]
    missing = [n for n in BODY if n not in names]
    if missing:
        raise ValueError("Motion Correction needs the SOMA body joints; missing: " + ", ".join(missing))
    return [names.index(n) for n in BODY]


def role_motion(world, rest77, ids):
    """Solver arrays exactly like gemx_contact_solver.solve: rest (22, 3), root (T, 3), quat (T, 22, 4) wxyz."""
    from scipy.spatial.transform import Rotation
    from .soma_contacts import PARENTS
    world = np.asarray(world, np.float32)[:, ids]
    neutral = np.asarray(rest77, np.float32)[ids]
    rest, root = neutral[:, :3, 3].copy(), world[:, 0, :3, 3].copy()
    rotation = world[:, :, :3, :3] @ neutral[:, :3, :3].swapaxes(-1, -2)
    local = rotation.copy()
    local[:, 1:] = rotation[:, PARENTS[1:]].swapaxes(-1, -2) @ rotation[:, 1:]
    n = len(root)
    quat = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(n, 22, 4)[..., [3, 0, 1, 2]].astype(np.float32)
    return rest, root, quat


def _neutral_frame(quat) -> int:
    """Frame whose leg roles are closest to the rest pose (smallest summed local rotation angle)."""
    legs = [1, 2, 4, 5, 7, 8, 10, 11]
    angle = 2 * np.arccos(np.clip(np.abs(quat[:, legs, 0]), 0, 1))
    return int(np.argmin(angle.sum(1)))


def neutral_surface(result: MotionResult, frame: int) -> np.ndarray:
    """Rest-pose surface by inverse linear blend skinning of one evaluated frame (rig.rest is the bind pose).

    Exact for pure LBS; SOMA pose correctives leave a small residual, harmless for picking the sole patches.
    """
    rig = result.rig
    joints = np.asarray(rig.skin_joints, np.int64)
    weights = np.asarray(rig.skin_weights, np.float64)
    weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)
    skin = np.asarray(result.world[frame], np.float64) @ np.linalg.inv(np.asarray(rig.rest, np.float64))
    blend = np.einsum("vk,vkij->vij", weights, skin[joints])
    vertices = np.asarray(result.vertices[frame], np.float64)
    return np.linalg.solve(blend[:, :3, :3], (vertices - blend[:, :3, 3])[..., None])[..., 0]


def _joint_probe_layout(rig, ids):
    """Rest-space sole points for the joints-only probes: per foot (joint, points) for the heel and forefoot regions."""
    names = [str(n) for n in rig.names]
    rest = np.asarray(rig.rest, np.float64)
    layout = []
    for side, ankle_role, toe_role in (("Left", 7, 10), ("Right", 8, 11)):
        ankle, toe = ids[ankle_role], ids[toe_role]
        a, t = rest[ankle, :3, 3], rest[toe, :3, 3]
        tip = rest[names.index(side + "ToeEnd"), :3, 3] if side + "ToeEnd" in names else t + np.asarray(rig.ends[toe], np.float64)
        heading = t - a
        heading[1] = 0
        length = max(float(np.linalg.norm(heading)), .02)
        heading /= length
        sole = min(t[1], tip[1]) - .15 * length
        heel, mid = a - .1 * length * heading, a + .4 * length * heading
        ball = t.copy()
        points = [np.array([p[0], sole, p[2]]) for p in (heel, mid, ball, tip)]
        layout.append((ankle, [points[0], points[1]]))
        layout.append((toe, [points[2], points[3]]))
    return layout


def joint_probes(world, rig, ids) -> np.ndarray:
    """(T, 4, 3) sole probes from the foot joints alone: heel / forefoot per foot, material XZ, lowest Y."""
    world = np.asarray(world, np.float64)
    rest = np.asarray(rig.rest, np.float64)
    out = np.empty((len(world), 4, 3), np.float32)
    for k, (joint, points) in enumerate(_joint_probe_layout(rig, ids)):
        local = np.linalg.inv(rest[joint])
        posed = np.stack([np.einsum("tij,j->ti", world[:, joint], local @ np.r_[p, 1.])[:, :3] for p in points], 1)
        out[:, k] = posed.mean(1)
        out[:, k, 1] = posed[..., 1].min(1)
    return out


def palm_offsets(rig, rest_roles) -> list:
    """gemx_correct.run's palm proxies: 65% of the way to the proximal finger joints, 12 mm down (rest frame)."""
    names = [str(n) for n in rig.names]
    rest = np.asarray(rig.rest, np.float64)
    palms = []
    for side, hand in (("Left", 20), ("Right", 21)):
        fingers = [side + "Hand" + digit + "2" for digit in ("Index", "Middle", "Ring", "Pinky")]
        if all(f in names for f in fingers):
            center = rest[[names.index(f) for f in fingers], :3, 3].mean(0)
            palms.append((center - rest_roles[hand]) * .65 + np.array([0., -.012, 0.]))
        else:
            palms.append(np.array([0., -.012, 0.]))
    return palms


def bake(world, parents, rest77, ids, quat, corrected_quat, shift) -> np.ndarray:
    """All 77 joints from the solved roles (gemx_correct.bake without the SOMA layer): solved local rotations
    replace the native ones where they changed, the root moves by ``shift``, every other joint keeps its own
    local transform (bone offsets of the original frame)."""
    from scipy.spatial.transform import Rotation
    from ..smoothing import forward_kinematics, local_transforms
    from .soma_contacts import PARENTS, SOLVED_ROLES
    parents = np.asarray(parents, np.int64)
    neutral = np.asarray(rest77, np.float64)[:, :3, :3]
    local = local_transforms(world, parents)
    n = len(local)
    for role in SOLVED_ROLES:
        j, p = ids[role], ids[PARENTS[role]]
        if parents[j] != p:
            raise ValueError("The SOMA hierarchy does not match the solver roles.")
        changed = np.flatnonzero(np.any(corrected_quat[:, role] != quat[:, role], axis=-1))
        if len(changed):
            solved = Rotation.from_quat(np.asarray(corrected_quat[changed, role], np.float64)[:, [1, 2, 3, 0]]).as_matrix()
            local[changed, j, :3, :3] = neutral[p].T @ solved @ neutral[j]
    local[:, 0, :3, 3] += np.asarray(shift, np.float64).reshape(n, 3)
    return forward_kinematics(local, parents)


def stance_slide(before, after, stances, fps) -> dict:
    """XZ speed p95 of the weighted sole material on locked stance edges (automatic travel handoffs excluded).

    Same material velocity as upstream contact_trajectory.material_slip (heel / forefoot velocities blended by the
    edge's support weights, so heel-to-toe roll is not counted as sliding). Upstream's surface_report measures the
    blended support point over every stance frame, which includes the handoff windows where an automatic anchor
    split moves the planted foot on purpose; this one isolates the lock itself.
    """
    from .contact_trajectory import support_weights
    n = len(before)
    locked = np.zeros((n, 2), bool)
    handoff = np.zeros((n, 2), bool)
    for s in stances:
        locked[s["start"]:s["end"], s["foot"]] = True
        if "handoff" in s:
            handoff[s["handoff"][0]:s["handoff"][1], s["foot"]] = True
    active = locked.copy()
    locked &= ~handoff
    pairs = locked[1:] & locked[:-1]
    out = dict(locked_stance_frames=int(locked.sum()), handoff_frames=int((handoff & active).sum()))
    if not pairs.any():
        return out
    weights = support_weights(before, active, fps)
    w = .5 * (weights[1:] + weights[:-1])
    for label, points in (("before", before), ("after", after)):
        velocity = np.diff(np.asarray(points, np.float64).reshape(n, 2, 2, 3), axis=0)
        velocity = velocity[:, :, 0] * (1. - w[..., None]) + velocity[:, :, 1] * w[..., None]
        speed = np.linalg.norm(velocity[..., [0, 2]], axis=-1)[pairs] * fps
        out[f"stance_slide_{label}_p95_mps"] = float(np.percentile(speed, 95))
    return out


def follow_root(camera: dict, shift) -> dict:
    """The camera of a corrected motion: world_to_cam[t] moved with the root shift (T, 3) the solver applied.

    Foot lock grounds the soles and moves the pelvis (and with it the whole body) in world space; GEM-X's per-frame
    camera was fitted to the uncorrected Hips (world_to_cam[t] = Hips_cam[t] @ inv(Hips_world[t])), so with the old
    camera the corrected body is drawn where the solver moved it, not on the person: a GEM-X world that slowly rises
    off the floor (0.5 m over a 15 s home workout) put the foot-locked overlay up to 150 px of 960 below the man.
    Shifting each frame's camera by the same amount keeps the contract uv ~ K @ world_to_cam[t] @ X: the Hips project
    where the engine saw them and the corrected legs hang from there. A static (4, 4) camera becomes per-frame."""
    camera = copy.deepcopy(camera)
    w2c = camera.get("world_to_cam") if isinstance(camera, dict) else None
    shift = np.asarray(shift, np.float64).reshape(-1, 3)
    if w2c is None or not np.any(shift):
        return camera
    w2c = np.asarray(w2c, np.float64)
    if w2c.ndim == 2:
        w2c = np.broadcast_to(w2c, (len(shift), 4, 4))
    elif len(w2c) != len(shift):
        return camera  # not one camera per motion frame: leave it as the engine gave it
    w2c = w2c.copy()
    w2c[:, :3, 3] -= np.einsum("tij,tj->ti", w2c[:, :3, :3], shift)
    camera["world_to_cam"] = w2c.astype(np.float32)
    return camera


def _plain(value):
    """JSON-safe copy of a solver report (numpy scalars and arrays, tuples)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def correct(result: MotionResult, *, foot: bool = True, hand: bool = False, flat_ground: bool = True,
            stay_in_place: bool = False, preset: str = "normal", floor: float | None = None,
            pelvis_offset: float = 0.0, progress=None) -> MotionResult:
    """RGB MoCap Motion Correction on one person's motion; returns a new MotionResult (the input is not changed).

    foot: Foot lock (stance soles pinned, ground contact, reach-limited pelvis drop). hand: palm lock (automatic
    palm contacts near the floor, arm-only). flat_ground: one floor plane (False: Multi Level, each stance at its
    own 3D height, no grounding). stay_in_place: removes horizontal sole drift during contacts (needs foot).
    preset: weak / normal / strong lock. floor: floor height in metres (world Y), None = automatic.
    pelvis_offset: metres in [-0.25, 0.25], lifts (up to the reach drop) or lowers the pelvis during contacts.
    progress(message, fraction) is called while solving. The report is stored in meta["correction"].
    """
    from .correction import correct_arrays, fk
    from .correction_settings import correction_options
    from .hand_lock import apply as apply_hands
    from .soma_contacts import BODY, sample_surface, sole_groups, surface_report
    from .stay_in_place import prepare as prepare_stay_in_place
    from ..smoothing import reskin, segments

    started = time.perf_counter()
    result.validate()
    options = correction_options(dict(mode="flat" if flat_ground else "multi_level", preset=preset,
                                      auto_floor=floor is None, floor=0. if floor is None else float(floor),
                                      pelvis_offset=float(pelvis_offset), foot_lock=bool(foot),
                                      hand_lock=bool(hand), stay_in_place=bool(stay_in_place)))
    level = None if options["auto_floor"] else options["floor"]
    fps = float(result.fps)
    rig = result.rig
    ids = role_indices(rig.names)
    total = result.frames

    def report_progress(message, fraction):
        if progress is not None:
            progress(message, float(min(max(fraction, 0.), 1.)))

    report_progress("Motion Correction: reading the SOMA motion", 0.)
    rest, root_all, quat_all = role_motion(result.world, rig.rest, ids)
    points, _ = fk(rest, root_all, quat_all)
    used = [i for i, name in enumerate(BODY) if name != "Head"]  # Head hangs below Neck2, not a solver role
    native = np.asarray(result.world, np.float64)[:, ids][..., :3, 3]
    if np.max(np.abs(points[:, used] - native[:, used])) > FK_TOLERANCE_M:
        raise ValueError("The SOMA body proportions vary across this result. The original motion was kept.")

    # Sole probes: the SOMA surface like gemx_correct (needs vertices + skin weights), else the foot joints.
    groups, neutral_frame, probe_note = None, None, ""
    if result.vertices is not None and rig.skin_joints is not None and rig.skin_weights is not None:
        neutral_frame = _neutral_frame(quat_all)
        try:
            groups = sole_groups(neutral_surface(result, neutral_frame), rest.astype(np.float64))
        except ValueError as error:
            probe_note = f"{error} Foot joints were used instead."
    elif result.vertices is not None:
        probe_note = "No skin weights: sole probes come from the foot joints."
    probes_all = sample_surface(result.vertices, groups) if groups is not None else joint_probes(result.world, rig, ids)
    palms = palm_offsets(rig, rest)

    corrected_root = root_all.copy()
    corrected_quat = quat_all.copy()
    runs, warnings = [], []
    pieces = segments(result)  # gap-free runs: contacts never bridge a person leaving the view
    for a, b in pieces:
        def emit(kind, a=a, b=b, **info):
            done = info.get("current", 0) / max(info.get("total", 1), 1)
            report_progress(info.get("message", "Motion Correction"), .9 * (a + (b - a) * done) / total)

        root, quat, probes = root_all[a:b].copy(), quat_all[a:b].copy(), probes_all[a:b].copy()
        scores = np.ones((b - a, 4), dtype=np.float32)
        stay_plan = prepare_stay_in_place(options, root, probes, scores, fps, level, None)
        out_root, out_quat, report = correct_arrays(
            rest, root, quat, probes, scores, fps=fps, floor=level, preset=options["preset"], mode=options["mode"],
            pelvis_offset=options["pelvis_offset"], foot_enabled=options["foot_lock"], contact_ranges=None,
            emit=emit, body=None, stay_plan=stay_plan)
        report["hand_lock"] = apply_hands(rest, root, quat, out_root, out_quat, palms, fps, options["mode"],
                                          report["floor"], options["preset"], manual=None,
                                          enabled=options["hand_lock"], emit=emit)
        report["warning"] = " ".join(filter(None, (report["warning"], report["hand_lock"]["warning"])))
        corrected_root[a:b], corrected_quat[a:b] = out_root, out_quat
        runs.append(dict(report, range=[int(a), int(b)]))
        if report["warning"]:
            warnings.append(report["warning"] if len(pieces) == 1 else f"[{a}-{b}) {report['warning']}")

    report_progress("Motion Correction: baking the SOMA bones", .9)
    world = bake(result.world, rig.parents, rig.rest, ids, quat_all, corrected_quat, corrected_root - root_all)
    out = copy.copy(result)
    out.rig = dataclasses.replace(rig)
    out.world = world.astype(np.float32)
    out.frame_index = None if result.frame_index is None else np.array(result.frame_index, copy=True)
    out.params = {}  # native parameters no longer describe the motion
    # the overlay camera moves with the root, so the corrected body still sits on the person in the video
    out.camera = follow_root(result.camera, world[:, 0, :3, 3] - np.asarray(result.world, np.float64)[:, 0, :3, 3])
    out.person = copy.deepcopy(result.person)
    report_progress("Motion Correction: re-skinning the surface", .93)
    out.vertices = reskin(result, out.world)
    after = sample_surface(out.vertices, groups) if groups is not None else joint_probes(out.world, rig, ids)

    stances = [dict(s, start=s["start"] + run["range"][0], end=s["end"] + run["range"][0])
               for run in runs for s in run["segments"]]
    summary = dict(
        method="RGB MoCap Motion Correction (numpy port of the native anatomical leg solver)",
        options={k: options[k] for k in ("mode", "preset", "auto_floor", "floor", "pelvis_offset",
                                          "foot_lock", "hand_lock", "stay_in_place")},
        not_ported=list(NOT_PORTED), probe_source="surface" if groups is not None else "joints",
        neutral_frame=neutral_frame, frames=total, fps=fps,
        floor=runs[0]["floor"] if runs else None,
        contacts=int(sum(r["contacts"] for r in runs)),
        hand_contacts=int(sum(r["hand_lock"]["contacts"] for r in runs)),
        max_root_y_offset_m=max((r["max_root_y_offset_m"] for r in runs), default=0.),
        max_root_xz_offset_m=max((r["max_root_xz_offset_m"] for r in runs), default=0.),
        max_contact_goal_error_m=max((r["max_contact_goal_error_m"] for r in runs), default=0.),
        warning=" ".join(filter(None, warnings + [probe_note])),
        **surface_report(probes_all, after, dict(segments=stances), fps),
        **stance_slide(probes_all, after, stances, fps))
    if result.vertices is not None and out.vertices is None:
        summary["surface_dropped"] = "no skin weights to re-skin the surface"
    summary["seconds"] = time.perf_counter() - started
    summary["runs"] = runs
    out.meta = {**copy.deepcopy(result.meta), "correction": _plain(summary)}
    report_progress("Motion Correction: done", 1.)
    return out
