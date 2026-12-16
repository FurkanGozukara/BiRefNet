# Vendored from PyPI py-soma-x 0.3.3 (wheel sha256 5f00e86d447f9c69085ab48fe65556944f8ac244607035c5ece97111021df3dd): soma/body/soma.py, soma/geometry/{skeleton_transfer,batched_skinning,rig_utils,transforms,lbs}.py, soma/procedural_transforms.py, soma/correctives_model.py; pure torch on a compiled constant asset.
"""SOMA-X MID body (77 public joints + virtual Root, 18056 vertices) in pure torch.

Reproduces ``SOMALayer(identity_model_type="soma", lod="mid", mode="warp", output_unit=METERS,
enable_procedural_transforms=True, reference_pose={"version": "0.2.0"})`` with pose correctives, as
GEM-X (SomaFixedGs1BodyAdapter) and RGB MoCap evaluate it: ``prepare`` = identity PCA + skeleton
transfer + public-rig repose + procedural twist expansion; ``pose`` = reference-pose joint orient,
corrective MLP, bone scales, public FK, twist-joint expansion and top-8 linear blend skinning.

All constants (PCA basis, RBF joint regressor, bind rigs, skinning weights, procedural twist
buffers, correctives) come from one safetensors file written by the offline compiler
(dev_work/mocap_gemx/scripts/compile_soma.py), so no USD, JSON sidecar, Warp or scipy is needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import torch
from torch import nn

NEWTON_SCHULZ_ITERS = 30
AUTO_ROTATION_PRIOR_STRENGTH = 0.05
AUTO_ROTATION_DEGENERATE_THRESHOLD = 1e-6


# ----------------------------------------------------------------------------- transforms

def SE3_from_Rt(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    upper = torch.cat([R, t[..., None]], dim=-1)
    last = torch.zeros(*upper.shape[:-2], 1, 4, dtype=R.dtype, device=R.device)
    last[..., 0, 3] = 1.0
    return torch.cat([upper, last], dim=-2)


def SE3_inverse(T: torch.Tensor) -> torch.Tensor:
    R_T = T[..., :3, :3].swapaxes(-2, -1)
    return SE3_from_Rt(R_T, -(R_T @ T[..., :3, 3:4])[..., 0])


def batch_rodrigues(rot_vecs: torch.Tensor) -> torch.Tensor:
    """(N,3) axis-angle -> (N,3,3), with the Taylor branch of soma.geometry.lbs.batch_rodrigues."""
    n = rot_vecs.shape[0]
    theta = torch.norm(rot_vecs, dim=1, keepdim=True)
    rx, ry, rz = torch.split(rot_vecs, 1, dim=1)
    zeros = torch.zeros((n, 1), dtype=rot_vecs.dtype, device=rot_vecs.device)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view(n, 3, 3)
    ident = torch.eye(3, dtype=rot_vecs.dtype, device=rot_vecs.device)[None]
    mask = theta > 1e-4
    safe = torch.where(mask, theta, torch.ones_like(theta))
    c1 = torch.where(mask, torch.sin(safe) / safe, torch.ones_like(theta))
    c2 = torch.where(mask, (1 - torch.cos(safe)) / (safe * safe), torch.full_like(theta, 0.5))
    return ident + c1[..., None] * K + c2[..., None] * torch.bmm(K, K)


def compute_covariance(A, B, eps=1e-8):
    H = torch.einsum("...ni,...nj->...ij", A, B)
    if A.shape[-2] >= 2:
        p0, p1 = A[..., 0, :], A[..., 1, :]
        q0, q1 = B[..., 0, :], B[..., 1, :]
        n_src, n_dst = torch.cross(p0, p1, dim=-1), torch.cross(q0, q1, dim=-1)
        len_src = torch.linalg.norm(n_src, dim=-1, keepdim=True)
        len_dst = torch.linalg.norm(n_dst, dim=-1, keepdim=True)
        v_src = n_src * (torch.linalg.norm(p0, dim=-1, keepdim=True) / (len_src + eps))
        v_dst = n_dst * (torch.linalg.norm(q0, dim=-1, keepdim=True) / (len_dst + eps))
        valid = (len_src[..., 0] > 1e-9) & (len_dst[..., 0] > 1e-9)
        if torch.any(valid):
            contrib = torch.einsum("...i,...j->...ij", v_src, v_dst)
            H = H + torch.where(valid[..., None, None].expand(H.shape), contrib, 0.0)
    return H


def kabsch(H):
    U, _, Vh = torch.linalg.svd(H)
    det_sign = torch.where(torch.linalg.det(U @ Vh.swapaxes(-2, -1)) < 0, -1.0, 1.0)
    D = torch.eye(3, dtype=H.dtype, device=H.device).expand(H.shape).clone()
    D[..., -1, -1] = det_sign
    return U @ D @ Vh


def newton_schulz(H, num_iters=NEWTON_SCHULZ_ITERS, eps=1e-8):
    max_row_sum = torch.abs(H).sum(dim=-1).max(dim=-1, keepdim=True)[0].unsqueeze(-1)
    R = H / (max_row_sum + eps)
    I3 = torch.eye(3, dtype=H.dtype, device=H.device).expand(H.shape)
    for _ in range(num_iters):
        R = R @ (3.0 * I3 - R.swapaxes(-2, -1) @ R) * 0.5
    sign = torch.where(torch.linalg.det(R) < 0, -1.0, 1.0)
    out = R.clone()
    out[..., :, 2] = R[..., :, 2] * sign[..., None]
    return out


def _regularize(H, rank_threshold=AUTO_ROTATION_DEGENERATE_THRESHOLD, eps=1e-8):
    scale = torch.abs(H).sum(dim=-1).amax(dim=-1).clamp_min(eps)
    volume = torch.linalg.det(H).abs() / scale.pow(3)
    weight = ((rank_threshold - volume) / rank_threshold).clamp(0.0, 1.0)
    eye = torch.eye(3, dtype=H.dtype, device=H.device).expand(H.shape)
    return H + (AUTO_ROTATION_PRIOR_STRENGTH * weight * scale)[..., None, None] * eye


def _valid_rotations(R, tol=1e-2):
    finite = torch.isfinite(R).all(dim=(-2, -1))
    det = torch.linalg.det(R)
    det_ok = torch.isfinite(det) & (det > 0.0) & ((det - 1.0).abs() <= tol)
    eye = torch.eye(3, dtype=R.dtype, device=R.device)
    ortho = (R.swapaxes(-2, -1) @ R - eye).abs().amax(dim=(-2, -1))
    return finite & det_ok & torch.isfinite(ortho) & (ortho <= tol)


def rodrigues_rotation(a, b, eps=1e-8):
    """Shortest-arc rotation R with R @ b ~ a (scipy align_vectors for one pair)."""
    a_u = a / torch.clamp(torch.linalg.norm(a, dim=-1, keepdim=True), min=eps)
    b_u = b / torch.clamp(torch.linalg.norm(b, dim=-1, keepdim=True), min=eps)
    dot = torch.clamp((a_u * b_u).sum(dim=-1, keepdim=True), -1.0, 1.0)
    v = torch.cross(b_u, a_u, dim=-1)
    z = torch.zeros_like(v[..., 0])
    vx, vy, vz = v.unbind(-1)
    S = torch.stack([torch.stack([z, -vz, vy], -1), torch.stack([vz, z, -vx], -1),
                     torch.stack([-vy, vx, z], -1)], -2)
    eye = torch.eye(3, dtype=a.dtype, device=a.device).expand(a.shape[:-1] + (3, 3))
    R = eye + S + (1.0 / (1.0 + dot[..., None])) * (S @ S)
    anti = dot[..., 0] < -1.0 + 1e-6
    if torch.any(anti):
        b_anti = b_u[anti]
        y = torch.zeros_like(b_anti)
        y[..., 1] = 1.0
        x = torch.zeros_like(b_anti)
        x[..., 0] = 1.0
        w = torch.where((torch.abs(b_anti[..., 0]) > 0.6)[..., None], y, x)
        axis = torch.cross(b_anti, w, dim=-1)
        axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True)
        R[anti] = 2.0 * axis[..., :, None] * axis[..., None, :] - torch.eye(3, dtype=a.dtype, device=a.device)
    return R


def align_vectors(A, B, eps=1e-8):
    """Rotation C with C @ b ~ a ('auto': Newton-Schulz polar factor, Kabsch fallback)."""
    if A.shape[-2] == 1:
        return rodrigues_rotation(A[..., 0, :], B[..., 0, :], eps=eps)
    H = _regularize(compute_covariance(A, B, eps=eps), eps=eps)
    R = newton_schulz(H, eps=eps)
    bad = ~_valid_rotations(R) | (torch.linalg.det(H) < 0)
    if not torch.any(bad):
        return R
    return torch.where(bad[..., None, None], kabsch(H), R)


def _align_sets(A, B, seg, counts, eps=1e-8):
    """align_vectors for many variable-size sets at once: rows A[n], B[n] belong to set seg[n] (sets ordered,
    rows of a set contiguous and in order). Returns (S, 3, 3) with S = len(counts)."""
    S = counts.shape[0]
    H = torch.zeros(S, 3, 3, dtype=A.dtype, device=A.device)
    H.index_add_(0, seg, A[:, :, None] * B[:, None, :])
    first = torch.cumsum(counts, 0) - counts
    two = counts >= 2
    if bool(two.any()):  # compute_covariance's virtual normal from each set's first two pairs
        i0, i1 = first[two], first[two] + 1
        p0, p1, q0, q1 = A[i0], A[i1], B[i0], B[i1]
        n_src, n_dst = torch.cross(p0, p1, dim=-1), torch.cross(q0, q1, dim=-1)
        len_src = torch.linalg.norm(n_src, dim=-1, keepdim=True)
        len_dst = torch.linalg.norm(n_dst, dim=-1, keepdim=True)
        v_src = n_src * (torch.linalg.norm(p0, dim=-1, keepdim=True) / (len_src + eps))
        v_dst = n_dst * (torch.linalg.norm(q0, dim=-1, keepdim=True) / (len_dst + eps))
        valid = (len_src[..., 0] > 1e-9) & (len_dst[..., 0] > 1e-9)
        contrib = torch.einsum("...i,...j->...ij", v_src, v_dst)
        H[two] = H[two] + torch.where(valid[..., None, None], contrib, 0.0)
    Hr = _regularize(H, eps=eps)
    R = newton_schulz(Hr, eps=eps)
    bad = ~_valid_rotations(R) | (torch.linalg.det(Hr) < 0)
    if bool(bad.any()):
        R = torch.where(bad[..., None, None], kabsch(Hr), R)
    one = counts == 1
    if bool(one.any()):  # single pair: shortest-arc rotation
        i = first[one]
        R[one] = rodrigues_rotation(A[i], B[i], eps=eps)
    return R


# ----------------------------------------------------------------------------- quaternions (x, y, z, w)

def _q_normalize(q, eps=1e-12):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def _q_standardize(q):
    q = _q_normalize(q)
    return torch.where(q[..., 3:] < 0.0, -q, q)


def _q_conjugate(q):
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def _q_multiply(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


def _matrix_to_quaternion(R):
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    sq = torch.stack((1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22,
                      1.0 - m00 - m11 + m22, 1.0 + m00 + m11 + m22), dim=-1)
    xx, yy, zz, ww = sq.unbind(-1)
    xy, xz, yz = m01 + m10, m02 + m20, m12 + m21
    xw, yw, zw = m21 - m12, m02 - m20, m10 - m01
    cand = torch.stack((torch.stack((xx, xy, xz, xw), -1), torch.stack((xy, yy, yz, yw), -1),
                        torch.stack((xz, yz, zz, zw), -1), torch.stack((xw, yw, zw, ww), -1)), dim=-2)
    largest = sq.argmax(dim=-1)
    q = cand.gather(-2, largest[..., None, None].expand(largest.shape + (1, 4))).squeeze(-2)
    return _q_standardize(q)


def _twist_angle(q, axis: int):
    qs = _q_standardize(q)
    half = _q_normalize(torch.cat((qs[..., :3], qs[..., 3:] + 1.0), dim=-1))
    return 4.0 * torch.atan2(half[..., axis], half[..., 3])


def _single_axis_rotations(angles, axis: int, signs):
    a = angles * signs[None]
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    if axis == 0:
        v = (o, z, z, z, c, -s, z, s, c)
    elif axis == 1:
        v = (c, z, s, z, o, z, -s, z, c)
    else:
        v = (c, -s, z, s, c, z, z, z, o)
    return torch.stack(v, dim=-1).reshape(*angles.shape, 3, 3)


# ----------------------------------------------------------------------------- rig helpers

def joint_world_to_local(world: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    """(..., J, 4, 4) world -> local; a self-parented root keeps its world transform."""
    local = SE3_inverse(world)[..., parents, :, :] @ world
    self_parent = parents == torch.arange(len(parents), device=parents.device)
    if self_parent.any():
        local[..., self_parent, :, :] = world[..., self_parent, :, :]
    return local


def skeleton_levels(parents: torch.Tensor):
    p = parents.tolist()
    depth = [0] * len(p)
    for i in range(1, len(p)):
        depth[i] = depth[p[i]] + 1
    levels = []
    for d in range(1, max(depth) + 1):
        ids = [i for i in range(len(p)) if depth[i] == d]
        levels.append((torch.tensor(ids, dtype=torch.long, device=parents.device),
                       torch.tensor([p[i] for i in ids], dtype=torch.long, device=parents.device)))
    return levels


def local_to_world(local: torch.Tensor, levels) -> torch.Tensor:
    """(B, J, 4, 4) level-order forward kinematics."""
    B = local.shape[0]
    world = local.clone()
    for ids, pids in levels:
        n = ids.shape[0]
        world[:, ids] = torch.bmm(world[:, pids].reshape(B * n, 4, 4),
                                  local[:, ids].reshape(B * n, 4, 4)).reshape(B, n, 4, 4)
    return world


def skin(rest: torch.Tensor, bones: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Top-K linear blend skinning: rest (B|1, V, 3), bones (B, J, 4, 4) -> (B, V, 3)."""
    B = bones.shape[0]
    K = idx.shape[1]
    out = None
    for k in range(K):
        T = bones[:, idx[:, k]]  # (B, V, 4, 4)
        p = (T[..., :3, :3] @ rest[..., None])[..., 0] + T[..., :3, 3]
        term = w[None, :, k, None] * p
        out = term if out is None else out + term
    return out.expand(B, -1, -1) if out.shape[0] != B else out


# ----------------------------------------------------------------------------- model

@dataclass
class SomaIdentity:
    """Per-clip state from SomaBody.prepare (one identity, broadcast over frames)."""
    rest: torch.Tensor                # (V, 3) repose rest shape
    inverse_bind: torch.Tensor        # (Jt, 4, 4)
    target_local_rot: torch.Tensor    # (Jt, 3, 3)
    target_local_t: torch.Tensor      # (Jt, 3) bone-scaled
    public_local_t: torch.Tensor      # (78, 3) bone-scaled


class SomaBody(nn.Module):
    """Pure torch SOMA MID body. ``load`` reads the compiled safetensors file."""

    def __init__(self, tensors: dict[str, torch.Tensor], meta: dict):
        super().__init__()
        self.meta = meta
        self.public_names = tuple(meta["public_joint_names"])
        if len(self.public_names) != 78 or self.public_names[:2] != ("Root", "Hips"):
            raise ValueError("unexpected SOMA public rig")
        self.mode_names = tuple(meta["pt_mode_names"])
        if self.mode_names != ("aligned_x_swing_twist",):
            raise ValueError(f"unsupported SOMA twist extraction {self.mode_names}")
        self.twist_axis = int(meta["pt_single_twist_axis"])
        self.use_tanh = bool(meta["corr_use_tanh"])
        self.unit = float(meta["identity_unit_conversion"])
        f32 = torch.float32
        for k, v in tensors.items():
            v = v.to(f32) if v.is_floating_point() else v.long()
            self.register_buffer(k.replace(".", "_"), v, persistent=False)
        self.faces = tensors["faces"].to(torch.int64)
        self.V = int(self.bind_shape.shape[0])
        # skeleton-transfer constants on the public rig (it is the target rig restricted to public joints)
        pub = self.public_transform_joint_indices
        self.register_buffer("st_bind_world", self.target_bind_world[pub].clone(), persistent=False)
        rows = torch.repeat_interleave(torch.arange(78), self.st_rbf_crow[1:] - self.st_rbf_crow[:-1])
        self.register_buffer("st_rbf_row", rows, persistent=False)
        parents = self.public_parents.tolist()
        self._kids = [[] for _ in parents]
        for i in range(1, len(parents)):
            self._kids[parents[i]].append(i)
        offsets = torch.cumsum(self.st_skin_counts, 0) - self.st_skin_counts
        self.skin_slices = [(int(o), int(o + c)) for o, c in zip(offsets, self.st_skin_counts)]
        # flattened per-joint sets for the batched skeleton transfer (same order as the per-joint loop)
        self.register_buffer("st_skin_seg", torch.repeat_interleave(torch.arange(78), self.st_skin_counts),
                             persistent=False)
        kid_seg = [i for i in range(78) for _ in self._kids[i]]
        self.register_buffer("st_kid", torch.tensor([k for i in range(78) for k in self._kids[i]]), persistent=False)
        self.register_buffer("st_kid_seg", torch.tensor(kid_seg), persistent=False)
        self.register_buffer("st_kid_counts", torch.tensor([len(k) for k in self._kids]), persistent=False)
        ends = [i for i in range(1, 78) if not self._kids[i]]
        self.register_buffer("st_end", torch.tensor(ends), persistent=False)
        self.register_buffer("st_end_parent", torch.tensor([parents[i] for i in ends]), persistent=False)
        self.register_buffer("st_mid", torch.tensor([i for i in range(1, 78) if self._kids[i]]), persistent=False)
        self._levels = {}

    @classmethod
    def load(cls, path: str, device="cpu") -> "SomaBody":
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            meta = json.loads(f.metadata()["meta"])
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        return cls(tensors, meta).to(device)

    def _lv(self, name: str, parents: torch.Tensor):
        key = (name, str(parents.device))
        if key not in self._levels:
            self._levels[key] = skeleton_levels(parents)
        return self._levels[key]

    # -- identity -------------------------------------------------------------------------------
    @torch.no_grad()
    def identity_rest(self, identity: torch.Tensor) -> torch.Tensor:
        c = identity.reshape(1, -1).float() * torch.sqrt(self.pca_eigenvalues)
        shape = self.pca_mean[None] + c @ self.pca_matrix.T
        return shape.reshape(self.V, 3) * self.unit

    @torch.no_grad()
    def fit_skeleton(self, rest: torch.Tensor) -> torch.Tensor:
        """Skeleton transfer on the public rig: RBF joint positions + per-joint Kabsch rotations.

        All joints at once (the reference loops over joints; each joint only reads its own bind rotation, end
        joints then copy their parent's result), so the cost is a few hundred kernels instead of ~25k."""
        t = torch.zeros(78, 3, dtype=rest.dtype, device=rest.device)
        t.index_add_(0, self.st_rbf_row, self.st_rbf_val[:, None] * rest[self.st_rbf_col])
        bind = self.st_bind_world
        bt = bind[:, :3, 3]
        seg = self.st_skin_seg
        vids = self.st_skin_vids
        R_init = _align_sets(rest[vids] - t[seg], self.bind_shape[vids] - bt[seg], seg, self.st_skin_counts)
        ks, kid = self.st_kid_seg, self.st_kid
        child_orig = (R_init[ks] @ (bt[kid] - bt[ks])[..., None])[..., 0]
        R_child = _align_sets(t[kid] - t[ks], child_orig, ks, self.st_kid_counts)
        R = bind[:, :3, :3].clone()
        mid = self.st_mid
        R[mid] = R_child[mid] @ R_init[mid] @ R[mid]
        R[self.st_end] = R[self.st_end_parent]  # end joints copy the parent's rotation
        return SE3_from_Rt(R, t)

    def _expand(self, public_bind: torch.Tensor) -> torch.Tensor:
        target = self.target_bind_world.clone()
        target[self.public_transform_joint_indices] = public_bind
        target[:, :3, 3] = self.pt_translation_parameter_matrix @ target[:, :3, 3]
        return target

    @torch.no_grad()
    def prepare(self, identity: torch.Tensor, scale57: torch.Tensor) -> SomaIdentity:
        """identity (128,), scale57 (57,) = [1, local56] as GEM-X predicts them."""
        scale57 = scale57.reshape(-1).float()
        if scale57.shape[0] != 57 or abs(float(scale57[0]) - 1.0) > 1e-6:
            raise ValueError("scale_params must be [1, local56]")
        rest = self.identity_rest(identity)
        bind = self._expand(self.fit_skeleton(rest))
        pub = self.public_transform_joint_indices
        pparents = self.public_parents
        # repose through the public rig (absolute target bind-local rotations, floor at the lowest joint)
        public_bind = bind[pub]
        local = joint_world_to_local(public_bind, pparents)
        inv_public = SE3_inverse(public_bind)
        local_t = local[:, :3, 3].clone()
        local_t[1, 0] = 0.0
        local_t[1, 2] = 0.0
        rot = self.target_bind_local[pub][:, :3, :3]
        world = local_to_world(SE3_from_Rt(rot, local_t)[None], self._lv("public", pparents))[0]
        world[:, 1, 3] -= world[:, 1, 3].min()
        rest = skin(rest[None], (world @ inv_public)[None], self.public_skin_idx, self.public_skin_w)[0]
        world[0] = torch.eye(4, dtype=world.dtype, device=world.device)
        bind = self._expand(world)
        # rebind the target rig
        tlocal = joint_world_to_local(bind, self.target_parents)
        slocal = joint_world_to_local(bind[pub], pparents)
        scales = torch.ones(78, dtype=rest.dtype, device=rest.device)
        scales[self.bone_scale_public_joint_indices] = torch.cat(
            (scale57[1:], torch.ones(4, dtype=rest.dtype, device=rest.device))).to(rest)
        tscale = scales[self.target_to_public_joint_indices].clone()
        tscale[self.twist_scale_target_ids] = scales[self.twist_scale_public_ids]
        return SomaIdentity(
            rest=rest,
            inverse_bind=SE3_inverse(bind),
            target_local_rot=tlocal[:, :3, :3].contiguous(),
            target_local_t=tlocal[:, :3, 3] * tscale[:, None],
            public_local_t=slocal[:, :3, 3] * scales[:, None],
        )

    # -- pose -----------------------------------------------------------------------------------
    def _twist_rotations(self, public_world: torch.Tensor) -> torch.Tensor:
        Rw = public_world[..., :3, :3]
        joints = self.pt_aligned_virtual_joint_ids
        q_cur = _matrix_to_quaternion(Rw[:, joints])
        q_bind_inv = _q_conjugate(self.pt_source_bind_quaternions[joints])
        q_align = self.pt_segment_bind_align_quaternions[self.pt_aligned_virtual_segment_ids][None]
        q = _q_normalize(_q_multiply(_q_multiply(q_cur, q_bind_inv[None]), q_align))
        S = self.pt_segment_source_ids.numel()
        q_end, q_start, q_parent = q[:, :S], q[:, S:2 * S], q[:, 2 * S:]
        local_twist = _twist_angle(_q_normalize(_q_multiply(_q_conjugate(q_start), q_end)), 0)
        inherited = _twist_angle(_q_normalize(_q_multiply(_q_conjugate(q_parent), q_start)), 0)
        values = torch.zeros(Rw.shape[0], 78, dtype=Rw.dtype, device=Rw.device)
        values[:, self.pt_segment_end_source_ids] = local_twist
        rev = self.pt_segment_reverse_mask.bool()
        if rev.any():
            values[:, self.pt_segment_start_source_ids[rev]] = inherited[:, rev]
        angles = values @ self.pt_rotation_parameter_matrices_by_mode[0].T
        return _single_axis_rotations(angles, self.twist_axis, self.pt_twist_axis_signs)

    def correctives(self, public_abs: torch.Tensor) -> torch.Tensor:
        B = public_abs.shape[0]
        x = self.corr_bindpose.transpose(-1, -2)[None] @ public_abs
        x = x - torch.diag(torch.tensor([1.0, 1.0, 0.0], dtype=x.dtype, device=x.device))
        z = torch.relu(x[..., :, :2].reshape(B, -1) @ self.corr_w1)
        if self.use_tanh:
            z = torch.tanh(z)
        C = int(self.meta["corr_C"])
        zg = z.view(B, -1, C)[:, self.corr_pair_joint]           # (B, P, C)
        contrib = torch.einsum("bpc,pcx->bpx", zg, self.corr_pair_w)
        out = torch.zeros(B, self.V, 3, dtype=z.dtype, device=z.device)
        return out.index_add_(1, self.corr_pair_vertex, contrib)

    @torch.no_grad()
    def pose(self, ident: SomaIdentity, global_orient: torch.Tensor, body_pose: torch.Tensor,
             transl: torch.Tensor, vertices: bool = True):
        """(B,3), (B,228), (B,3) axis-angle params -> public transforms (B,78,4,4), vertices (B,V,3)|None."""
        B = global_orient.shape[0]
        dev, dt = self.bind_shape.device, torch.float32
        poses = torch.cat((global_orient.reshape(B, 1, 3), body_pose.reshape(B, 76, 3)), 1).to(dev, dt)
        R = batch_rodrigues(poses.reshape(-1, 3)).reshape(B, 77, 3, 3)
        R = torch.cat((torch.eye(3, dtype=dt, device=dev).expand(B, 1, 3, 3), R), 1)
        public_abs = self.reference_orient_parent_t[None] @ R @ self.reference_orient[None]
        local_t = ident.public_local_t[None].expand(B, -1, -1).clone()
        local_t[:, 1] = transl.reshape(B, 3).to(dev, dt)
        public_world = local_to_world(SE3_from_Rt(public_abs, local_t), self._lv("public", self.public_parents))
        if not vertices:
            return public_world, None
        rest = ident.rest[None] + self.correctives(public_abs)
        # expand to the procedural twist rig
        Jt = self.target_parents.shape[0]
        target = torch.eye(4, dtype=dt, device=dev).expand(B, Jt, 4, 4).clone()
        target[:, self.pt_control_target_ids] = public_world[:, self.pt_control_source_ids]
        tw = self.pt_twist_target_ids
        twist_local = SE3_from_Rt(ident.target_local_rot[tw][None] @ self._twist_rotations(public_world),
                                  ident.target_local_t[tw][None].expand(B, -1, -1))
        target[:, tw] = target[:, self.pt_twist_parent_target_ids] @ twist_local
        bones = target @ ident.inverse_bind[None]
        return public_world, skin(rest, bones, self.target_skin_idx, self.target_skin_w)
