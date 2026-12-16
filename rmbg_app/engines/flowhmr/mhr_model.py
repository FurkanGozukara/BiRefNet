# Re-implemented from the TorchScript code in huggingface.co/facebook/sam-3d-body-dinov3 assets/mhr_model.pt @ 11aaa34 (pymomentum MHR body model)
"""Momentum Human Rig (MHR) forward pass in plain PyTorch.

Same maths and op order as the scripted model: identity blend shapes, parameter transform, joint
parameters -> local skeleton state (t, q xyzw, s), prefix-multiply to global state in float64, face
expressions, pose correctives (sparse linear -> ReLU -> linear), linear blend skinning.
Buffers are assigned from a state dict (any shape), so one instance can be shared by the body and hand heads.
"""
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BUFFERS = (
    "blend_shape.shape_vectors", "blend_shape.base_shape", "parameter_transform",
    "skeleton.joint_translation_offsets", "skeleton.joint_prerotations", "skeleton.pmi",
    "face_expressions.shape_vectors", "correctives.sparse_indices", "correctives.sparse_weight",
    "correctives.linear_weight", "lbs.inverse_bind_pose",
    "lbs.skin_indices", "lbs.skin_weights", "lbs.vert_indices")
INDEX_BUFFERS = ("skeleton.pmi", "correctives.sparse_indices", "lbs.skin_indices", "lbs.vert_indices")


# ---- quaternion / skeleton-state helpers (xyzw quaternions, state = t(3) q(4) s(1)) ----
def _q_normalize(q: Tensor) -> Tensor:
    return F.normalize(q, 2.0, -1, 1e-12)


def _q_multiply(q1: Tensor, q2: Tensor) -> Tensor:
    x1, y1, z1, w1 = torch.unbind(q1, -1)
    x2, y2, z2, w2 = torch.unbind(q2, -1)
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return torch.stack([x, y, z, w], -1)


def _q_rotate(q: Tensor, v: Tensor) -> Tensor:  # q assumed normalised
    r, axis = torch.narrow(q, -1, 3, 1), torch.narrow(q, -1, 0, 3)
    av = torch.cross(axis, v, -1)
    aav = torch.cross(axis, av, -1)
    return v + (av * r + aav) * 2


def _euler_xyz_to_q(e: Tensor) -> Tensor:
    roll, pitch, yaw = torch.unbind(e, -1)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return torch.stack([x, y, z, w], -1)


def _split(s: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    return s[..., :3], s[..., 3:7], s[..., 7:]


def _state_multiply(s1: Tensor, s2: Tensor) -> Tensor:
    while s1.dim() < s2.dim():
        s1 = s1.unsqueeze(0)
    t1, q1, c1 = _split(s1)
    t2, q2, c2 = _split(s2)
    q1, q2 = _q_normalize(q1), _q_normalize(q2)
    return torch.cat([t1 + c1 * _q_rotate(q1, t2), _q_multiply(q1, q2), c1 * c2], -1)


def _transform_points(s: Tensor, p: Tensor) -> Tensor:
    while s.dim() < p.dim():
        s = s.unsqueeze(0)
    t, q, c = _split(s)
    return t + _q_rotate(_q_normalize(_q_normalize(q)), c * p)  # scripted path normalises twice


def _batch_6d_from_xyz(r: Tensor) -> Tensor:
    rc, rs = torch.cos(r), torch.sin(r)
    cx, cy, cz = rc[..., 0], rc[..., 1], rc[..., 2]
    sx, sy, sz = rs[..., 0], rs[..., 1], rs[..., 2]
    col0 = torch.stack([cy * cz, cy * sz, -sy], -1)
    col1 = torch.stack([-cx * sz + sx * sy * cz, cx * cz + sx * sy * sz, sx * cy], -1)
    return torch.cat([col0, col1], -1)


class MHRModel(nn.Module):
    def __init__(self, pmi_sizes: List[int] = (), sparse_shape: Tuple[int, int] = (0, 0)):
        super().__init__()
        self.pmi_sizes = list(pmi_sizes)
        self.sparse_shape = tuple(int(v) for v in sparse_shape)
        for name in BUFFERS:
            self.register_buffer(name.replace(".", "__"), torch.empty(0), persistent=True)

    def buf(self, name: str) -> Tensor:
        return getattr(self, name.replace(".", "__"))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        for name in BUFFERS:
            key = prefix + name.replace(".", "__")
            if key not in state_dict:
                missing_keys.append(key)
                continue
            value = state_dict[key]
            if name in INDEX_BUFFERS:
                value = value.long()
            elif value.dtype != torch.float32:
                value = value.float()
            setattr(self, name.replace(".", "__"), value.to(self.buf(name).device))

    @classmethod
    def from_tensors(cls, tensors: Dict[str, Tensor], pmi_sizes, sparse_shape, device="cpu"):
        model = cls(pmi_sizes, sparse_shape)
        model.load_state_dict({k.replace(".", "__"): v for k, v in tensors.items()}, strict=True)
        return model.to(device)

    @property
    def num_vertices(self) -> int:
        return int(self.buf("blend_shape.base_shape").shape[0])

    def joint_parameters(self, model_parameters: Tensor, identity_coeffs: Tensor) -> Tensor:
        params = torch.cat([model_parameters, torch.zeros_like(identity_coeffs)], 1)
        return torch.einsum("dn,...n->...d", self.buf("parameter_transform"), params)

    def skeleton_state(self, joint_parameters: Tensor) -> Tensor:
        jp = joint_parameters
        if jp.shape[-1] != 7:
            jp = jp.view(*jp.shape[:-1], -1, 7)
        t = jp[..., :3] + self.buf("skeleton.joint_translation_offsets").unsqueeze(0)
        q = _q_multiply(self.buf("skeleton.joint_prerotations").unsqueeze(0), _euler_xyz_to_q(jp[..., 3:6]))
        s = torch.exp(jp[..., 6:] * 0.69314718246459961)
        local = torch.cat([t, q, s], -1)
        dtype = local.dtype
        state = local.clone().to(torch.float64)
        for index in torch.split(self.buf("skeleton.pmi"), self.pmi_sizes, 1):
            source, target = index[0], index[1]
            state1 = torch.index_select(state, -2, target)
            state2 = torch.index_select(state, -2, source)
            state.index_copy_(-2, source, _state_multiply(state1, state2))
        return state.to(dtype)

    def pose_correctives(self, joint_parameters: Tensor) -> Tensor:
        jp = joint_parameters.reshape(joint_parameters.shape[0], -1, 7)
        feat = _batch_6d_from_xyz(jp[:, 2:, 3:6])
        feat[:, :, 0] -= 1
        feat[:, :, 4] -= 1
        feat = feat.flatten(1, 2)
        weight = torch.sparse_coo_tensor(self.buf("correctives.sparse_indices"), self.buf("correctives.sparse_weight"),
                                         list(self.sparse_shape), check_invariants=False)
        hidden = torch.matmul(weight, feat.T).T
        out = F.linear(torch.relu(hidden), self.buf("correctives.linear_weight"))  # the scripted Linear has no bias
        return out.reshape(feat.shape[0], -1, 3)

    def skin(self, state: Tensor, rest: Tensor) -> Tensor:
        inv_bind = self.buf("lbs.inverse_bind_pose")
        while inv_bind.dim() < state.dim():
            inv_bind = inv_bind.unsqueeze(0)
        template = rest
        while template.dim() < state.dim():
            template = template.unsqueeze(0)
        template = template.expand(*state.shape[:-2], *template.shape[-2:])
        joint_state = _state_multiply(state, inv_bind)
        vert_idx = self.buf("lbs.vert_indices")
        moved = _transform_points(torch.index_select(joint_state, -2, self.buf("lbs.skin_indices")),
                                  torch.index_select(template, -2, vert_idx))
        weights = self.buf("lbs.skin_weights").unsqueeze(0).unsqueeze(2)
        return torch.zeros_like(template).index_add(-2, vert_idx, moved * weights)

    def forward(self, identity_coeffs: Tensor, model_parameters: Tensor, face_expr_coeffs: Tensor,
                apply_correctives: bool = True) -> Tuple[Tensor, Tensor]:
        rest = torch.einsum("nvd, ...n -> ...vd", self.buf("blend_shape.shape_vectors"), identity_coeffs) \
            + self.buf("blend_shape.base_shape")
        joint_parameters = self.joint_parameters(model_parameters, identity_coeffs)
        state = self.skeleton_state(joint_parameters)
        unposed = rest + torch.einsum("nvd, ...n -> ...vd", self.buf("face_expressions.shape_vectors"), face_expr_coeffs)
        if apply_correctives:
            unposed = unposed + self.pose_correctives(joint_parameters)
        return self.skin(state, unposed), state


# TorchScript attribute path -> our buffer name (used by the weight converter)
SCRIPT_NAMES = {
    "character_torch.blend_shape.shape_vectors": "blend_shape.shape_vectors",
    "character_torch.blend_shape.base_shape": "blend_shape.base_shape",
    "character_torch.parameter_transform.parameter_transform": "parameter_transform",
    "character_torch.skeleton.joint_translation_offsets": "skeleton.joint_translation_offsets",
    "character_torch.skeleton.joint_prerotations": "skeleton.joint_prerotations",
    "character_torch.skeleton.pmi": "skeleton.pmi",
    "face_expressions_model.shape_vectors": "face_expressions.shape_vectors",
    "pose_correctives_model.pose_dirs_predictor.0.sparse_indices": "correctives.sparse_indices",
    "pose_correctives_model.pose_dirs_predictor.0.sparse_weight": "correctives.sparse_weight",
    "pose_correctives_model.pose_dirs_predictor.2.weight": "correctives.linear_weight",
    "character_torch.linear_blend_skinning.inverse_bind_pose": "lbs.inverse_bind_pose",
    "character_torch.linear_blend_skinning.skin_indices_flattened": "lbs.skin_indices",
    "character_torch.linear_blend_skinning.skin_weights_flattened": "lbs.skin_weights",
    "character_torch.linear_blend_skinning.vert_indices_flattened": "lbs.vert_indices",
}
