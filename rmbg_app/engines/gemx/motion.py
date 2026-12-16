# Vendored from NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/motion/network/{r3_matched,attention,rotary,mlp}.py, gem/motion/frontend/observation.py, gem/motion/pipeline.py, gem/motion/codec/{soma_native_fixed_gs1,world,stats}.py, gem/common/geometry/{rotations,trajectory}.py, gem/common/camera.py, gem/motion/postprocess/smoothing.py (gaussian_smooth).
"""GEM-X temporal Motion model (native SOMA77 observations) and its parameter decoder / world rollout.

The constant diffusion timestep embedding and the all-zero motion half of ``add_cond_linear`` are folded
into one bias in the hosted file; everything else keeps the released layout. Inputs are the per-frame
Native77 keypoints, square boxes, intrinsics, camera angular velocity (identity for a fixed camera) and
the Pose tokens; outputs are native SOMA parameters in camera and in gravity-view world coordinates.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LATENT, LAYERS, HEADS, OUT, MAX_LEN, JOINTS = 512, 12, 8, 655, 120, 77
CAM_ANGVEL_MEAN = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
CAM_ANGVEL_STD = (0.001, 0.1, 0.1, 0.1, 0.001, 0.1)
PRED_CAM_MEAN = (1.0606, -0.0027, 0.2702)
PRED_CAM_STD = (0.1784, 0.0956, 0.0764)


# ----------------------------------------------------------------------------- rotations (real-first quaternions)

def quaternion_to_matrix(q):
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    o = torch.stack((1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                     two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                     two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return o.reshape(q.shape[:-1] + (3, 3))


def _sqrt_positive_part(x):
    return torch.where(x > 0, torch.sqrt(x.clamp_min(0)), torch.zeros_like(x))


def matrix_to_quaternion(m):
    batch = m.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(m.reshape(batch + (9,)), -1)
    q_abs = _sqrt_positive_part(torch.stack((1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
                                             1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), -1))
    cand = torch.stack((
        torch.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), -1),
        torch.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), -1),
        torch.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), -1),
        torch.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), -1)), -2)
    cand = cand / (2.0 * q_abs[..., None].max(torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)))
    idx = q_abs.argmax(-1, keepdim=True)
    out = torch.gather(cand, -2, idx.unsqueeze(-1).expand(list(batch) + [1, 4])).squeeze(-2)
    return torch.where(out[..., 0:1] < 0, -out, out)


def axis_angle_to_quaternion(aa):
    angles = torch.norm(aa, p=2, dim=-1, keepdim=True)
    half = 0.5 * angles
    small = angles.abs() < 1e-6
    safe = torch.where(small, torch.ones_like(angles), angles)
    ratio = torch.where(small, 0.5 - angles * angles / 48, torch.sin(half) / safe)
    return torch.cat((torch.cos(half), aa * ratio), -1)


def quaternion_to_axis_angle(q):
    norms = torch.norm(q[..., 1:], p=2, dim=-1, keepdim=True)
    half = torch.atan2(norms, q[..., :1])
    return q[..., 1:] / (0.5 * torch.sinc(half / torch.pi))


def axis_angle_to_matrix(aa):
    return quaternion_to_matrix(axis_angle_to_quaternion(aa))


def matrix_to_axis_angle(m):
    return quaternion_to_axis_angle(matrix_to_quaternion(m))


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), -2)


# ----------------------------------------------------------------------------- network

def _rope(x, positions, inv_freq):
    with torch.autocast(device_type=x.device.type, enabled=False):
        enc = (positions.float()[..., None] * inv_freq).repeat_interleave(2, -1)[:, None]
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        first, second = pairs.unbind(-1)
        rotated = torch.stack((-second, first), -1).flatten(-2)
        return x.float() * enc.cos() + rotated * enc.sin()


class _Mlp(nn.Module):
    def __init__(self, i, h, o, tanh=False):
        super().__init__()
        self.fc1 = nn.Linear(i, h)
        self.fc2 = nn.Linear(h, o)
        self.tanh = tanh

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh" if self.tanh else "none"))


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(LATENT, LATENT)
        self.key = nn.Linear(LATENT, LATENT)
        self.value = nn.Linear(LATENT, LATENT)
        self.proj = nn.Linear(LATENT, LATENT)
        hd = LATENT // HEADS
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)

    def forward(self, x, mask, positions):
        B, L, _ = x.shape
        q = self.query(x).reshape(B, L, HEADS, -1).transpose(1, 2)
        k = self.key(x).reshape(B, L, HEADS, -1).transpose(1, 2)
        v = self.value(x).reshape(B, L, HEADS, -1).transpose(1, 2)
        q = _rope(q, positions, self.inv_freq).to(v.dtype)
        k = _rope(k, positions, self.inv_freq).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / math.sqrt(LATENT // HEADS))
        return self.proj(out.transpose(1, 2).reshape(B, L, -1))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(LATENT, eps=1e-6)
        self.attn = _Attention()
        self.norm2 = nn.LayerNorm(LATENT, eps=1e-6)
        self.mlp = _Mlp(LATENT, 4 * LATENT, LATENT, tanh=True)
        self.gate_msa = nn.Parameter(torch.zeros(1, 1, LATENT))
        self.gate_mlp = nn.Parameter(torch.zeros(1, 1, LATENT))

    def forward(self, x, mask, positions):
        x = x + self.gate_msa * self.attn(self.norm1(x), mask, positions)
        return x + self.gate_mlp * self.mlp(self.norm2(x))


class _Embed(nn.Module):
    """Linear -> SiLU -> Linear (the camera condition embedders)."""

    def __init__(self, i):
        super().__init__()
        self.fc1 = nn.Linear(i, LATENT)
        self.fc2 = nn.Linear(LATENT, LATENT)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


class _ImgEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.proj = nn.Linear(1024, LATENT)

    def forward(self, x):
        return self.proj(self.norm(x))


def window_mask(T: int, device) -> torch.Tensor | None:
    """SDPA keep-mask of the trained 120-frame attention window (None when the clip fits in one window)."""
    if T <= MAX_LEN:
        return None
    i = torch.arange(T, device=device)
    start = torch.clamp(torch.clamp(i - MAX_LEN // 2, min=0), max=T - MAX_LEN)
    stop = torch.clamp(torch.clamp(i + MAX_LEN // 2, max=T), min=MAX_LEN)
    j = torch.arange(T, device=device)[None]
    return (j >= start[:, None]) & (j < stop[:, None])


class MotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.learned_pos_linear = nn.Linear(2, 32)
        self.learned_pos_params = nn.Parameter(torch.zeros(JOINTS, 32))
        self.embed_noisyobs = _Mlp(JOINTS * 32, 2 * LATENT, LATENT)
        self.cliffcam_embedder = _Embed(3)
        self.cam_angvel_embedder = _Embed(6)
        self.imgseq_embedder = _ImgEmbed()
        self.add_cond_linear = nn.Linear(LATENT, LATENT)  # timestep embedding folded into the bias
        self.blocks = nn.ModuleList(_Block() for _ in range(LAYERS))
        self.final_layer = _Mlp(LATENT, LATENT, OUT)
        self.pred_cam_head = _Mlp(LATENT, LATENT, 3)
        self.static_conf_head = _Mlp(LATENT, LATENT, 6)
        self.register_buffer("stats_mean", torch.zeros(OUT))
        self.register_buffer("stats_std", torch.ones(OUT))

    def forward(self, obs, cliff, cam_angvel, imgseq, positions):
        """obs (B,T,77,3) crop-normalised, cliff (B,T,3), cam_angvel (B,T,6), imgseq (B,T,1024), positions (B,T)."""
        B, T = obs.shape[:2]
        visible = obs[..., 2:3] > 0.5
        coords = obs[..., :2].masked_fill(~visible, 0)
        enc = torch.where(visible, self.learned_pos_linear(coords), self.learned_pos_params).flatten(-2)
        x = (self.embed_noisyobs(enc) + self.cliffcam_embedder(cliff)
             + self.cam_angvel_embedder((cam_angvel - cam_angvel.new_tensor(CAM_ANGVEL_MEAN))
                                        / cam_angvel.new_tensor(CAM_ANGVEL_STD))
             + self.imgseq_embedder(imgseq))
        x = self.add_cond_linear(x)
        mask = window_mask(T, x.device)
        for block in self.blocks:
            x = block(x, mask, positions)
        sample = self.final_layer(x).float()
        static = sample[..., 456:640].mean(1, keepdim=True).expand(-1, T, -1)  # identity + log-scale averaged
        sample = torch.cat((sample[..., :456], static, sample[..., 640:]), -1)
        cam = self.pred_cam_head(x).float() * x.new_tensor(PRED_CAM_STD, dtype=torch.float32) \
            + x.new_tensor(PRED_CAM_MEAN, dtype=torch.float32)
        cam = torch.cat((cam[..., :1].clamp_min(0.25), cam[..., 1:]), -1)
        conf = self.static_conf_head(x).float()
        return sample, cam, conf


def fold_timestep(wa, ba, w0, b0, w2, b2, pe):
    """add_cond_linear(cat(x + time_embed(pe), zeros)) == x @ W.T + b: returns (W, b) in FP32 (FP64 fold)."""
    pe, w0, b0, w2, b2 = (t.double() for t in (pe, w0, b0, w2, b2))
    temb = w2 @ F.silu(w0 @ pe + b0) + b2
    wa, ba = wa.double(), ba.double()
    n = temb.shape[0]
    return wa[:, :n].float().contiguous(), (ba + wa[:, :n] @ temb).float()


def convert_checkpoint(state: dict, stats_npz: str, std_floor: float = 0.01) -> dict:
    """motion_native77 ckpt + motion_stats_raw.npz -> hosted keys (timestep embedding folded)."""
    p = "pipeline.denoiser3d."
    s = {k[len(p):]: v.float() for k, v in state.items() if k.startswith(p)}
    d = "denoiser."
    out = {
        "learned_pos_linear.weight": s["learned_pos_linear.weight"], "learned_pos_linear.bias": s["learned_pos_linear.bias"],
        "learned_pos_params": s["learned_pos_params"],
    }
    for a in ("fc1", "fc2"):
        for t in ("weight", "bias"):
            out[f"embed_noisyobs.{a}.{t}"] = s[f"embed_noisyobs.{a}.{t}"]
            for head in ("final_layer", "pred_cam_head", "static_conf_head"):
                out[f"{head}.{a}.{t}"] = s[f"{d}{head}.{a}.{t}"]
    for name in ("cliffcam_embedder", "cam_angvel_embedder"):
        for t in ("weight", "bias"):
            out[f"{name}.fc1.{t}"] = s[f"{d}{name}.0.{t}"]
            out[f"{name}.fc2.{t}"] = s[f"{d}{name}.3.{t}"]
    for t in ("weight", "bias"):
        out[f"imgseq_embedder.norm.{t}"] = s[f"{d}imgseq_embedder.0.{t}"]
        out[f"imgseq_embedder.proj.{t}"] = s[f"{d}imgseq_embedder.1.{t}"]
    out["add_cond_linear.weight"], out["add_cond_linear.bias"] = fold_timestep(
        s[f"{d}add_cond_linear.weight"], s[f"{d}add_cond_linear.bias"],
        s[f"{d}embed_timestep.time_embed.0.weight"], s[f"{d}embed_timestep.time_embed.0.bias"],
        s[f"{d}embed_timestep.time_embed.2.weight"], s[f"{d}embed_timestep.time_embed.2.bias"],
        s[f"{d}embed_timestep.sequence_pos_encoder.pe"][999, 0])
    for k, v in s.items():
        if k.startswith(d + "blocks."):
            out[k[len(d):]] = v
    stats = np.load(stats_npz, allow_pickle=False)
    if str(stats["layout_name"].item()) != "soma_native_fixed_gs1_v1_655":
        raise ValueError("unexpected motion statistics layout")
    out["stats_mean"] = torch.from_numpy(stats["mean"]).float().flatten()
    out["stats_std"] = torch.from_numpy(stats["std"]).float().flatten().clamp_min(std_floor)
    return out


# ----------------------------------------------------------------------------- decoding and world rollout

def gaussian_kernel(sigma: float = 3.0) -> np.ndarray:
    radius = int(4 * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / (sigma * sigma) * x ** 2)
    return phi / phi.sum()


def gaussian_smooth_time(x: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """Replicate-padded Gaussian along dim -2 of (B, L, C)."""
    k = torch.from_numpy(gaussian_kernel(sigma)).float().to(x)[None, None]
    rad = k.shape[-1] // 2
    B, L, C = x.shape
    y = x.transpose(1, 2).reshape(B * C, 1, L)
    y = F.conv1d(F.pad(y[None], (rad, rad, 0, 0), mode="replicate")[0], k)
    return y.reshape(B, C, L).transpose(1, 2)


def decode(sample: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> dict:
    B, L, _ = sample.shape
    m = sample * std + mean
    body_pose = matrix_to_axis_angle(rotation_6d_to_matrix(m[..., :456].reshape(B, L, 76, 6))).flatten(-2)
    local = torch.exp(m[..., 584:640])
    return {
        "body_pose": body_pose,
        "identity_coeffs": m[..., 456:584],
        "scale_params": torch.cat((torch.ones_like(local[..., :1]), local), -1).float(),
        "global_orient": matrix_to_axis_angle(rotation_6d_to_matrix(m[..., 640:646])),
        "global_orient_gv": matrix_to_axis_angle(rotation_6d_to_matrix(m[..., 646:652])),
        "local_transl_vel": m[..., 652:655],
    }


def transl_full_cam(pred_cam, boxes, K):
    s, tx, ty = pred_cam[..., 0], pred_cam[..., 1], pred_cam[..., 2]
    sb = s * boxes[..., 2]
    cx = 2 * (boxes[..., 0] - K[..., 0, 2]) / (sb + 1e-9)
    cy = 2 * (boxes[..., 1] - K[..., 1, 2]) / (sb + 1e-9)
    return torch.stack((tx + cx, ty + cy, 2 * K[..., 0, 0] / (sb + 1e-9)), -1)


def bbox_info(boxes, K):
    return torch.stack((boxes[..., 0] - K[..., 0, 2], boxes[..., 1] - K[..., 1, 2], boxes[..., 2]), -1) / K[..., 0, 0, None]


def rollout_world(global_orient_gv, local_transl_vel, global_orient_c, cam_angvel):
    """Gravity-view world root orientation and translation (start at the origin, then Rz(pi))."""
    def as_identity(R):
        is_i = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
        return torch.where(is_i[..., None, None], torch.eye(3, dtype=R.dtype, device=R.device), R)

    B = cam_angvel.shape[0]
    R_t_to_tp1 = as_identity(rotation_6d_to_matrix(cam_angvel))
    R_gv = axis_angle_to_matrix(global_orient_gv)
    R_c2gv = R_gv @ axis_angle_to_matrix(global_orient_c).mT
    eye = torch.eye(3, dtype=R_gv.dtype, device=R_gv.device)
    if bool((R_t_to_tp1 == eye).all()):
        # Fixed camera: the view axis never turns, so the yaw correction is exactly the identity. (Evaluated
        # literally, the FMA rounding of cross(v, v) and acos(1 - ulp) inject a random ~5e-4 rad yaw per frame.)
        R_t_to_0 = eye.expand(B, R_gv.shape[1], 3, 3)
    else:
        v1 = R_c2gv[..., 2].clone()
        v2 = (R_c2gv @ R_t_to_tp1.mT)[..., 2].clone()
        v1[..., 1] = 0
        v2[..., 1] = 0
        v1, v2 = F.normalize(v1, dim=-1), F.normalize(v2, dim=-1)
        angle = torch.acos(torch.clamp((v1 * v2).sum(-1, keepdim=True), -1.0, 1.0))
        aa = gaussian_smooth_time(F.normalize(torch.cross(v2, v1, dim=-1), dim=-1) * angle)
        R_tp1_to_t = axis_angle_to_matrix(aa).mT
        acc = [eye[None].expand(B, -1, -1)]
        for i in range(1, R_t_to_tp1.shape[1]):
            acc.append(acc[-1] @ R_tp1_to_t[:, i])
        R_t_to_0 = as_identity(torch.stack(acc, 1))
    orient = matrix_to_axis_angle(R_t_to_0 @ R_gv)
    Rw = axis_angle_to_matrix(orient)
    vel = torch.einsum("...lij,...lj->...li", Rw, local_transl_vel)
    transl = torch.cumsum(torch.cat((torch.zeros_like(vel[:, :1]), vel[:, :-1]), 1), 1)
    flip = axis_angle_to_matrix(torch.tensor([0.0, 0.0, math.pi], dtype=orient.dtype, device=orient.device))
    orient = matrix_to_axis_angle(flip @ axis_angle_to_matrix(orient))
    transl = torch.einsum("ij,...j->...i", flip, transl)
    return orient, transl
