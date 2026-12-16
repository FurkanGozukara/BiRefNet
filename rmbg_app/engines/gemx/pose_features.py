# Vendored from NVlabs/GEM-X @ 4aef1452e5df171deff4f293c08e643eb450981e: gem/pose/data/crop.py ("motion_training" crop), gem/pose/conditioning/cliff.py, gem/pose/heads/soma_body_head.py (token path), gem/pose/heads/transformer_decoder.py, gem/inference/body_video.py (extract_body_features).
"""Frozen GEM-Pose body features: the final 1024-D query token of the body Pose model for each crop.

Only the token path is kept (DINOv3 ViT-H/16+, CLIFF box conditioning, init-to-token projection and the
6-layer cross-attention decoder); the parameter regressors are not needed by the Motion model.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .vit import DinoV3

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MEAN_STD = {}


def _mean_std(device):
    """Cached device copies (no host copy inside a CUDA graph capture)."""
    hit = _MEAN_STD.get(device)
    if hit is None:
        hit = _MEAN_STD[device] = (torch.as_tensor(MEAN, device=device), torch.as_tensor(STD, device=device))
    return hit
DIM, DEPTH, HEADS, DIM_HEAD, MLP, CONTEXT = 1024, 6, 8, 64, 1024, 1280


def crop_pose(frame: np.ndarray, box, size: int = 256, normalize: bool = True) -> np.ndarray:
    """uint8 RGB frame + (cx, cy, s) -> normalised float32 (3, 256, 256), the cached-feature crop grid
    (normalize=False: the uint8 (256, 256, 3) warp, finished on the GPU by normalize_pose)."""
    cx, cy, s = (float(v) for v in box)
    src = np.asarray(((cx - s / 2, cy - s / 2), (cx + s / 2, cy - s / 2), (cx, cy + s / 2)), dtype=np.float32)
    dst = np.asarray(((0, 0), (size, 0), (size / 2, size)), dtype=np.float32)
    crop = cv2.warpAffine(frame, cv2.getAffineTransform(src, dst), (size, size), flags=cv2.INTER_LINEAR)
    if not normalize:
        return crop
    return ((crop.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def normalize_pose(crops: torch.Tensor) -> torch.Tensor:
    """(B, S, S, 3) uint8 warps -> (B, 3, S, S) float32, the same float32 ops as crop_pose."""
    mean, std = _mean_std(crops.device)
    return ((crops.float() / 255 - mean) / std).permute(0, 3, 1, 2)


def cliff_condition(boxes: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """(B,3) [cx, cy, s] boxes, (3,3) K -> (B,3) [(cx-px)/fx, (cy-py)/fx, s/fx]."""
    boxes, K = boxes.float(), K.float()
    return torch.cat((boxes[:, :2] - K[:2, 2], boxes[:, 2:3]), -1) / K[0, 0]


class _PreNorm(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.fn = fn


class _SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(DIM, 3 * HEADS * DIM_HEAD, bias=False)
        self.to_out = nn.Linear(HEADS * DIM_HEAD, DIM)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = (t.reshape(B, N, HEADS, DIM_HEAD).transpose(1, 2) for t in self.to_qkv(x).chunk(3, -1))
        out = F.scaled_dot_product_attention(q, k, v, scale=DIM_HEAD ** -0.5)
        return self.to_out(out.transpose(1, 2).reshape(B, N, -1))


class _CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_kv = nn.Linear(CONTEXT, 2 * HEADS * DIM_HEAD, bias=False)
        self.to_q = nn.Linear(DIM, HEADS * DIM_HEAD, bias=False)
        self.to_out = nn.Linear(HEADS * DIM_HEAD, DIM)

    def forward(self, x, context):
        B, N, _ = x.shape
        M = context.shape[1]
        k, v = (t.reshape(B, M, HEADS, DIM_HEAD).transpose(1, 2) for t in self.to_kv(context).chunk(2, -1))
        q = self.to_q(x).reshape(B, N, HEADS, DIM_HEAD).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, scale=DIM_HEAD ** -0.5)
        return self.to_out(out.transpose(1, 2).reshape(B, N, -1))


class _FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, MLP)
        self.fc2 = nn.Linear(MLP, DIM)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _PreNorm(_SelfAttention())
        self.cross_attn = _PreNorm(_CrossAttention())
        self.ff = _PreNorm(_FeedForward())

    def forward(self, x, context):
        x = self.self_attn.fn(self.self_attn.norm(x)) + x
        x = self.cross_attn.fn(self.cross_attn.norm(x), context) + x
        return self.ff.fn(self.ff.norm(x)) + x


class TokenHead(nn.Module):
    def __init__(self, init_dim: int = 649):
        super().__init__()
        self.register_buffer("init_params", torch.zeros(1, init_dim))  # learned init pose/shape/camera
        self.init_to_token = nn.Linear(init_dim + 3, DIM)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, DIM))
        self.layers = nn.ModuleList(_Layer() for _ in range(DEPTH))

    def forward(self, features: torch.Tensor, cliff: torch.Tensor) -> torch.Tensor:
        B = features.shape[0]
        context = features.flatten(2).transpose(1, 2)
        dtype = context.dtype
        init = torch.cat((self.init_params.expand(B, -1).to(dtype), cliff.to(dtype)), -1)
        x = self.init_to_token(init)[:, None] + self.pos_embedding.to(dtype)
        for layer in self.layers:
            x = layer(x, context)
        return x[:, 0]


class PoseFeatures(nn.Module):
    """``forward(crops (B,3,256,256), cliff (B,3)) -> (B,1024)`` body query tokens."""

    def __init__(self):
        super().__init__()
        self.backbone = DinoV3(rope="hf", eps=1e-5)
        self.head = TokenHead()

    def forward(self, crops, cliff):
        return self.head(self.backbone(crops), cliff)


def convert_checkpoint(state: dict) -> dict:
    """body_s240000.ckpt state_dict -> hosted keys (backbone + token path; regressors dropped)."""
    from .vit import convert_native

    out = {"backbone." + k: v for k, v in convert_native(state, "backbone.encoder.").items()}
    h = "soma_head."
    out["head.init_params"] = torch.cat((state[h + "init_pose"], state[h + "init_shape"], state[h + "init_cam"]), -1)
    out["head.init_to_token.weight"] = state[h + "init_to_token.weight"]
    out["head.init_to_token.bias"] = state[h + "init_to_token.bias"]
    out["head.pos_embedding"] = state[h + "transformer.pos_embedding"]
    names = {"0": "self_attn", "1": "cross_attn", "2": "ff"}
    sub = {"fn.net.0.": "fn.fc1.", "fn.net.3.": "fn.fc2.", "fn.to_out.0.": "fn.to_out."}
    p = h + "transformer.transformer.layers."
    for k, v in state.items():
        if not k.startswith(p):
            continue
        layer, part, rest = k[len(p):].split(".", 2)
        for a, b in sub.items():
            if rest.startswith(a):
                rest = b + rest[len(a):]
        out[f"head.layers.{layer}.{names[part]}.{rest}"] = v
    dropped = ("decpose.", "decshape.", "deccam.")
    for k in state:
        if k.startswith(h) and not k.startswith(p) and not k[len(h):].startswith(dropped) and k not in (
                h + "init_pose", h + "init_shape", h + "init_cam", h + "init_to_token.weight",
                h + "init_to_token.bias", h + "transformer.pos_embedding"):
            raise ValueError(f"unexpected pose head tensor {k}")
        if not k.startswith((h, "backbone.encoder.")):
            raise ValueError(f"unexpected pose tensor {k}")
    return out
