"""Fast GroupNorm (+ optional fused ReLU) for the CorridorKey refiner (our code).

PyTorch's CUDA group_norm runs one thread block per (sample, group) row; the refiner normalises 64-channel maps at
2048x2048 with 8 groups, i.e. 8 rows of 33.5 M values, so the stock kernel used 8 blocks and took ~40 ms per call
(357 ms of a 615 ms frame on an RTX 5090). These Triton kernels split each row over many programs: exact two-pass
statistics (mean, then centred sum of squares) in fp32, then one fused normalise + affine (+ ReLU) pass.
CUDA-graph safe. Falls back to F.group_norm on CPU, without Triton, or for small tensors.
"""
from __future__ import annotations

import os

from typing import Optional

import torch
import torch.nn.functional as F

try:  # pragma: no cover - environment specific
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

ENABLED = {"on": os.environ.get("RMBG_CK_FAST_GN", "1") != "0"}
CHUNK = 65536
BLOCK = 4096

if _HAS_TRITON:

    @triton.jit
    def _partial_sum(x_ptr, out_ptr, row_len, n_chunks, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        ch = tl.program_id(1)
        base = row.to(tl.int64) * row_len
        start = ch * CHUNK
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, CHUNK, BLOCK):
            idx = start + off + tl.arange(0, BLOCK)
            m = idx < row_len
            acc += tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * n_chunks + ch, tl.sum(acc, axis=0))

    @triton.jit
    def _partial_sq(x_ptr, mean_ptr, out_ptr, row_len, n_chunks, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        ch = tl.program_id(1)
        base = row.to(tl.int64) * row_len
        mu = tl.load(mean_ptr + row)
        start = ch * CHUNK
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, CHUNK, BLOCK):
            idx = start + off + tl.arange(0, BLOCK)
            m = idx < row_len
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32) - mu
            acc += tl.where(m, v * v, 0.0)
        tl.store(out_ptr + row * n_chunks + ch, tl.sum(acc, axis=0))

    @triton.jit
    def _normalize(x_ptr, y_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr, total, hw, C, cpg,
                   RELU: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = idx < total
        x = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
        c = (idx // hw) % C
        row = (idx // hw) // cpg  # (b * C + c) // cpg == b * G + c // cpg
        mu = tl.load(mean_ptr + row, mask=m, other=0.0)
        rs = tl.load(rstd_ptr + row, mask=m, other=1.0)
        w = tl.load(w_ptr + c, mask=m, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
        y = (x - mu) * rs * w + b
        if RELU:
            y = tl.maximum(y, 0.0)
        tl.store(y_ptr + idx, y.to(y_ptr.dtype.element_ty), mask=m)


if _HAS_TRITON:

    @triton.jit
    def _nhwc_partial(x_ptr, mean_ptr, out_ptr, HW, n_chunks, C: tl.constexpr, CENTER: tl.constexpr,
                      CHUNK_P: tl.constexpr, BLOCK_P: tl.constexpr):
        """Per-channel partial sums (or centred squares) over a chunk of pixels of one sample, NHWC layout."""
        b = tl.program_id(0)
        ch = tl.program_id(1)
        cols = tl.arange(0, C)
        base = b.to(tl.int64) * HW * C
        if CENTER:
            mu = tl.load(mean_ptr + b * C + cols)
        acc = tl.zeros([BLOCK_P, C], dtype=tl.float32)
        for off in range(0, CHUNK_P, BLOCK_P):
            p = ch * CHUNK_P + off + tl.arange(0, BLOCK_P)
            m = (p < HW)[:, None]
            v = tl.load(x_ptr + base + p.to(tl.int64)[:, None] * C + cols[None, :], mask=m, other=0.0).to(tl.float32)
            if CENTER:
                v = tl.where(m, v - mu[None, :], 0.0)
                v = v * v
            acc += v
        tl.store(out_ptr + (b * n_chunks + ch) * C + cols, tl.sum(acc, axis=0))

    @triton.jit
    def _nhwc_normalize(x_ptr, y_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr, res_ptr, total, HWC, C: tl.constexpr,
                        RELU: tl.constexpr, RES: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = idx < total
        x = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
        c = idx % C
        bc = (idx // HWC) * C + c
        mu = tl.load(mean_ptr + bc, mask=m, other=0.0)
        rs = tl.load(rstd_ptr + bc, mask=m, other=1.0)
        w = tl.load(w_ptr + c, mask=m, other=1.0).to(tl.float32)
        bb = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
        y = (x - mu) * rs * w + bb
        if RES:
            y = y + tl.load(res_ptr + idx, mask=m, other=0.0).to(tl.float32)
        if RELU:
            y = tl.maximum(y, 0.0)
        tl.store(y_ptr + idx, y.to(y_ptr.dtype.element_ty), mask=m)


def _group_norm_nhwc(x, G, weight, bias, eps, relu, residual=None):
    B, C, H, W = x.shape
    HW = H * W
    cpg = C // G
    CHUNK_P, BLOCK_P = 4096, 64
    n_chunks = triton.cdiv(HW, CHUNK_P)
    part = torch.empty(B, n_chunks, C, device=x.device, dtype=torch.float32)
    _nhwc_partial[(B, n_chunks)](x, part, part, HW, n_chunks, C=C, CENTER=False, CHUNK_P=CHUNK_P, BLOCK_P=BLOCK_P)
    n = HW * cpg
    mean_g = part.sum(1).view(B, G, cpg).sum(-1) / n                       # [B, G]
    mean_c = mean_g.repeat_interleave(cpg, dim=1).contiguous()             # [B, C]
    _nhwc_partial[(B, n_chunks)](x, mean_c, part, HW, n_chunks, C=C, CENTER=True, CHUNK_P=CHUNK_P, BLOCK_P=BLOCK_P)
    var_g = part.sum(1).view(B, G, cpg).sum(-1) / n
    rstd_c = torch.rsqrt(var_g + eps).repeat_interleave(cpg, dim=1).contiguous()
    y = torch.empty_like(x)  # keeps channels_last
    total = x.numel()
    res = residual if residual is not None else x
    _nhwc_normalize[(triton.cdiv(total, BLOCK),)](x, y, mean_c, rstd_c, weight, bias, res, total, HW * C, C=C,
                                                  RELU=relu, RES=residual is not None, BLOCK=BLOCK)
    return y


def group_norm(x: torch.Tensor, num_groups: int, weight: torch.Tensor, bias: torch.Tensor, eps: float,
               relu: bool = False, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
    """relu(group_norm(x) [+ residual]); the residual add + ReLU are fused on the channels-last path."""
    if (_HAS_TRITON and ENABLED["on"] and x.is_cuda and x.ndim == 4 and x.numel() >= (1 << 22)
            and weight is not None and bias is not None and not x.is_contiguous()
            and x.is_contiguous(memory_format=torch.channels_last) and x.shape[1] in (16, 32, 64, 128)
            and (residual is None or (residual.shape == x.shape
                                      and residual.is_contiguous(memory_format=torch.channels_last)))):
        return _group_norm_nhwc(x, num_groups, weight, bias, eps, relu, residual)
    if residual is not None:
        y = group_norm(x, num_groups, weight, bias, eps, False) + residual
        return F.relu(y) if relu else y
    if not (_HAS_TRITON and ENABLED["on"] and x.is_cuda and x.is_contiguous() and x.numel() >= (1 << 22)
            and weight is not None and bias is not None):
        y = F.group_norm(x, num_groups, weight, bias, eps)
        return F.relu(y) if relu else y
    B, C, H, W = x.shape
    G = num_groups
    rows = B * G
    row_len = (C // G) * H * W
    n_chunks = triton.cdiv(row_len, CHUNK)
    part = torch.empty(rows, n_chunks, device=x.device, dtype=torch.float32)
    _partial_sum[(rows, n_chunks)](x, part, row_len, n_chunks, CHUNK=CHUNK, BLOCK=BLOCK)
    mean = (part.sum(1, dtype=torch.float32) / row_len).contiguous()
    _partial_sq[(rows, n_chunks)](x, mean, part, row_len, n_chunks, CHUNK=CHUNK, BLOCK=BLOCK)
    rstd = torch.rsqrt(part.sum(1) / row_len + eps).contiguous()
    y = torch.empty_like(x)
    total = x.numel()
    _normalize[(triton.cdiv(total, BLOCK),)](x, y, mean, rstd, weight, bias, total, H * W, C, C // G,
                                             RELU=relu, BLOCK=BLOCK)
    return y


# ----------------------------------------------------------------------------- fused post-processing (our code)

if _HAS_TRITON:

    @triton.jit
    def _post_kernel(fg_ptr, a_ptr, src_ptr, safe_ptr, out_fg_ptr, out_a_ptr, HW, solid, strength,
                     SC: tl.constexpr, HAS_SRC: tl.constexpr, HAS_SAFE: tl.constexpr, DESPILL: tl.constexpr,
                     BLOCK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = p < HW
        a = tl.load(a_ptr + p, mask=m, other=0.0).to(tl.float32)
        r = tl.load(fg_ptr + p, mask=m, other=0.0).to(tl.float32)
        g = tl.load(fg_ptr + HW + p, mask=m, other=0.0).to(tl.float32)
        b = tl.load(fg_ptr + 2 * HW + p, mask=m, other=0.0).to(tl.float32)
        if HAS_SRC:
            w = tl.minimum(tl.maximum((a - 0.90) / 0.09, 0.0), 1.0) * solid
            r = r + (tl.load(src_ptr + p, mask=m, other=0.0).to(tl.float32) - r) * w
            g = g + (tl.load(src_ptr + HW + p, mask=m, other=0.0).to(tl.float32) - g) * w
            b = b + (tl.load(src_ptr + 2 * HW + p, mask=m, other=0.0).to(tl.float32) - b) * w
        if DESPILL:
            if SC == 1:
                spill = tl.maximum(g - (r + b) * 0.5, 0.0)
                g = g + (-spill) * strength
                r = r + spill * 0.5 * strength
                b = b + spill * 0.5 * strength
            else:
                spill = tl.maximum(b - (r + g) * 0.5, 0.0)
                b = b + (-spill) * strength
                r = r + spill * 0.5 * strength
                g = g + spill * 0.5 * strength
        if HAS_SAFE:
            a = a * tl.load(safe_ptr + p, mask=m, other=1.0).to(tl.float32)
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)
        r = tl.minimum(tl.maximum(r, 0.0), 1.0) * 255.0 + 0.5
        g = tl.minimum(tl.maximum(g, 0.0), 1.0) * 255.0 + 0.5
        b = tl.minimum(tl.maximum(b, 0.0), 1.0) * 255.0 + 0.5
        tl.store(out_a_ptr + p, a, mask=m)
        tl.store(out_fg_ptr + p * 3, r.to(tl.uint8), mask=m)
        tl.store(out_fg_ptr + p * 3 + 1, g.to(tl.uint8), mask=m)
        tl.store(out_fg_ptr + p * 3 + 2, b.to(tl.uint8), mask=m)


def fused_post_available(t: torch.Tensor) -> bool:
    return _HAS_TRITON and ENABLED["on"] and t.is_cuda


def fused_post(fg: torch.Tensor, alpha: torch.Tensor, src: Optional[torch.Tensor], safe: Optional[torch.Tensor],
               solid: float, despill: float, screen_channel: int):
    """One pass for a [1,3,H,W] fg + [1,1,H,W] alpha (float, source size): source blend in solid areas, despill
    (upstream 'average', linear mix by strength), despeckle mask multiply, clamps, and uint8 HWC packing.
    Returns (fg uint8 [H,W,3], alpha float32 [H,W]) on the GPU; same math as the unfused torch path."""
    H, W = fg.shape[-2:]
    HW = H * W
    fg = fg.contiguous()
    alpha = alpha.contiguous()
    out_fg = torch.empty(H, W, 3, device=fg.device, dtype=torch.uint8)
    out_a = torch.empty(H, W, device=fg.device, dtype=torch.float32)
    has_src = src is not None and solid > 0
    has_safe = safe is not None
    BLOCK_P = 1024
    _post_kernel[(triton.cdiv(HW, BLOCK_P),)](
        fg, alpha, src.contiguous() if has_src else fg, safe.contiguous() if has_safe else alpha, out_fg, out_a, HW,
        float(solid), float(min(1.0, max(0.0, despill))), SC=int(screen_channel), HAS_SRC=has_src,
        HAS_SAFE=has_safe, DESPILL=despill > 0, BLOCK=BLOCK_P)
    return out_fg, out_a
