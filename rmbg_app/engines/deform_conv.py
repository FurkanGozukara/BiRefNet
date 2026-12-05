"""Modulated deformable convolution (DCNv2) with grid_sample: CUDA-graph and torch.compile friendly.

Same semantics as torchvision.ops.deform_conv2d (offset layout [dy0, dx0, dy1, dx1, ...] per kernel
position in row-major order, bilinear sampling with zeros outside, mask multiplies each sample).
torchvision's CUDA kernel cannot be replayed inside a CUDA graph, which this version can.
Sampling coordinates are computed in float32 (FP16 cannot address half pixels beyond ~1000 px).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


_TRITON = {"checked": False, "kernel": None}


def _get_triton_kernel():
    if _TRITON["checked"]:
        return _TRITON["kernel"]
    _TRITON["checked"] = True
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _dcn_im2col(x_ptr, off_ptr, msk_ptr, col_ptr, C, H, W, Ho, Wo, P, K, kw,
                        sh, sw, ph, pw, HAS_MASK: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
            pid_p = tl.program_id(0)
            k = tl.program_id(1)
            pid_bc = tl.program_id(2)
            n_cb = tl.cdiv(C, BLOCK_C)
            b = pid_bc // n_cb
            cb = pid_bc % n_cb
            p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
            pm = p < P
            ho = p // Wo
            wo = p % Wo
            ki = k // kw
            kj = k % kw
            obase = off_ptr + (b * 2 * K + 2 * k).to(tl.int64) * P
            dy = tl.load(obase + p, mask=pm, other=0.0).to(tl.float32)
            dx = tl.load(obase + P + p, mask=pm, other=0.0).to(tl.float32)
            y = (ho * sh - ph + ki).to(tl.float32) + dy
            xq = (wo * sw - pw + kj).to(tl.float32) + dx
            inside = (y > -1.0) & (y < H) & (xq > -1.0) & (xq < W) & pm
            y0f = tl.floor(y)
            x0f = tl.floor(xq)
            ly = y - y0f
            lx = xq - x0f
            y0 = y0f.to(tl.int32)
            x0 = x0f.to(tl.int32)
            y1 = y0 + 1
            x1 = x0 + 1
            v00 = inside & (y0 >= 0) & (x0 >= 0)
            v01 = inside & (y0 >= 0) & (x1 <= W - 1)
            v10 = inside & (y1 <= H - 1) & (x0 >= 0)
            v11 = inside & (y1 <= H - 1) & (x1 <= W - 1)
            w00 = (1.0 - ly) * (1.0 - lx)
            w01 = (1.0 - ly) * lx
            w10 = ly * (1.0 - lx)
            w11 = ly * lx
            if HAS_MASK:
                mval = tl.load(msk_ptr + (b * K + k).to(tl.int64) * P + p, mask=pm, other=0.0).to(tl.float32)
                w00 = w00 * mval
                w01 = w01 * mval
                w10 = w10 * mval
                w11 = w11 * mval
            c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
            cm = c < C
            xb = x_ptr + (b * C + c).to(tl.int64)[:, None] * (H * W)
            i00 = (y0 * W + x0)[None, :]
            i01 = (y0 * W + x1)[None, :]
            i10 = (y1 * W + x0)[None, :]
            i11 = (y1 * W + x1)[None, :]
            m2 = cm[:, None]
            a = tl.load(xb + i00, mask=m2 & v00[None, :], other=0.0).to(tl.float32) * w00[None, :]
            a += tl.load(xb + i01, mask=m2 & v01[None, :], other=0.0).to(tl.float32) * w01[None, :]
            a += tl.load(xb + i10, mask=m2 & v10[None, :], other=0.0).to(tl.float32) * w10[None, :]
            a += tl.load(xb + i11, mask=m2 & v11[None, :], other=0.0).to(tl.float32) * w11[None, :]
            dst = col_ptr + ((b * C + c) * K + k).to(tl.int64)[:, None] * P + p[None, :]
            tl.store(dst, a.to(col_ptr.dtype.element_ty), mask=m2 & pm[None, :])

        _TRITON["kernel"] = _dcn_im2col
    except Exception:
        _TRITON["kernel"] = None
    return _TRITON["kernel"]


def deform_conv2d_triton(x, offset, weight, bias=None, stride=1, padding=0, mask=None):
    """DCNv2 as a Triton im2col kernel + one GEMM (torchvision's algorithm, graph-safe). Returns None
    when Triton is unavailable so callers can fall back."""
    kern = _get_triton_kernel()
    if kern is None or not x.is_cuda:
        return None
    import triton

    B, C, H, W = x.shape
    O, _, kh, kw = weight.shape
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    Ho, Wo = offset.shape[-2:]
    K, P = kh * kw, Ho * Wo
    x = x.contiguous()
    offset = offset.contiguous()
    mask = None if mask is None else mask.contiguous()
    # One image at a time with one reused column buffer: at batch 8 x 2560x1440 a full-batch im2col would
    # need ~11 GB and more elements than 32-bit indices address.
    cols = torch.empty(1, C * K, P, device=x.device, dtype=x.dtype)
    w2 = weight.reshape(O, C * K).to(x.dtype)
    out = torch.empty(B, O, P, device=x.device, dtype=x.dtype)
    BLOCK_P, BLOCK_C = 64, 16
    grid = (triton.cdiv(P, BLOCK_P), K, triton.cdiv(C, BLOCK_C))
    try:
        for b in range(B):
            mb = mask[b:b + 1] if mask is not None else offset[b:b + 1]
            kern[grid](x[b:b + 1], offset[b:b + 1], mb, cols, C, H, W, Ho, Wo, P, K, kw,
                       sh, sw, ph, pw, HAS_MASK=mask is not None, BLOCK_P=BLOCK_P, BLOCK_C=BLOCK_C, num_warps=8)
            torch.matmul(w2, cols[0], out=out[b])
    except Exception as exc:  # Triton compiler / driver problem on this PC: fall back for good
        print(f"[DCN] Triton kernel unavailable ({str(exc)[:160]}); using the grid_sample implementation")
        _TRITON["kernel"] = None
        return None
    out = out.view(B, O, Ho, Wo)
    if bias is not None:
        out = out + bias.to(out.dtype).view(1, O, 1, 1)
    return out


def deform_conv2d_gs(x, offset, weight, bias=None, stride=1, padding=0, mask=None, chunk: int = 7):
    B, C, H, W = x.shape
    O, Cw, kh, kw = weight.shape
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    Ho, Wo = offset.shape[-2:]
    K = kh * kw
    dev = x.device
    ys = (torch.arange(Ho, device=dev, dtype=torch.float32) * sh - ph).view(1, 1, Ho, 1)
    xs = (torch.arange(Wo, device=dev, dtype=torch.float32) * sw - pw).view(1, 1, 1, Wo)
    ky = torch.arange(kh, device=dev, dtype=torch.float32).repeat_interleave(kw).view(1, K, 1, 1)
    kx = torch.arange(kw, device=dev, dtype=torch.float32).repeat(kh).view(1, K, 1, 1)
    off = offset.float().view(B, K, 2, Ho, Wo)
    gy = (2.0 * (ys + ky + off[:, :, 0]) + 1.0) / H - 1.0      # B, K, Ho, Wo
    gx = (2.0 * (xs + kx + off[:, :, 1]) + 1.0) / W - 1.0
    m = None if mask is None else mask.float().view(B, K, 1, Ho, Wo)
    xf = x.float()
    w = weight.float().view(O, C, K)
    out = torch.zeros(B, O, Ho * Wo, device=dev, dtype=torch.float32)
    for k0 in range(0, K, chunk):
        k1 = min(K, k0 + chunk)
        n = k1 - k0
        grid = torch.stack([gx[:, k0:k1], gy[:, k0:k1]], dim=-1).reshape(B, n * Ho, Wo, 2)
        s = F.grid_sample(xf, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        s = s.view(B, C, n, Ho, Wo)
        if m is not None:
            s = s * m[:, k0:k1].permute(0, 2, 1, 3, 4)
        # (O, C*n) @ (B, C*n, Ho*Wo)
        cols = s.reshape(B, C * n, Ho * Wo)
        out = out + torch.matmul(w[:, :, k0:k1].reshape(O, C * n), cols)
    out = out.view(B, O, Ho, Wo)
    if bias is not None:
        out = out + bias.float().view(1, O, 1, 1)
    return out.to(x.dtype)
