"""Fast paths for diffusers' BriaFibo2Transformer2DModel (RMBG-3.0's DiT).

Applied in place after loading (BF16 or INT8 ConvRot weights):
  * fused RMSNorm (torch.nn.functional.rms_norm) instead of the float32 pow/mean/cast chain
  * fused RoPE (comfy_kitchen apply_rope1 on real 2x2 rotation tables, built once per forward)
  * q/k/v (self-attention) and k/v (cross-attention) projections fused into one GEMM
  * w1/w3 fused into w13; SwiGLU folded into w2's INT8 activation quantizer
Numerics: same math; differences come only from fewer intermediate BF16 roundings.
"""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import int8_convrot as q8

_ROPE_CACHE: list = []  # [(source tensor kept alive so its storage cannot be reused, table)], newest last


def _rope_table(freqs_cis: torch.Tensor) -> torch.Tensor:
    """complex (B, S, D/2) -> comfy rotation table (B, S, 1, D/2, 2, 2) float32, cached per source tensor.

    The cache holds the source tensor itself, so identity (same object) is a safe key."""
    for src, table in _ROPE_CACHE:
        if src is freqs_cis:
            return table
    c, s = freqs_cis.real.float(), freqs_cis.imag.float()
    table = torch.stack([c, -s, s, c], dim=-1).reshape(*freqs_cis.shape, 2, 2).unsqueeze(2).contiguous()
    _ROPE_CACHE.append((freqs_cis, table))
    del _ROPE_CACHE[:-4]
    return table


def clear_rope_cache() -> None:
    _ROPE_CACHE.clear()


def _kitchen_rope():
    try:
        import comfy_kitchen

        return comfy_kitchen.apply_rope1
    except Exception:
        return None


def _rope_ref(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs_cis.unsqueeze(2)).flatten(3).type_as(x)


def _rms(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = norm.weight
    if w is not None and w.dtype != x.dtype:
        w = w.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, norm.eps)


def _fast_rmsnorm_forward(self, hidden_states):
    out = _rms(self, hidden_states)
    if getattr(self, "bias", None) is not None:
        out = out + self.bias
    return out


class FastFibo2AttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, rope_fn):
        self.rope_fn = rope_fn

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        h = attn.heads
        if hasattr(attn, "to_qkv"):
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            if encoder_hidden_states is not None:  # same-width cross-attention (not used by FIBO-2)
                _, k, v = attn.to_qkv(encoder_hidden_states).chunk(3, dim=-1)
        else:
            q = attn.to_q(hidden_states)
            src = hidden_states if encoder_hidden_states is None else encoder_hidden_states
            if hasattr(attn, "to_kv"):
                k, v = attn.to_kv(src).chunk(2, dim=-1)
            else:
                k, v = attn.to_k(src), attn.to_v(src)
        q = _rms(attn.norm_q, q.unflatten(-1, (h, -1)))
        k = _rms(attn.norm_k, k.unflatten(-1, (h, -1)))
        v = v.unflatten(-1, (h, -1))
        if freqs_cis is not None:
            if self.rope_fn is not None:
                table = _rope_table(freqs_cis)
                q = self.rope_fn(q.contiguous(), table)
                k = self.rope_fn(k.contiguous(), table)
            else:
                q, k = _rope_ref(q, freqs_cis), _rope_ref(k, freqs_cis)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                                    backend=self._attention_backend, parallel_config=self._parallel_config)
        return attn.to_out[0](out.flatten(2, 3))


def _fuse_linears(mods):
    if all(isinstance(m, q8.Int8ConvRotLinear) for m in mods):
        return q8.concat_int8_linears(mods)
    if all(type(m) is nn.Linear for m in mods):
        w = torch.cat([m.weight for m in mods], 0)
        has_bias = any(m.bias is not None for m in mods)
        new = nn.Linear(w.shape[1], w.shape[0], bias=has_bias, device=w.device, dtype=w.dtype)
        new.weight = nn.Parameter(w, requires_grad=False)
        if has_bias:
            new.bias = nn.Parameter(torch.cat([m.bias if m.bias is not None else torch.zeros(m.out_features, device=w.device,
                                                                                            dtype=w.dtype) for m in mods]),
                                    requires_grad=False)
        return new
    return None


def _ffn_forward(self, x):
    x13 = self.w13(x)
    if isinstance(self.w2, q8.Int8ConvRotLinear):
        return self.w2.forward_act(x13, "swiglu")
    gate, up = x13.chunk(2, dim=-1)
    return self.w2(F.silu(gate) * up)


def apply(transformer: nn.Module, attention_backend=None, log=print) -> dict:
    """Patch a loaded BriaFibo2Transformer2DModel in place. Returns counters."""
    from diffusers.models.normalization import RMSNorm

    rope_fn = _kitchen_rope()
    stats = {"rmsnorm": 0, "qkv": 0, "kv": 0, "w13": 0, "rope": "kitchen" if rope_fn else "reference"}
    for name, mod in transformer.named_modules():
        if isinstance(mod, RMSNorm):
            mod.forward = types.MethodType(_fast_rmsnorm_forward, mod)
            stats["rmsnorm"] += 1
        cls = type(mod).__name__
        if cls == "BriaFibo2Attention":
            if mod.to_k.in_features == mod.to_q.in_features:
                fused = _fuse_linears([mod.to_q, mod.to_k, mod.to_v])
                if fused is not None:
                    mod.to_qkv = fused
                    del mod.to_q, mod.to_k, mod.to_v
                    stats["qkv"] += 1
            else:
                fused_kv = _fuse_linears([mod.to_k, mod.to_v])
                if fused_kv is not None:
                    mod.to_kv = fused_kv
                    del mod.to_k, mod.to_v
                    stats["kv"] += 1
            proc = FastFibo2AttnProcessor(rope_fn)
            proc._attention_backend = getattr(mod.processor, "_attention_backend", None) or attention_backend
            mod.processor = proc
        if hasattr(mod, "w1") and hasattr(mod, "w3") and hasattr(mod, "w2"):
            fused = _fuse_linears([mod.w1, mod.w3])
            if fused is not None:
                mod.w13 = fused
                del mod.w1, mod.w3
                mod.forward = types.MethodType(_ffn_forward, mod)
                stats["w13"] += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[RMBG-3] fast paths: {stats}")
    return stats


def set_attention_backend(transformer: nn.Module, backend) -> None:
    for mod in transformer.modules():
        if isinstance(getattr(mod, "processor", None), FastFibo2AttnProcessor):
            mod.processor._attention_backend = backend
