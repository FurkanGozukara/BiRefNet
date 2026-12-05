"""INT8 ConvRot: quantizer, runtime Linear and ComfyUI-compatible checkpoint I/O.

ConvRot = block-diagonal regular Hadamard rotation of each Linear weight's input dimension, then
per-output-row symmetric INT8 codes. At run time the activation gets the same rotation and a
per-token INT8 scale, and the GEMM runs on INT8 tensor cores (comfy_kitchen ``int8_linear``,
which fuses the rotation into the activation quantizer). Because H is symmetric and orthonormal
the two rotations cancel inside the product, so the layer computes x @ W.T with outliers spread
over each group before rounding.

Checkpoint layout (ComfyUI native "int8_tensorwise" + convrot):
  <layer>.weight        int8  [out, in]   (rotated codes)
  <layer>.weight_scale  fp32  [out]
  <layer>.comfy_quant   uint8 JSON {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": G}
  <layer>.bias          (unchanged)
"""
from __future__ import annotations

import json
import math
import os
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP_SIZES: Tuple[int, ...] = (256, 64, 16)
_H_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
_CK = {"checked": False, "fn": None, "reason": ""}


# ----------------------------------------------------------------------------- rotation

def build_hadamard(size: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Regular symmetric Hadamard (Kronecker powers of a 4x4 block), normalised: H == H.T, H @ H == I."""
    key = (int(size), str(device), dtype)
    h = _H_CACHE.get(key)
    if h is not None:
        return h
    v = int(size)
    while v >= 4 and v % 4 == 0:
        v //= 4
    if size < 4 or v != 1:
        raise ValueError(f"Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    h = (h / math.sqrt(size)).to(device=device, dtype=dtype)
    _H_CACHE[key] = h
    return h


def best_group_size(in_features: int, group_sizes: Iterable[int] = GROUP_SIZES) -> Optional[int]:
    for g in group_sizes:
        if in_features % g == 0:
            return g
    return None


def rotate_weight(w: torch.Tensor, group: int) -> torch.Tensor:
    out_f, in_f = w.shape
    h = build_hadamard(group, device=w.device, dtype=torch.float32)
    return (w.float().reshape(out_f, in_f // group, group) @ h.T).reshape(out_f, in_f)


# ----------------------------------------------------------------------------- quantizer

@torch.no_grad()
def quantize_weight(
    weight: torch.Tensor,
    group: int,
    *,
    device: Optional[torch.device] = None,
    clip_min: float = 0.55,
    clip_steps: int = 64,
    col_energy: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate and quantize one Linear weight. Returns (int8 codes [out, in], fp32 scale [out]).

    Per row: MSE-optimal clip search over absmax ratios, then two least-squares scale refits
    (for fixed codes q the best scale is sum(w q) / sum(q q)). ``col_energy`` (E[x_rot^2] per
    input column) weights the error by activation energy when calibration data exists.
    """
    dev = device or (weight.device if weight.is_cuda else ("cuda" if torch.cuda.is_available() else "cpu"))
    w = rotate_weight(weight.detach().to(dev), group)
    e = None if col_energy is None else col_energy.to(dev).float().clamp(min=1e-12).view(1, -1)
    absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
    best_scale = absmax / 127.0
    best_err = torch.full_like(absmax, float("inf"))
    for r in torch.linspace(clip_min, 1.0, clip_steps, device=dev):
        s = absmax * r / 127.0
        err = (torch.round(w / s).clamp_(-128, 127) * s - w).pow_(2)
        if e is not None:
            err = err * e
        err = err.mean(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s, best_scale)
    scale = best_scale
    for _ in range(2):
        q = torch.round(w / scale).clamp_(-128, 127)
        if e is None:
            num, den = (w * q).sum(1, keepdim=True), (q * q).sum(1, keepdim=True)
        else:
            num, den = (e * w * q).sum(1, keepdim=True), (e * q * q).sum(1, keepdim=True)
        new = num / den.clamp(min=1e-12)
        scale = torch.where((den > 0) & (num > 0), new, scale).clamp(min=1e-30)
    q = torch.round(w / scale).clamp_(-128, 127).to(torch.int8)
    return q.cpu(), scale.reshape(-1).float().cpu()


def dequantize(q: torch.Tensor, scale: torch.Tensor, group: int, dtype=torch.float32) -> torch.Tensor:
    """Back to the un-rotated float weight (H is its own inverse)."""
    w_rot = q.float() * scale.float().view(-1, 1)
    out_f, in_f = w_rot.shape
    h = build_hadamard(group, device=w_rot.device, dtype=torch.float32)
    return (w_rot.reshape(out_f, in_f // group, group) @ h).reshape(out_f, in_f).to(dtype)


# ----------------------------------------------------------------------------- runtime

def comfy_kitchen_int8_linear():
    """comfy_kitchen's CUDA int8_linear or None (missing extension, CPU, unsupported GPU)."""
    if not _CK["checked"]:
        _CK["checked"] = True
        if os.environ.get("RMBG_INT8_BACKEND", "").strip().lower() in ("torch", "off", "fallback"):
            _CK["reason"] = "disabled by RMBG_INT8_BACKEND"
            return None
        try:
            import comfy_kitchen.backends.cuda as ck_cuda

            if getattr(ck_cuda, "_EXT_AVAILABLE", False) and hasattr(ck_cuda, "int8_linear"):
                _CK["fn"] = ck_cuda.int8_linear
            else:
                _CK["reason"] = "comfy_kitchen CUDA extension not available"
        except Exception as exc:  # pragma: no cover - environment specific
            _CK["reason"] = f"comfy_kitchen import failed: {exc}"
    return _CK["fn"]


def int8_supported(device: torch.device | str | None = None) -> Tuple[bool, str]:
    """True when INT8 tensor-core GEMMs can run (CUDA, SM >= 7.5, comfy_kitchen present)."""
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    dev = torch.device(device or "cuda")
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) < (7, 5):
        return False, f"GPU compute capability {major}.{minor} has no INT8 tensor cores"
    if comfy_kitchen_int8_linear() is None:
        return False, _CK["reason"] or "comfy_kitchen int8_linear unavailable"
    return True, "ok"


@torch.library.custom_op("rmbg::int8_convrot_linear", mutates_args=())
def _ck_linear_op(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                  bias: Optional[torch.Tensor], group: int) -> torch.Tensor:
    """Opaque op around comfy_kitchen int8_linear so torch.compile can trace models that use it."""
    ck = comfy_kitchen_int8_linear()
    return ck(x, weight, weight_scale, bias, out_dtype=x.dtype, convrot=True, convrot_groupsize=group)


@_ck_linear_op.register_fake
def _(x, weight, weight_scale, bias, group):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("rmbg::int8_convrot_linear_act", mutates_args=())
def _ck_linear_act_op(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                      bias: Optional[torch.Tensor], group: int, act: str) -> torch.Tensor:
    """int8_linear with an input activation fused into the activation quantizer (e.g. swiglu on [gate|up])."""
    ck = comfy_kitchen_int8_linear()
    return ck(x, weight, weight_scale, bias, out_dtype=x.dtype, convrot=True, convrot_groupsize=group,
              input_act=act)


@_ck_linear_act_op.register_fake
def _(x, weight, weight_scale, bias, group, act):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


class Int8ConvRotLinear(nn.Module):
    """Drop-in nn.Linear replacement holding INT8 ConvRot weights."""

    def __init__(self, in_features: int, out_features: int, bias: bool, group: int,
                 compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features, self.out_features, self.group = in_features, out_features, group
        self.compute_dtype = compute_dtype
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=compute_dtype))
        else:
            self.bias = None
        self._fallback_w = None
        # "int8": INT8 tensor-core GEMM with the ConvRot activation quantizer (default); "dequant": the same INT8
        # weights dequantized once to the compute dtype and a plain GEMM (chosen per layer by autotune_int8_layers
        # where the activation quantizer costs more than the INT8 GEMM saves)
        self.mode = "int8"

    @classmethod
    def from_linear(cls, lin: nn.Linear, group: int, compute_dtype=torch.float16, **qkw) -> "Int8ConvRotLinear":
        m = cls(lin.in_features, lin.out_features, lin.bias is not None, group, compute_dtype)
        q, s = quantize_weight(lin.weight.data, group, **qkw)
        m.weight.copy_(q)
        m.weight_scale.copy_(s)
        if lin.bias is not None:
            m.bias = lin.bias.data.detach().to(compute_dtype).clone()
        return m.to(lin.weight.device)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, convrot_group={self.group}, int8"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else self.compute_dtype
        if x.dtype != dt:
            x = x.to(dt)
        ck = comfy_kitchen_int8_linear() if x.is_cuda and self.mode == "int8" else None
        if ck is not None:
            try:
                bias = None if self.bias is None else (self.bias if self.bias.dtype == dt else self.bias.to(dt))
                return _ck_linear_op(x.contiguous(), self.weight, self.weight_scale, bias, int(self.group))
            except Exception as exc:  # pragma: no cover - driver specific
                print(f"[INT8 ConvRot] comfy_kitchen int8_linear failed ({str(exc)[:160]}); using dequantized weights")
                _CK["fn"] = None
        w = self._fallback_w
        if w is None or w.device != x.device or w.dtype != dt:
            w = dequantize(self.weight.to(x.device), self.weight_scale.to(x.device), self.group, dt)
            self._fallback_w = w
        return F.linear(x, w, None if self.bias is None else self.bias.to(dt))

    def forward_act(self, x: torch.Tensor, act: str) -> torch.Tensor:
        """forward(act(x)) with the activation fused into the INT8 quantizer when possible.

        act="swiglu": x = [gate | up] (2 * in_features wide) -> silu(gate) * up."""
        dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else self.compute_dtype
        if x.dtype != dt:
            x = x.to(dt)
        if x.is_cuda and comfy_kitchen_int8_linear() is not None and self.group == 256 and self.mode == "int8":
            try:
                bias = None if self.bias is None else self.bias.to(dt)
                return _ck_linear_act_op(x.contiguous(), self.weight, self.weight_scale, bias, int(self.group), act)
            except Exception as exc:  # pragma: no cover
                print(f"[INT8 ConvRot] fused {act} failed ({str(exc)[:120]}); using the eager activation")
        if act == "swiglu":
            gate, up = x.chunk(2, dim=-1)
            x = F.silu(gate) * up
        else:
            raise ValueError(f"unknown input activation {act}")
        return self.forward(x)


def concat_int8_linears(mods: Iterable["Int8ConvRotLinear"]) -> "Int8ConvRotLinear":
    """One Int8ConvRotLinear whose output rows are the given layers' rows in order (exact: per-row scales)."""
    mods = list(mods)
    g = mods[0].group
    if any(m.group != g or m.in_features != mods[0].in_features for m in mods):
        raise ValueError("cannot concatenate INT8 layers with different groups or inputs")
    out_f = sum(m.out_features for m in mods)
    has_bias = any(m.bias is not None for m in mods)
    dev = mods[0].weight.device
    new = Int8ConvRotLinear(mods[0].in_features, out_f, has_bias, g, mods[0].compute_dtype).to(dev)
    new.weight = torch.cat([m.weight for m in mods], 0)
    new.weight_scale = torch.cat([m.weight_scale for m in mods], 0)
    if has_bias:
        new.bias = torch.cat([m.bias if m.bias is not None else torch.zeros(m.out_features, dtype=new.compute_dtype,
                                                                             device=dev) for m in mods], 0)
    return new


# ----------------------------------------------------------------------------- model helpers

def quantize_model(model: nn.Module, select: Callable[[str, nn.Linear], bool],
                   compute_dtype=torch.float16, group_sizes=GROUP_SIZES,
                   energies: Optional[Dict[str, torch.Tensor]] = None,
                   progress: Optional[Callable[[str], None]] = None) -> int:
    """Replace selected nn.Linear modules in place. Returns the number converted."""
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and select(n, m)]
    done = 0
    for i, (name, lin) in enumerate(targets):
        g = best_group_size(lin.in_features, group_sizes)
        if g is None:
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        e = None if energies is None else energies.get(name)
        new = Int8ConvRotLinear.from_linear(lin, g, compute_dtype, col_energy=e)
        setattr(parent, name.rsplit(".", 1)[-1], new)
        done += 1
        if progress and (i % 20 == 0 or i == len(targets) - 1):
            progress(f"quantized {i + 1}/{len(targets)} {name}")
    return done


def quant_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """State dict with ComfyUI comfy_quant markers for every Int8ConvRotLinear."""
    sd = {}
    qnames = {n for n, m in model.named_modules() if isinstance(m, Int8ConvRotLinear)}
    for k, v in model.state_dict().items():
        sd[k] = v
    for n in qnames:
        m = model.get_submodule(n)
        conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": int(m.group)}
        sd[f"{n}.comfy_quant"] = torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)
    return sd


def load_quantized(model: nn.Module, sd: Dict[str, torch.Tensor], compute_dtype=torch.float16,
                   strict: bool = True, assign: bool = False):
    """Swap Linear modules named by ``<name>.comfy_quant`` keys for Int8ConvRotLinear, then load.

    With ``assign=True`` the model may live on the meta device: tensors from ``sd`` become the
    parameters directly (no second copy in memory)."""
    sd = dict(sd)
    for key in [k for k in sd if k.endswith(".comfy_quant")]:
        name = key[: -len(".comfy_quant")]
        conf = json.loads(bytes(sd.pop(key).tolist()).decode("utf-8"))
        if conf.get("format") != "int8_tensorwise" or not conf.get("convrot"):
            raise ValueError(f"unsupported quant format for {name}: {conf}")
        lin = model.get_submodule(name)
        if not isinstance(lin, nn.Linear):
            raise ValueError(f"{name} is not nn.Linear ({type(lin).__name__})")
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        with torch.device("meta" if assign else "cpu"):
            new = Int8ConvRotLinear(lin.in_features, lin.out_features, lin.bias is not None,
                                    int(conf.get("convrot_groupsize", 256)), compute_dtype)
        setattr(parent, name.rsplit(".", 1)[-1], new)
        if f"{name}.weight_scale" in sd:
            sd[f"{name}.weight_scale"] = sd[f"{name}.weight_scale"].reshape(-1).float()
        if f"{name}.bias" in sd:
            sd[f"{name}.bias"] = sd[f"{name}.bias"].to(compute_dtype)
    res = model.load_state_dict(sd, strict=strict, assign=assign)
    if assign:
        # Buffers that the checkpoint does not hold (e.g. computed position tables) must not stay on meta.
        left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if left:
            raise RuntimeError(f"{len(left)} tensors were not in the checkpoint, e.g. {left[:5]}")
    return res


@torch.no_grad()
def autotune_int8_layers(model: nn.Module, run: Callable[[], None], margin: float = 0.97, reps: int = 5,
                         log: Optional[Callable[[str], None]] = None) -> Dict[str, object]:
    """Per layer shape: time the INT8 kernel (activation quantizer + INT8 GEMM) against a plain GEMM on the
    dequantized INT8 weights, at the token count the model really uses (one ``run()`` records the input shapes), and
    switch a layer to "dequant" when that is faster than ``margin`` x the INT8 time. CUDA only; returns a summary.
    The INT8 weights stay the source of truth (dequantize() is exact for the stored codes)."""
    mods = {n: m for n, m in model.named_modules() if isinstance(m, Int8ConvRotLinear)}
    if not mods or not torch.cuda.is_available() or comfy_kitchen_int8_linear() is None:
        return {"layers": len(mods), "dequant": 0}
    shapes, hooks = {}, []
    for n, m in mods.items():
        def pre(mod, inp, n=n):
            x = inp[0]
            if x.is_cuda and n not in shapes:
                shapes[n] = (int(x.numel() // x.shape[-1]), x.dtype if x.dtype in (torch.float16, torch.bfloat16)
                             else mod.compute_dtype)
        hooks.append(m.register_forward_pre_hook(pre))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    for m in mods.values():
        m.mode = "int8"
    groups: Dict[tuple, list] = {}
    for n, (rows, dt) in shapes.items():
        m = mods[n]
        groups.setdefault((rows, m.in_features, m.out_features, m.group, dt, m.bias is not None), []).append(n)

    def bench(fn):
        """GPU time per call: 10 calls replayed as one CUDA graph (the engines replay graphs, so the Python launch
        cost of the INT8 path must not count); eager timing if capture fails."""
        fn()
        torch.cuda.synchronize()
        run, per, graph = fn, 1, None
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                fn()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(10):
                    fn()
            run, per = graph.replay, 10
        except Exception:
            graph = None
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(5):
                run()
            b.record()
            b.synchronize()
            best = min(best, a.elapsed_time(b) / (5 * per))
        del graph
        return best

    result, n_deq = {}, 0
    for (rows, k, n_out, g, dt, _hb), names in groups.items():
        m = mods[names[0]]
        x = torch.randn(rows, k, device=m.weight.device, dtype=dt)
        w = dequantize(m.weight, m.weight_scale, g, dt)
        bias = None if m.bias is None else m.bias.to(dt)
        t8 = bench(lambda: m(x))
        tq = bench(lambda: F.linear(x, w, bias))
        use_deq = tq < margin * t8
        result[f"{rows}x{k}->{n_out}"] = {"int8_ms": round(t8, 4), "dequant_ms": round(tq, 4), "layers": len(names),
                                         "choice": "dequant" if use_deq else "int8"}
        if use_deq:
            for nm in names:
                mm = mods[nm]
                mm.mode = "dequant"
                # filled now, so the first real call (maybe under CUDA-graph capture or torch.compile) only reads it
                mm._fallback_w = dequantize(mm.weight, mm.weight_scale, mm.group, dt)
            n_deq += len(names)
        del w, x
    if log:
        log(f"[INT8 ConvRot] autotune: {len(mods) - n_deq} layers on the INT8 kernel, {n_deq} on dequantized weights")
    return {"layers": len(mods), "dequant": n_deq, "shapes": result, "modes": int8_layer_modes(model)}


def int8_layer_modes(model: nn.Module) -> Dict[str, str]:
    return {n: m.mode for n, m in model.named_modules() if isinstance(m, Int8ConvRotLinear)}


def set_int8_layer_modes(model: nn.Module, modes: Dict[str, str]) -> None:
    """Re-applies a layer choice from autotune_int8_layers (e.g. when a working size comes back)."""
    for n, m in model.named_modules():
        if isinstance(m, Int8ConvRotLinear) and n in modes:
            m.mode = modes[n]


def set_compute_dtype(model: nn.Module, dtype: torch.dtype) -> None:
    for m in model.modules():
        if isinstance(m, Int8ConvRotLinear):
            m.compute_dtype = dtype
            if m.bias is not None:
                m.bias = m.bias.to(dtype)
            m._fallback_w = None
