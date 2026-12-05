# Own converter; key layout and LoRA settings follow github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (mam2/checkpoints.py).
"""MAM2 checkpoint conversion: upstream .pt/.pth -> canonical state dicts (LoRA merged) -> hosted safetensors.

Upstream ``mam2_main.pt`` wraps the Hiera trunk in a PEFT LoRA model (rank 16, alpha 16 on every module named
``qkv`` or ``proj``, including the patch-embedding Conv2d and the stage-change projections). Merging is exact:
W' = W + (alpha / r) * B @ A, computed in float64 and rounded once. The runtime then holds plain Linear/Conv layers.

CLI:  python -m rmbg_app.engines.mam2.convert --main mam2_main.pt --matter mam2_matter.pth --out <dir> [--int8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn

LORA_ALPHA = 16
TRUNK_PREFIX = "image_encoder.trunk.base_model.model."


def _strip_wrapper(sd: dict) -> dict:
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    return sd


def canonical_main_state(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename upstream keys and merge every LoRA pair into its base weight (float32 result)."""
    sd = _strip_wrapper(sd)
    out: Dict[str, torch.Tensor] = {}
    lora: Dict[str, dict] = {}
    for key, value in sd.items():
        name = key.removeprefix("module.").replace("sam_mask_decoder.", "pdd.")
        name = name.replace(TRUNK_PREFIX, "image_encoder.trunk.")
        if ".lora_A." in name or ".lora_B." in name:
            base, part = name.split(".lora_")
            lora.setdefault(base, {})[part[0]] = value
            continue
        name = name.replace(".base_layer.", ".")
        if name in out:
            raise ValueError(f"duplicate key after renaming: {name}")
        out[name] = value
    for base, ab in lora.items():
        a, b = ab["A"].double(), ab["B"].double()
        rank = a.shape[0]
        scale = LORA_ALPHA / rank
        w = out[f"{base}.weight"]
        if w.dim() == 2:
            delta = b @ a
        else:  # Conv2d LoRA: A is a (r, in, k, k) conv, B a 1x1 conv (out, r, 1, 1)
            delta = (b.reshape(b.shape[0], rank) @ a.reshape(rank, -1)).reshape(w.shape)
        out[f"{base}.weight"] = (w.double() + scale * delta).to(w.dtype)
    return out


def canonical_matter_state(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    sd = _strip_wrapper(sd)
    return {k.removeprefix("module."): v for k, v in sd.items()}


def load_any(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    return _strip_wrapper(torch.load(path, map_location="cpu", weights_only=True))


def matmul_param_names(model: nn.Module) -> set:
    """Parameter names that autocast feeds to GEMM/conv kernels (stored in half precision)."""
    names = set()
    for mname, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            for pname, _ in m.named_parameters(recurse=False):
                names.add(f"{mname}.{pname}" if mname else pname)
    return names


def to_half_state(model: nn.Module, sd: Dict[str, torch.Tensor], dtype=torch.bfloat16) -> Dict[str, torch.Tensor]:
    half = matmul_param_names(model)
    return {k: (v.to(dtype) if k in half and v.is_floating_point() else v.contiguous()) for k, v in sd.items()}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def main_int8_select(name: str, lin: nn.Linear) -> bool:
    return name.startswith("image_encoder.trunk.")


def main_int8_select_wide(name: str, lin: nn.Linear) -> bool:
    """Trunk plus the memory-attention linears (q/k/v/out projections and the 256->2048->256 MLP)."""
    return name.startswith("image_encoder.trunk.") or name.startswith("memory_attention.")


def matter_int8_select(name: str, lin: nn.Linear) -> bool:
    return name.startswith("backbone.blocks.")


def quantized_state(builder, sd: Dict[str, torch.Tensor], select, dtype=torch.bfloat16) -> Dict[str, torch.Tensor]:
    """INT8 ConvRot (Comfy format) for the selected Linears, half precision for the other GEMM/conv weights."""
    from .. import int8_convrot as q8

    model = builder()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=False)
    half_names = matmul_param_names(model)
    q8.quantize_model(model, select, compute_dtype=dtype)
    out = {}
    for k, v in q8.quant_state_dict(model).items():
        if k.endswith(".comfy_quant") or k.endswith(".weight_scale") or v.dtype == torch.int8:
            out[k] = v.contiguous()
        elif k in half_names and v.is_floating_point():
            out[k] = v.to(dtype).contiguous()
        elif k in sd:
            out[k] = v.contiguous()
    return out


def save(sd: Dict[str, torch.Tensor], path: str, meta: Optional[dict] = None):
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    save_file({k: v.contiguous() for k, v in sd.items()}, tmp, metadata={k: str(v) for k, v in (meta or {}).items()})
    os.replace(tmp, path)


def _cli(argv: Optional[Iterable[str]] = None):
    from .mematte import build_matter
    from .tracker import MAM2Tracker

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", required=True)
    ap.add_argument("--matter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args(argv)
    dt = torch.bfloat16 if a.half == "bf16" else torch.float16
    meta = {"source": "Chenyi007/Matting-Anything-2", "converter": "rmbg_app.engines.mam2.convert"}
    main_sd = canonical_main_state(load_any(a.main))
    matter_sd = canonical_matter_state(load_any(a.matter))
    with torch.device("meta"):
        tracker, matter = MAM2Tracker(), build_matter()
    files = {
        f"mam2_main_{a.half}.safetensors": to_half_state(tracker, main_sd, dt),
        f"mam2_matter_{a.half}.safetensors": to_half_state(matter, matter_sd, dt),
    }
    if a.int8:
        files["mam2_main_int8_convrot.safetensors"] = quantized_state(MAM2Tracker, main_sd, main_int8_select, dt)
        files["mam2_matter_int8_convrot.safetensors"] = quantized_state(build_matter, matter_sd, matter_int8_select, dt)
    report = {}
    for name, sd in files.items():
        p = os.path.join(a.out, name)
        save(sd, p, meta)
        report[name] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        print(name, report[name])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    _cli()
