"""Block swapping: keep some transformer blocks on the GPU and stream the rest from pinned RAM.

Each offloaded block's tensors live in (pinned) CPU memory. A forward pre-hook makes sure the block is on the
GPU (waiting for a prefetch issued one block earlier on a copy stream) and starts copying the next offloaded
block; a forward hook drops the GPU copies again. With PCIe 4.0 a 190 MB INT8 FIBO-2 block copies in about the
time it computes, so streaming costs little speed.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class _Slot:
    """A module whose tensors live in pinned RAM and visit the GPU on demand (tied tensors stay shared)."""

    pinned_bytes = 0
    pageable_bytes = 0

    def __init__(self, module: nn.Module, pin: bool):
        self.module = module
        self.cpu: Dict[str, torch.Tensor] = {}
        self.alias: Dict[str, str] = {}  # name -> canonical name sharing its storage
        by_storage: Dict[tuple, str] = {}
        items = list(module.named_parameters(recurse=True, remove_duplicate=False)) + \
            list(module.named_buffers(recurse=True, remove_duplicate=False))
        for name, t in items:
            key = (t.device, t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape))
            if key in by_storage:
                self.alias[name] = by_storage[key]
                continue
            by_storage[key] = name
            c = t.detach().to("cpu")
            if pin and not c.is_pinned():
                try:
                    c = c.pin_memory()
                    _Slot.pinned_bytes += c.numel() * c.element_size()
                except RuntimeError:
                    _Slot.pageable_bytes += c.numel() * c.element_size()
            self.cpu[name] = c
        self.gpu: Optional[Dict[str, torch.Tensor]] = None
        self.ready: Optional[torch.cuda.Event] = None
        self._bind(self.cpu)

    def _bind(self, tensors: Dict[str, torch.Tensor]):
        names = list(tensors.items()) + [(a, tensors[c]) for a, c in self.alias.items()]
        for name, t in names:
            mod_name, _, attr = name.rpartition(".")
            mod = self.module.get_submodule(mod_name) if mod_name else self.module
            cur = getattr(mod, attr)
            if isinstance(cur, nn.Parameter):
                cur.data = t
            else:
                mod._buffers[attr] = t

    def prefetch(self, device, stream):
        if self.gpu is not None:
            return
        with torch.cuda.stream(stream):
            self.gpu = {n: t.to(device, non_blocking=True) for n, t in self.cpu.items()}
            self.ready = torch.cuda.Event()
            self.ready.record(stream)

    def activate(self, device, stream):
        if self.gpu is None:
            self.prefetch(device, stream)
        torch.cuda.current_stream().wait_event(self.ready)
        for t in self.gpu.values():
            t.record_stream(torch.cuda.current_stream())
        self._bind(self.gpu)

    def release(self):
        if self.gpu is not None:
            self._bind(self.cpu)
            self.gpu = None
            self.ready = None


class BlockSwapper:
    def __init__(self, blocks: List[nn.Module], resident: int, device, pin: bool = True):
        self.device = torch.device(device)
        self.blocks = list(blocks)
        self.resident = max(0, min(int(resident), len(self.blocks)))
        self.stream = torch.cuda.Stream(self.device)
        self.slots: List[Optional[_Slot]] = []
        self.handles = []
        for i, b in enumerate(self.blocks):
            if i < self.resident:
                b.to(self.device)
                self.slots.append(None)
            else:
                self.slots.append(_Slot(b, pin))
        offloaded = [i for i, s in enumerate(self.slots) if s is not None]
        for k, i in enumerate(offloaded):
            nxt = offloaded[k + 1] if k + 1 < len(offloaded) else (offloaded[0] if offloaded else None)
            self.handles.append(self.blocks[i].register_forward_pre_hook(self._pre(i, nxt)))
            self.handles.append(self.blocks[i].register_forward_hook(self._post(i)))
        # Prefetch the first offloaded block while resident blocks compute.
        if offloaded and self.resident > 0:
            self.handles.append(self.blocks[self.resident - 1].register_forward_pre_hook(self._pre_resident(offloaded[0])))

    @property
    def offloaded(self) -> int:
        return sum(1 for s in self.slots if s is not None)

    def _pre_resident(self, first):
        def hook(mod, args):
            self.slots[first].prefetch(self.device, self.stream)
        return hook

    def _pre(self, i, nxt):
        def hook(mod, args):
            self.slots[i].activate(self.device, self.stream)
            if nxt is not None and nxt != i:
                self.slots[nxt].prefetch(self.device, self.stream)
        return hook

    def _post(self, i):
        def hook(mod, args, out):
            self.slots[i].release()
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        for s in self.slots:
            if s is not None:
                s.release()  # blocks stay bound to their RAM copies; the next plan places them
        self.slots = [None] * len(self.blocks)


def module_bytes(m: nn.Module) -> int:
    """Bytes of distinct storages (tied weights count once)."""
    seen, n = set(), 0
    for t in list(m.parameters()) + list(m.buffers()):
        key = (t.device, t.untyped_storage().data_ptr()) if not t.is_meta else id(t)
        if key in seen:
            continue
        seen.add(key)
        n += t.numel() * t.element_size()
    return n
