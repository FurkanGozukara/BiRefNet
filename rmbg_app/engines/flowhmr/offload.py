# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/gpu_offload.py (same block layout and hooks; the
# CPU weights are kept, pinned when possible, and uploaded asynchronously instead of moving modules back and forth)
"""Bounded synchronous transformer-block offload for inference-only workers.

Weights keep their existing dtype. Each offloaded block keeps one CPU copy of its tensors (pinned when possible);
before its forward the tensors are uploaded on the current stream, after it the GPU copies are dropped (nothing is
copied back: inference never changes the weights). The owner closes hooks before discarding/replacing a model.
"""


def groups(model):
    import torch
    found = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and name.endswith(
                ('blocks', 'frame_blocks', 'inter_frame_blocks')) and len(module):
            if not any(name.startswith(parent + '.') for parent, _ in found):
                found.append((name, module))
    if not found:raise RuntimeError('This model does not support the validated Low Memory block layout.')
    return found


def _tensors(block):
    for module in block.modules():
        for key, value in list(module._parameters.items()) + list(module._buffers.items()):
            if value is not None:
                yield module, key, value


class BlockOffload:
    def __init__(self, model, device, pin=True):
        self.handles = []
        self.model = model
        self.device = device
        self.closed = False
        self.blocks = []
        selected = groups(model)
        removed = []
        try:
            for name, group in selected:
                parent_name, _, key = name.rpartition('.')
                parent = model.get_submodule(parent_name) if parent_name else model
                del parent._modules[key]
                removed.append((parent, key, group))
            # Offloaded blocks are never temporarily uploaded during loading.
            model.to(device)
        finally:
            for parent, key, group in removed:parent._modules[key] = group
        try:
            for _, group in selected:
                for block in group:
                    block.cpu()
                    if pin:
                        self._pin(block)
                    self.blocks.append(block)
                    self.handles.append(block.register_forward_pre_hook(self._before))
                    self.handles.append(block.register_forward_hook(self._after, always_call=True))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _pin(block):
        for _, _, value in _tensors(block):
            try:
                value.data = value.data.pin_memory()
            except RuntimeError:  # no pinnable memory left: pageable copies still work
                return

    def _before(self, module, args):
        import torch
        if module.training or torch.is_grad_enabled():
            raise RuntimeError('Low Memory block offload requires evaluation without gradients.')
        host = []
        for owner, key, value in _tensors(module):
            host.append((value, value.data))
            value.data = value.data.to(self.device, non_blocking=True)
        module._offload_host = host

    def _after(self, module, args, output):
        for value, cpu in getattr(module, '_offload_host', ()):
            value.data = cpu
        module._offload_host = ()

    def close(self):
        if self.closed:return
        self.closed = True
        for handle in self.handles:handle.remove()
        self.handles.clear()
        for block in self.blocks:
            self._after(block, None, None)
        self.blocks = []
        if self.model is not None:self.model.cpu()
        self.model = None


def release(model):
    manager = getattr(model, '_mocap_offload', None)
    if manager is not None:
        manager.close()
        del model._mocap_offload
