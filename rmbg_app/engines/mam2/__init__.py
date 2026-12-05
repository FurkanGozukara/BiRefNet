"""Matting Anything 2 (ICLR 2026): promptable video matting for any object.

Vendored inference code from github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (modified SAM2 + PDD + MSS
tracker, MEMatte ViT-S matter), without hydra/omegaconf/iopath/timm/peft. See engine.py for the API.
"""
__all__ = ["MAM2Engine", "Cancelled", "matter_size"]


def __getattr__(name):  # lazy: importing the package (e.g. for the converter CLI) does not load the engine
    if name in __all__:
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
