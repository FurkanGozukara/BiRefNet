# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/flow_soma/assets.py (calibration read from one packed .npz)
"""The five RGB MoCap SOMA-X calibration files, stored byte-exact inside one hosted .npz (uint8 arrays).

configure(path) must run before skeleton/morph/prior/safe are imported (they load the calibration at import time).
"""
import hashlib
import io

import numpy as np

HASHES = {
    "common.npz": "b32113601312ca97235add6ea4259692146761cbd481c2bd2fbd266889fb27cb",
    "prior.npz": "a0b4365b99c37bea0c39cc959c39878bac3c8128aa3eeed3301cdcfa05b1333c",
    "review14.json": "96373fdfcc71e10a819b4f918b2b27f29adf955fe90a9cfde32664e4b26b7346",
    "soma.npz": "fe29d083a0b934bb2b6414a3870a00aaf09aca838ab6a82c5efa6733136d010c",
    "stride11.json": "656f38e54a65834afce07332842e3f3f1f3277877600939f2b66cb560682f821",
}
_FILES = {}
_EXTRA = {}


class _Blob(io.BytesIO):
    def read_text(self, encoding="utf-8"):
        return self.getvalue().decode(encoding)


def configure(pack_path):
    """Load and verify the packed calibration (idempotent for the same content)."""
    files, extra = {}, {}
    with np.load(pack_path, allow_pickle=False) as data:
        for key in data.files:
            if key.startswith("file/"):
                files[key[5:]] = data[key].tobytes()
            else:
                extra[key] = data[key]
    for name, expected in HASHES.items():
        if name not in files or hashlib.sha256(files[name]).hexdigest() != expected:
            raise ValueError(f"Invalid FlowHMR SOMA-X calibration file: {name}")
    if _FILES and _FILES != files:
        raise RuntimeError("A different SOMA-X calibration is already loaded in this process")
    _FILES.update(files)
    _EXTRA.update(extra)


def asset(name):
    if name not in _FILES:
        raise RuntimeError("FlowHMR SOMA-X calibration is not loaded")
    return _Blob(_FILES[name])


def extra(name):
    return _EXTRA[name]
