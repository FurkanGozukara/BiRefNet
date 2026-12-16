# Replaces github.com/yangtiming/Fast-SAM-3D-Body sam_3d_body/utils/config.py @ d72aa36 (yacs/omegaconf loader)
"""Attribute-access config built from the model_config.yaml content (embedded in the engine)."""


class Cfg(dict):
    def __init__(self, data=None):
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = Cfg(value) if isinstance(value, dict) else value

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def defrost(self):
        return self

    def freeze(self):
        return self


def get_config(data):
    return Cfg(data)
