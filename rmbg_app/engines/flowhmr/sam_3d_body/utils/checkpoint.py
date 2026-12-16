# Replaces github.com/yangtiming/Fast-SAM-3D-Body sam_3d_body/utils/checkpoint.py @ d72aa36 (Lightning callback removed)


def load_state_dict(module, state_dict, strict=False, logger=None):
    return module.load_state_dict(state_dict, strict=strict)
