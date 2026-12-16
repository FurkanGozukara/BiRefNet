# Vendored from github.com/yangtiming/Fast-SAM-3D-Body sam_3d_body/build_models.py @ d72aa36 (config embedded; weights loaded by the engine)
import copy

from .models.meta_arch import SAM3DBody
from .utils.config import get_config

# huggingface.co/facebook/sam-3d-body-dinov3 model_config.yaml @ 11aaa34 (sha256 1012fc3f...)
MODEL_CONFIG = {
    "TRAIN": {"USE_FP16": True, "FP16_TYPE": "bfloat16"},
    "MODEL": {
        "IMAGE_SIZE": [512, 512], "IMAGE_MEAN": [0.485, 0.456, 0.406], "IMAGE_STD": [0.229, 0.224, 0.225],
        "BACKBONE": {"TYPE": "dinov3_vith16plus", "PRETRAINED_WEIGHTS": "", "FROZEN_STAGES": -1, "DROP_PATH_RATE": 0.1},
        "DECODER": {
            "TYPE": "sam", "DIM": 1024, "DEPTH": 6, "HEADS": 8, "MLP_DIM": 1024, "DIM_HEAD": 64, "LAYER_SCALE_INIT": 0.0,
            "DROP_RATE": 0.0, "ATTN_DROP_RATE": 0.0, "DROP_PATH_RATE": 0.0, "FFN_TYPE": "origin", "ENABLE_TWOWAY": False,
            "REPEAT_PE": True, "FROZEN": False, "CONDITION_TYPE": "cliff", "USE_INTRIN_CENTER": True,
            "DO_INTERM_PREDS": True, "DO_INTERM_SUP": True, "DO_KEYPOINT_TOKENS": True, "DO_HAND_DETECT_TOKENS": True,
            "KEYPOINT_TOKEN_UPDATE": "v2", "KEYPOINT_TOKEN_UPDATE_COORD_EMB_USE_MLP": True,
            "DO_KEYPOINT3D_TOKENS": True},
        "PROMPT_ENCODER": {
            "ENABLE": True, "MAX_NUM_CLICKS": 2, "PROMPT_KEYPOINTS": "mhr70", "FROZEN": False,
            "KEYPOINT_SAMPLER": {"TYPE": "v1", "WORST_RATIO": 0.8, "KEYBODY_RATIO": 0.8, "NEGATIVE_RATIO": 0.1,
                                 "DUMMY_RATIO": 0.1, "DISTANCE_THRESH": 0.0001},
            "MASK_EMBED_TYPE": "v2", "MASK_PROMPT": "v1"},
        "PERSON_HEAD": {"POSE_TYPE": "mhr", "CAMERA_ENABLE": True, "CAMERA_TYPE": "perspective", "ZERO_POSE_INIT": True,
                        "ZERO_POSE_INIT_BODY_FACTOR": 1},
        "MHR_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1, "MHR_MODEL_PATH": ""},
        "CAMERA_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1, "DEFAULT_SCALE_FACTOR_HAND": 10},
        "ENABLE_BODY": True, "ENABLE_HAND": True,
    },
}


def build_sam_3d_body():
    """Construct the (randomly initialised) SAM 3D Body model and its config; the engine loads the weights."""
    cfg = get_config(copy.deepcopy(MODEL_CONFIG))
    return SAM3DBody(cfg), cfg
