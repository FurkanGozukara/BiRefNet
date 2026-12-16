# Package-local replacement for the Fast SAM 3D Body environment switches (values pinned by RGB MoCap
# mocap/flow_sam.py configure_fast_environment, github.com/toyxyz/toyxyz_RGBMocap @ 5aae274)
import builtins

FLAGS = dict(USE_COMPILE="0", USE_COMPILE_BACKBONE="0", USE_TRT_BACKBONE="0", MHR_USE_CUDA_GRAPH="0",
             PARALLEL_DECODERS="0", GPU_HAND_PREP="0", DEBUG_NAN="0", DEBUG_HAND_PREP="0", DEBUG_BACKBONE_INPUT="0",
             INTERM_TIMING="0", LAYER_DTYPE="none", IMG_SIZE="0", USE_DALI="0", MHR_NO_CORRECTIVES="0",
             SKIP_KEYPOINT_PROMPT="1", COMPILE_WARMUP_BATCH_SIZES="", KEYPOINT_PROMPT_INTERM_INTERVAL="999",
             DECODER_COMPILE="0", INTERM_COMPILE="0", VERBOSE="0")


def quiet_print(*args, **kwargs):
    if FLAGS.get("VERBOSE") == "1":
        builtins.print(*args, **kwargs)
