# Adapted from github.com/toyxyz/toyxyz_RGBMocap @ 5aae274 mocap/flow_soma/raw_flow.py (config embedded; statistics come from the weights)
"""Inference-only FlowHMR generator (HunyuanMotion MMDiT 0.46B + flow-matching sampler + latent decoder)."""
import torch

from .core.framework.loaders import load_object
from .sampling import RawSampling

# huggingface.co/fafsaf1/flowhmr-0.46B flowhmr_latest/config.yml @ 1eb105e (sha256 5deae018...), inference keys
NETWORK_MODULE = "flowhmr/network/hymotion_mmdit_for_v2m.HunyuanMotionMMDiT"
NETWORK_ARGS = dict(
    apply_rope_to_single_branch=True, ctxt_input_dim={"camera_R": 9, "feature": 3072}, dropout=0.0, feat_dim=1024,
    final_layer_cfg={"act_type": "silu", "zero_init": True}, gradient_checkpointing=True, input_dim=491,
    insert_start_token=False, mask_mode="narrowband_v2m", mlp_ratio=4.0, narrowband_length=2.0,
    narrowband_tm_length=0.0, narrowband_tt_length=None, narrowband_v2m_length=3.0, num_heads=16, num_layers=18,
    text_refiner_cfg={"num_layers": 2}, text_refiner_module="flowhmr/network/token_refiner.SingleTokenRefiner",
    time_factor=1000.0, vtxt_input_dim=768, with_long_skip_connection=False)
PIPELINE_ARGS = dict(motion_style="basic", pred_type="x1", noise_scheduler_cfg={"method": "euler"})
STAT_SHAPES = {"smooth_root_vel": (3,), "smooth_root_pos": (3,), "local_joints_positions": (52, 3),
               "global_rot_data": (52, 6), "local_rot_data": (52, 6), "rep_shapes": (16,), "rep_foot_contacts": (4,)}


class RawFlow(torch.nn.Module, RawSampling):
    def __init__(self, fps, query_chunk=256):
        super().__init__()
        self.motion_style = PIPELINE_ARGS["motion_style"]
        self.fps = fps
        self.latent_dim = self.LATENT_DIM
        self.pred_type = PIPELINE_ARGS["pred_type"]
        self._noise_scheduler_cfg = PIPELINE_ARGS["noise_scheduler_cfg"]
        self.validation_steps = 20
        self._component_split_sizes = list(self.COMPONENT_DIMS.values())
        for name, shape in STAT_SHAPES.items():  # values are loaded with the weights
            self.register_buffer(f"{name}_mean", torch.zeros(1, 1, *shape))
            self.register_buffer(f"{name}_std", torch.ones(1, 1, *shape))
        network = dict(NETWORK_ARGS, attention_backend="query_batched", attention_query_chunk_size=query_chunk)
        self.motion_transformer = load_object(NETWORK_MODULE, network)

    def decode_motion(self, latent, fps=None):
        return self._decode_latent_to_motion(latent, fps=fps)
