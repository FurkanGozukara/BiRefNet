# Vendored from github.com/ChenyiZhang007/Matting-Anything-2 @ 6b60ac0 (sam2/modeling/sam2_base.py,
# sam2/sam2_video_predictor.py); hydra configuration replaced by the constants of configs/models/mam2_hiera_large.yaml
# and configs/inference.yaml, and the predictor reworked into a bounded streaming session.
"""MAM2 main model: Hiera-L image encoder + memory attention + PDD/MSS, tracking objects frame by frame.

Differences from upstream's ``SAM2VideoPredictor`` (same maths, bounded memory):
  * frames are pushed one at a time (``Session.put_frame``) instead of being loaded up front;
  * per-object outputs keep only what later frames read (memory features, object pointers) and only for
    the frames the memory bank can still reach (``KEEP`` frames back), so the state does not grow with the clip.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

from .common import MLP, get_1d_sine_pe, select_closest_cond_frames
from .decoder import PromptableDualModeDecoder, PromptEncoder, TwoWayTransformer, mss_trimap
from .hiera import build_image_encoder
from .memory import MemoryAttention, MemoryEncoder

NO_OBJ_SCORE = -1024.0


class MAM2Tracker(nn.Module):
    """SAM2Base with the MAM2 Hiera-L configuration (all options fixed to the released inference config)."""

    def __init__(self):
        super().__init__()
        self.image_encoder = build_image_encoder()
        self.use_high_res_features_in_sam = True
        self.use_feature_fusion = True
        self.num_feature_levels = 3
        self.use_obj_ptrs_in_encoder = True
        self.max_obj_ptrs_in_encoder = 16
        self.mask_downsample = nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.add_tpos_enc_to_obj_ptrs = True
        self.proj_tpos_enc_in_obj_ptrs = True
        self.use_signed_tpos_enc_to_obj_ptrs = True
        self.only_obj_ptrs_in_the_past_for_eval = True
        self.memory_attention = MemoryAttention(d_model=256, num_layers=4)
        self.hidden_dim = 256
        self.memory_encoder = MemoryEncoder(out_dim=64)
        self.mem_dim = 64
        self.num_maskmem = 7
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(self.num_maskmem, 1, 1, self.mem_dim))
        self.no_mem_embed = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.no_mem_pos_enc = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.directly_add_no_mem_embed = True
        self.sigmoid_scale_for_mem_enc = 20.0
        self.sigmoid_bias_for_mem_enc = -10.0
        self.binarize_mask_from_pts_for_mem_enc = True
        self.non_overlap_masks_for_mem_enc = False
        self.memory_temporal_stride_for_eval = 1
        self.use_mask_input_as_output_without_sam = True
        self.multimask_output_in_sam = True
        self.multimask_min_pt_num = 0
        self.multimask_max_pt_num = 1
        self.multimask_output_for_tracking = True
        self.use_multimask_token_for_obj_ptr = True
        self.iou_prediction_use_sigmoid = True
        self.image_size = 1024
        self.backbone_stride = 16
        self.pred_obj_scores = True
        self.pred_obj_scores_mlp = True
        self.fixed_no_obj_ptr = True
        self.soft_no_obj_ptr = False
        self.no_obj_ptr = nn.Parameter(torch.zeros(1, self.hidden_dim))
        self.use_mlp_for_obj_ptr_proj = True
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(1, self.mem_dim))
        self.max_cond_frames_in_attn = -1
        self.use_mss = True
        for p in (self.maskmem_tpos_enc, self.no_mem_embed, self.no_mem_pos_enc, self.no_obj_ptr,
                  self.no_obj_embed_spatial):
            trunc_normal_(p, std=0.02)
        # SAM heads
        self.sam_prompt_embed_dim = self.hidden_dim
        self.sam_image_embedding_size = self.image_size // self.backbone_stride
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=self.sam_prompt_embed_dim,
            image_embedding_size=(self.sam_image_embedding_size, self.sam_image_embedding_size),
            input_image_size=(self.image_size, self.image_size), mask_in_chans=16)
        self.pdd = PromptableDualModeDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8),
            transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256, use_high_res_features=True,
            iou_prediction_use_sigmoid=True, pred_obj_scores=True, pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True, use_feature_fusion=True,
            dynamic_multimask_via_stability=True, dynamic_multimask_stability_delta=0.05,
            dynamic_multimask_stability_thresh=0.98)
        self.obj_ptr_proj = MLP(self.hidden_dim, self.hidden_dim, self.hidden_dim, 3)
        self.obj_ptr_tpos_proj = nn.Linear(self.hidden_dim, self.mem_dim)

    @property
    def device(self):
        return self.no_mem_embed.device

    # ------------------------------------------------------------------ SAM heads
    def _forward_sam_heads(self, backbone_features, point_inputs=None, mask_inputs=None, high_res_features=None,
                           multimask_output=False):
        backbone_features, backbone_features_no_mem = backbone_features
        B = backbone_features.size(0)
        device = backbone_features.device
        if point_inputs is not None:
            sam_point_coords = point_inputs["point_coords"]
            sam_point_labels = point_inputs["point_labels"]
        else:
            sam_point_coords = torch.zeros(B, 1, 2, device=device)
            sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)
        if mask_inputs is not None:
            if mask_inputs.shape[-2:] != self.sam_prompt_encoder.mask_input_size:
                sam_mask_prompt = F.interpolate(mask_inputs.float(), size=self.sam_prompt_encoder.mask_input_size,
                                                align_corners=False, mode="bilinear", antialias=True)
            else:
                sam_mask_prompt = mask_inputs
        else:
            sam_mask_prompt = None
        sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
            points=(sam_point_coords, sam_point_labels), boxes=None, masks=sam_mask_prompt)
        trimap, low_res_multimasks, ious, sam_output_tokens, object_score_logits = self.pdd(
            image_embeddings=backbone_features, image_pe=self.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings, dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output, repeat_image=False, high_res_features=high_res_features)
        is_obj_appearing = object_score_logits > 0
        low_res_multimasks = torch.where(is_obj_appearing[:, None, None], low_res_multimasks, NO_OBJ_SCORE)
        low_res_multimasks = low_res_multimasks.float()
        high_res_multimasks = F.interpolate(low_res_multimasks, size=(self.image_size, self.image_size),
                                            mode="bilinear", align_corners=False)
        sam_output_token = sam_output_tokens[:, 0]
        if multimask_output:
            best_iou_inds = torch.argmax(ious, dim=-1)
            batch_inds = torch.arange(B, device=device)
            low_res_masks = low_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            high_res_masks = high_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            if sam_output_tokens.size(1) > 1:
                sam_output_token = sam_output_tokens[batch_inds, best_iou_inds]
        else:
            low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks
        if self.use_mss:
            # Shared PDD on the features before memory attention (the first-pass trimap is discarded).
            trimap = mss_trimap(self.pdd, self.sam_prompt_encoder, backbone_features_no_mem, low_res_masks,
                                high_res_features, multimask_output)
        high_res_trimap = F.interpolate(trimap, size=(self.image_size, self.image_size), mode="bilinear",
                                        align_corners=False)
        obj_ptr = self.obj_ptr_proj(sam_output_token)
        lambda_is_obj_appearing = is_obj_appearing.float()
        obj_ptr = lambda_is_obj_appearing * obj_ptr
        obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr
        return (high_res_trimap, low_res_multimasks, high_res_multimasks, ious, low_res_masks, high_res_masks,
                obj_ptr, object_score_logits)

    def _use_mask_as_output(self, backbone_features, high_res_features, mask_inputs):
        out_scale, out_bias = 20.0, -10.0
        mask_inputs_float = mask_inputs.float()
        high_res_masks = mask_inputs_float * out_scale + out_bias
        low_res_masks = F.interpolate(high_res_masks, size=(high_res_masks.size(-2) // 4, high_res_masks.size(-1) // 4),
                                      align_corners=False, mode="bilinear", antialias=True)
        ious = mask_inputs.new_ones(mask_inputs.size(0), 1).float()
        raw_features = backbone_features + self.no_mem_embed.view(1, -1, 1, 1)
        trimap, _, _, _, _, _, obj_ptr, _ = self._forward_sam_heads(
            backbone_features=(raw_features, raw_features), mask_inputs=self.mask_downsample(mask_inputs_float),
            high_res_features=high_res_features)
        is_obj_appearing = torch.any(mask_inputs.flatten(1).float() > 0.0, dim=1)[..., None]
        lambda_is_obj_appearing = is_obj_appearing.float()
        object_score_logits = out_scale * lambda_is_obj_appearing + out_bias
        obj_ptr = lambda_is_obj_appearing * obj_ptr
        obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr
        return (trimap, low_res_masks, high_res_masks, ious, low_res_masks, high_res_masks, obj_ptr,
                object_score_logits)

    def forward_image(self, img_batch: torch.Tensor):
        backbone_out = self.image_encoder(img_batch)
        backbone_out["backbone_fpn"][0] = self.pdd.conv_s0(backbone_out["backbone_fpn"][0])
        backbone_out["backbone_fpn"][1] = self.pdd.conv_s1(backbone_out["backbone_fpn"][1])
        return backbone_out

    def _prepare_backbone_features(self, backbone_out):
        feature_maps = backbone_out["backbone_fpn"][-self.num_feature_levels:]
        vision_pos_embeds = backbone_out["vision_pos_enc"][-self.num_feature_levels:]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]
        return vision_feats, vision_pos_embeds, feat_sizes

    # ------------------------------------------------------------------ memory
    def _prepare_memory_conditioned_features(self, frame_idx, is_init_cond_frame, current_vision_feats,
                                             current_vision_pos_embeds, feat_sizes, output_dict, num_frames,
                                             track_in_reverse=False):
        B = current_vision_feats[-1].size(1)
        C = self.hidden_dim
        H, W = feat_sizes[-1]
        device = current_vision_feats[-1].device
        num_obj_ptr_tokens = 0
        tpos_sign_mul = -1 if track_in_reverse else 1
        if not is_init_cond_frame:
            to_cat_memory, to_cat_memory_pos_embed = [], []
            cond_outputs = output_dict["cond_frame_outputs"]
            assert len(cond_outputs) > 0
            selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
                frame_idx, cond_outputs, self.max_cond_frames_in_attn)
            t_pos_and_prevs = [(0, out) for out in selected_cond_outputs.values()]
            stride = self.memory_temporal_stride_for_eval
            for t_pos in range(1, self.num_maskmem):
                t_rel = self.num_maskmem - t_pos
                if t_rel == 1:
                    prev_frame_idx = frame_idx - t_rel if not track_in_reverse else frame_idx + t_rel
                elif not track_in_reverse:
                    prev_frame_idx = ((frame_idx - 2) // stride) * stride
                    prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                else:
                    prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                    prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride
                out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                if out is None:
                    out = unselected_cond_outputs.get(prev_frame_idx, None)
                t_pos_and_prevs.append((t_pos, out))
            for t_pos, prev in t_pos_and_prevs:
                if prev is None:
                    continue
                # stored in bf16 (upstream); float32 here is lossless and lets fp32 mode run when no object
                # pointer is concatenated (upstream crashes there: bf16 memory into fp32 weights)
                feats = prev["maskmem_features"].to(device, non_blocking=True).float()
                to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))
                maskmem_enc = prev["maskmem_pos_enc"][-1].to(device)
                maskmem_enc = maskmem_enc.flatten(2).permute(2, 0, 1)
                maskmem_enc = maskmem_enc + self.maskmem_tpos_enc[self.num_maskmem - t_pos - 1]
                to_cat_memory_pos_embed.append(maskmem_enc)
            max_obj_ptrs_in_encoder = min(num_frames, self.max_obj_ptrs_in_encoder)
            ptr_cond_outputs = {t: out for t, out in selected_cond_outputs.items()
                                if (t >= frame_idx if track_in_reverse else t <= frame_idx)}
            pos_and_ptrs = [(((frame_idx - t) * tpos_sign_mul), out["obj_ptr"]) for t, out in ptr_cond_outputs.items()]
            for t_diff in range(1, max_obj_ptrs_in_encoder):
                t = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
                if t < 0 or (num_frames is not None and t >= num_frames):
                    break
                out = output_dict["non_cond_frame_outputs"].get(t, unselected_cond_outputs.get(t, None))
                if out is not None:
                    pos_and_ptrs.append((t_diff, out["obj_ptr"]))
            if len(pos_and_ptrs) > 0:
                pos_list, ptrs_list = zip(*pos_and_ptrs)
                obj_ptrs = torch.stack(ptrs_list, dim=0)
                t_diff_max = max_obj_ptrs_in_encoder - 1
                obj_pos = torch.tensor(pos_list).to(device=device, non_blocking=True)
                obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=C)
                obj_pos = self.obj_ptr_tpos_proj(obj_pos)
                obj_pos = obj_pos.unsqueeze(1).expand(-1, B, self.mem_dim)
                if self.mem_dim < C:
                    obj_ptrs = obj_ptrs.reshape(-1, B, C // self.mem_dim, self.mem_dim)
                    obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                    obj_pos = obj_pos.repeat_interleave(C // self.mem_dim, dim=0)
                to_cat_memory.append(obj_ptrs)
                to_cat_memory_pos_embed.append(obj_pos)
                num_obj_ptr_tokens = obj_ptrs.shape[0]
        else:
            # directly_add_no_mem_embed
            pix_feat_with_mem = current_vision_feats[-1] + self.no_mem_embed
            return pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
        memory = torch.cat(to_cat_memory, dim=0)
        memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)
        pix_feat_with_mem = self.memory_attention(curr=current_vision_feats, curr_pos=current_vision_pos_embeds,
                                                  memory=memory, memory_pos=memory_pos_embed,
                                                  num_obj_ptr_tokens=num_obj_ptr_tokens)
        return pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)

    def _encode_new_memory(self, current_vision_feats, feat_sizes, pred_masks_high_res, object_score_logits,
                           is_mask_from_pts):
        B = current_vision_feats[-1].size(1)
        C = self.hidden_dim
        H, W = feat_sizes[-1]
        pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
        if self.binarize_mask_from_pts_for_mem_enc and is_mask_from_pts:
            mask_for_mem = (pred_masks_high_res > 0).float()
        else:
            mask_for_mem = torch.sigmoid(pred_masks_high_res)
        mask_for_mem = mask_for_mem * self.sigmoid_scale_for_mem_enc
        mask_for_mem = mask_for_mem + self.sigmoid_bias_for_mem_enc
        maskmem_out = self.memory_encoder(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
        maskmem_features = maskmem_out["vision_features"]
        maskmem_pos_enc = maskmem_out["vision_pos_enc"]
        is_obj_appearing = (object_score_logits > 0).float()
        maskmem_features += (1 - is_obj_appearing[..., None, None]) * self.no_obj_embed_spatial[
            ..., None, None].expand(*maskmem_features.shape)
        return maskmem_features, maskmem_pos_enc

    def track_step(self, frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds, feat_sizes,
                   point_inputs, mask_inputs, output_dict, num_frames, track_in_reverse=False, run_mem_encoder=True,
                   prev_sam_mask_logits=None):
        current_out = {}
        high_res_features = [x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                             for x, s in zip(current_vision_feats[:-1], feat_sizes[:-1])]
        if point_inputs is None and mask_inputs is not None and self.use_mask_input_as_output_without_sam:
            pix_feat = current_vision_feats[-1].permute(1, 2, 0)
            pix_feat = pix_feat.view(-1, self.hidden_dim, *feat_sizes[-1])
            sam_outputs = self._use_mask_as_output(pix_feat, high_res_features, mask_inputs)
        else:
            B = current_vision_feats[-1].size(1)
            C = self.hidden_dim
            H, W = feat_sizes[-1]
            pix_feat_no_mem = (current_vision_feats[-1] + self.no_mem_embed).permute(1, 2, 0).view(B, C, H, W)
            pix_feat = self._prepare_memory_conditioned_features(
                frame_idx=frame_idx, is_init_cond_frame=is_init_cond_frame,
                current_vision_feats=current_vision_feats[-1:], current_vision_pos_embeds=current_vision_pos_embeds[-1:],
                feat_sizes=feat_sizes[-1:], output_dict=output_dict, num_frames=num_frames,
                track_in_reverse=track_in_reverse)
            if prev_sam_mask_logits is not None:
                mask_inputs = prev_sam_mask_logits
            num_pts = 0 if point_inputs is None else point_inputs["point_labels"].size(1)
            multimask_output = (self.multimask_output_in_sam
                                and (is_init_cond_frame or self.multimask_output_for_tracking)
                                and (self.multimask_min_pt_num <= num_pts <= self.multimask_max_pt_num))
            sam_outputs = self._forward_sam_heads(backbone_features=(pix_feat, pix_feat_no_mem),
                                                  point_inputs=point_inputs, mask_inputs=mask_inputs,
                                                  high_res_features=high_res_features,
                                                  multimask_output=multimask_output)
        trimap, _, _, _, low_res_masks, high_res_masks, obj_ptr, object_score_logits = sam_outputs
        current_out["trimap"] = trimap
        current_out["pred_masks"] = low_res_masks
        current_out["pred_masks_high_res"] = high_res_masks
        current_out["obj_ptr"] = obj_ptr
        current_out["object_score_logits"] = object_score_logits
        if run_mem_encoder:
            current_out["maskmem_features"], current_out["maskmem_pos_enc"] = self._encode_new_memory(
                current_vision_feats, feat_sizes, high_res_masks, object_score_logits,
                is_mask_from_pts=(point_inputs is not None))
        else:
            current_out["maskmem_features"] = None
            current_out["maskmem_pos_enc"] = None
        return current_out


# ============================================================================= streaming session

class Session:
    """Tracking state for one clip (upstream ``inference_state`` with bounded storage).

    Usage: ``put_frame(idx, image_1024)`` makes a frame's normalized 1024x1024 tensor current; prompts are added
    with ``add_points_or_box`` / ``add_mask`` on the current frame; ``preflight()`` encodes their memories;
    ``track(idx, reverse)`` returns ``{obj_id: trimap [1, 3, 1024, 1024]}`` for the current frame.
    """

    KEEP = 16  # frames reachable by the memory bank (6) and the object pointers (15) + 1

    def __init__(self, model: MAM2Tracker, video_hw, num_frames: Optional[int], device):
        self.model = model
        self.video_h, self.video_w = int(video_hw[0]), int(video_hw[1])
        self.num_frames = num_frames if num_frames is not None else 1 << 30
        self.device = torch.device(device)
        self.obj_id_to_idx: "OrderedDict[int, int]" = OrderedDict()
        self.obj_ids: List[int] = []
        self.point_inputs: Dict[int, dict] = {}
        self.mask_inputs: Dict[int, dict] = {}
        self.outputs: Dict[int, dict] = {}       # obj_idx -> {"cond_frame_outputs", "non_cond_frame_outputs"}
        self.temp_outputs: Dict[int, dict] = {}
        self.frames_tracked: Dict[int, dict] = {}
        self.constants: dict = {}
        self._feat_idx = None
        self._feat = None
        self._image = None
        self._image_idx = None

    # -------------------------------------------------------------- frames / features
    def put_frame(self, frame_idx: int, image: torch.Tensor):
        """image: [3, 1024, 1024] float32, normalized like upstream (bicubic-resized RGB / 255, ImageNet mean/std)."""
        self._image_idx = frame_idx
        self._image = image
        if self._feat_idx != frame_idx:
            self._feat_idx, self._feat = None, None

    def _get_image_feature(self, frame_idx: int, batch_size: int):
        if self._feat_idx != frame_idx:
            if self._image_idx != frame_idx:
                raise RuntimeError(f"frame {frame_idx} is not the current frame ({self._image_idx})")
            image = self._image.to(self.device).float().unsqueeze(0)
            self._feat = self.model.forward_image(image)
            self._feat_idx = frame_idx
        backbone_out = self._feat
        fpn = [f.expand(batch_size, -1, -1, -1) for f in backbone_out["backbone_fpn"]]
        pos = [p.expand(batch_size, -1, -1, -1) for p in backbone_out["vision_pos_enc"]]
        return self.model._prepare_backbone_features({"backbone_fpn": fpn, "vision_pos_enc": pos})

    # -------------------------------------------------------------- objects
    def _obj_idx(self, obj_id: int) -> int:
        idx = self.obj_id_to_idx.get(obj_id)
        if idx is not None:
            return idx
        idx = len(self.obj_id_to_idx)
        self.obj_id_to_idx[obj_id] = idx
        self.obj_ids = list(self.obj_id_to_idx)
        self.point_inputs[idx] = {}
        self.mask_inputs[idx] = {}
        self.outputs[idx] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.temp_outputs[idx] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.frames_tracked[idx] = {}
        return idx

    def _maskmem_pos_enc(self, out_maskmem_pos_enc):
        if out_maskmem_pos_enc is None:
            return None
        if "maskmem_pos_enc" not in self.constants:
            self.constants["maskmem_pos_enc"] = [x[0:1].clone() for x in out_maskmem_pos_enc]
        cached = self.constants["maskmem_pos_enc"]
        b = out_maskmem_pos_enc[0].size(0)
        return [x.expand(b, -1, -1, -1) for x in cached]

    def _run_single_frame(self, output_dict, frame_idx, is_init_cond_frame, point_inputs, mask_inputs, reverse,
                          run_mem_encoder, prev_sam_mask_logits=None):
        vision_feats, vision_pos, feat_sizes = self._get_image_feature(frame_idx, 1)
        out = self.model.track_step(
            frame_idx=frame_idx, is_init_cond_frame=is_init_cond_frame, current_vision_feats=vision_feats,
            current_vision_pos_embeds=vision_pos, feat_sizes=feat_sizes, point_inputs=point_inputs,
            mask_inputs=mask_inputs, output_dict=output_dict, num_frames=self.num_frames, track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder, prev_sam_mask_logits=prev_sam_mask_logits)
        maskmem_features = out["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
        return {
            "trimap": out["trimap"],
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": self._maskmem_pos_enc(out["maskmem_pos_enc"]),
            "pred_masks": out["pred_masks"],
            "obj_ptr": out["obj_ptr"],
            "object_score_logits": out["object_score_logits"],
        }

    # -------------------------------------------------------------- prompts (on the current frame)
    @torch.inference_mode()
    def add_points_or_box(self, frame_idx: int, obj_id: int, points=None, labels=None, box=None):
        """Points (N, 2) x,y in source pixels with labels 1 (fg) / 0 (bg); box (x0, y0, x1, y1) in source pixels."""
        obj_idx = self._obj_idx(obj_id)
        if (points is not None) != (labels is not None):
            raise ValueError("points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("at least one of points or box must be provided")
        points = torch.zeros(0, 2, dtype=torch.float32) if points is None else torch.as_tensor(points, dtype=torch.float32)
        labels = torch.zeros(0, dtype=torch.int32) if labels is None else torch.as_tensor(labels, dtype=torch.int32)
        if points.dim() == 2:
            points = points.unsqueeze(0)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if box is not None:
            box = torch.as_tensor(box, dtype=torch.float32)
            points = torch.cat([box.reshape(1, 2, 2), points], dim=1)
            labels = torch.cat([torch.tensor([[2, 3]], dtype=torch.int32), labels], dim=1)
        points = points / torch.tensor([self.video_w, self.video_h])
        points = (points * self.model.image_size).to(self.device)
        labels = labels.to(self.device)
        point_inputs = {"point_coords": points, "point_labels": labels}
        self.point_inputs[obj_idx][frame_idx] = point_inputs
        self.mask_inputs[obj_idx].pop(frame_idx, None)
        return self._add_cond(obj_idx, frame_idx, point_inputs, None, with_prev=True)

    @torch.inference_mode()
    def add_mask(self, frame_idx: int, obj_id: int, mask):
        """mask: (H, W) at any size (bool, or float thresholded at 0.5 by the caller; >0 counts as foreground)."""
        obj_idx = self._obj_idx(obj_id)
        mask = torch.as_tensor(mask)
        if mask.dtype != torch.bool:
            mask = mask > 0
        assert mask.dim() == 2
        m = mask[None, None].float().to(self.device)
        if m.shape[-2:] != (self.model.image_size, self.model.image_size):
            m = F.interpolate(m, size=(self.model.image_size, self.model.image_size), align_corners=False,
                              mode="bilinear", antialias=True)
            m = (m >= 0.5).float()
        self.mask_inputs[obj_idx][frame_idx] = m
        self.point_inputs[obj_idx].pop(frame_idx, None)
        return self._add_cond(obj_idx, frame_idx, None, m, with_prev=False)

    def _add_cond(self, obj_idx, frame_idx, point_inputs, mask_inputs, with_prev):
        tracked = self.frames_tracked[obj_idx]
        is_init_cond_frame = frame_idx not in tracked
        reverse = False if is_init_cond_frame else tracked[frame_idx]["reverse"]
        out_dict = self.outputs[obj_idx]
        temp = self.temp_outputs[obj_idx]
        storage_key = "cond_frame_outputs" if is_init_cond_frame else "non_cond_frame_outputs"
        prev_logits = None
        if with_prev:
            prev = temp[storage_key].get(frame_idx)
            if prev is None:
                prev = out_dict["cond_frame_outputs"].get(frame_idx) or out_dict["non_cond_frame_outputs"].get(frame_idx)
            if prev is not None and prev.get("pred_masks") is not None:
                prev_logits = torch.clamp(prev["pred_masks"].to(self.device), -32.0, 32.0)
        out = self._run_single_frame(out_dict, frame_idx, is_init_cond_frame, point_inputs, mask_inputs, reverse,
                                     run_mem_encoder=False, prev_sam_mask_logits=prev_logits)
        temp[storage_key][frame_idx] = out
        return out

    @torch.inference_mode()
    def preflight(self):
        """Encode the memories of prompted frames that are current (upstream propagate_in_video_preflight)."""
        for obj_idx in range(len(self.obj_ids)):
            out_dict = self.outputs[obj_idx]
            temp = self.temp_outputs[obj_idx]
            for is_cond in (False, True):
                key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
                for frame_idx, out in list(temp[key].items()):
                    if out["maskmem_features"] is None:
                        if frame_idx != self._image_idx:
                            continue  # its frame is not current; encode it when it is
                        high_res = F.interpolate(out["pred_masks"].to(self.device),
                                                 size=(self.model.image_size, self.model.image_size),
                                                 mode="bilinear", align_corners=False)
                        vision_feats, _, feat_sizes = self._get_image_feature(frame_idx, 1)
                        feats, pos = self.model._encode_new_memory(vision_feats, feat_sizes, high_res,
                                                                   out["object_score_logits"], is_mask_from_pts=True)
                        out["maskmem_features"] = feats.to(torch.bfloat16)
                        out["maskmem_pos_enc"] = self._maskmem_pos_enc(pos)
                    out_dict[key][frame_idx] = out
                    temp[key].pop(frame_idx)
                    if is_cond:
                        out_dict["non_cond_frame_outputs"].pop(frame_idx, None)

    def pending_prompts(self) -> bool:
        return any(len(t["cond_frame_outputs"]) or len(t["non_cond_frame_outputs"]) for t in self.temp_outputs.values())

    def check_ready(self):
        for obj_idx, obj_id in enumerate(self.obj_ids):
            if not self.outputs[obj_idx]["cond_frame_outputs"]:
                raise RuntimeError(f"No prompt for object id {obj_id}")

    # -------------------------------------------------------------- tracking
    @torch.inference_mode()
    def track(self, frame_idx: int, reverse: bool = False) -> Dict[int, torch.Tensor]:
        """Track every object on the current frame; returns {obj_id: trimap probabilities [1, 3, 1024, 1024]}."""
        result = {}
        for obj_idx, obj_id in enumerate(self.obj_ids):
            out_dict = self.outputs[obj_idx]
            cond = out_dict["cond_frame_outputs"].get(frame_idx)
            if cond is not None:
                trimap = cond["trimap"]
            else:
                out = self._run_single_frame(out_dict, frame_idx, False, None, None, reverse, run_mem_encoder=True)
                trimap = out["trimap"]
                out_dict["non_cond_frame_outputs"][frame_idx] = {
                    "maskmem_features": out["maskmem_features"], "maskmem_pos_enc": out["maskmem_pos_enc"],
                    "obj_ptr": out["obj_ptr"], "object_score_logits": out["object_score_logits"]}
            self.frames_tracked[obj_idx][frame_idx] = {"reverse": reverse}
            result[obj_id] = trimap
        return result

    def prune(self, keep):
        """Drop non-conditioning outputs (and tracking marks) whose frame index fails ``keep(idx)``."""
        for obj_idx in range(len(self.obj_ids)):
            nc = self.outputs[obj_idx]["non_cond_frame_outputs"]
            for t in [t for t in nc if not keep(t)]:
                del nc[t]
            ft = self.frames_tracked[obj_idx]
            for t in [t for t in ft if not keep(t)]:
                del ft[t]

    def drop_cond_trimaps(self, frame_idx: int):
        for obj_idx in range(len(self.obj_ids)):
            c = self.outputs[obj_idx]["cond_frame_outputs"].get(frame_idx)
            if c is not None:
                c.pop("trimap", None)
                c["trimap"] = None

    def state_bytes(self) -> int:
        n = 0
        for d in self.outputs.values():
            for part in d.values():
                for out in part.values():
                    for v in out.values():
                        if isinstance(v, torch.Tensor):
                            n += v.numel() * v.element_size()
        return n
