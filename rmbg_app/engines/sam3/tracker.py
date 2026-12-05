# Vendored from facebookresearch/sam3 sam3/model/{video_tracking_multiplex.py,video_tracking_multiplex_demo.py,multiplex_utils.py,sam3_tracker_utils.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""SAM 3.1 multiplex memory tracker (inference only).

The model weights keep the upstream names (`tracker.model.*` in the checkpoint). `TrackGroup` holds the memory bank of a
set of objects that start on the same frame (one multiplex bucket per 16 objects) and runs one step per frame:
`init_with_prompts` (conditioning frame), `propagate` (memory-conditioned decoding) and `correct` (new prompts on a
tracked frame). Old non-conditioning memories are dropped as soon as they leave the attention window, so the VRAM per
group is bounded (7 mask memories + 16 object-pointer frames + the conditioning frames)."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common import MLP, get_1d_sine_pe
from .sam_heads import (MaskDecoder, MemoryAttention, MultiplexMaskDecoder, PositionEmbeddingRandom, PromptEncoder,
                        SimpleMaskEncoder)

NO_OBJ_SCORE = -1024.0
IMAGE_SIZE = 1008
LOW_RES = 288
INPUT_MASK_SIZE = 1152
NUM_MASKMEM = 7
MAX_OBJ_PTRS = 16
MAX_COND_FRAMES = 4
MULTIPLEX = 16


class TrackerModel(nn.Module):
    def __init__(self, dim=256, multiplex_count=MULTIPLEX):
        super().__init__()
        self.hidden_dim = dim
        self.multiplex_count = multiplex_count
        self.transformer = nn.Module()
        self.transformer.encoder = MemoryAttention(dim, 4)
        self.maskmem_backbone = SimpleMaskEncoder(dim, multiplex_count)
        self.interactive_sam_prompt_encoder = PromptEncoder(dim, (72, 72), (IMAGE_SIZE, IMAGE_SIZE), 16)
        self.interactive_sam_mask_decoder = MaskDecoder(dim)
        self.sam_mask_decoder = MultiplexMaskDecoder(dim, multiplex_count, 3)
        self.image_pe_layer = PositionEmbeddingRandom(dim // 2)
        self.obj_ptr_proj = MLP(dim, dim, dim, 3)
        self.interactive_obj_ptr_proj = MLP(dim, dim, dim, 3)
        self.obj_ptr_tpos_proj = nn.Linear(dim, dim)
        self.no_obj_ptr_linear = nn.Linear(dim, dim)
        self.interactive_mask_downsample = nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(NUM_MASKMEM, 1, 1, dim))
        self.interactivity_no_mem_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(multiplex_count, dim))
        self.output_valid_embed = nn.Parameter(torch.zeros(multiplex_count, dim))
        self.output_invalid_embed = nn.Parameter(torch.zeros(multiplex_count, dim))
        self._prop_pe = {}

    # ------------------------------------------------------------------ features
    def frame_features(self, inter_feats, inter_pos, prop_feats, prop_pos):
        """Neck outputs ([288, 144, 72] lists) -> the per-frame tracker features."""
        d = self.interactive_sam_mask_decoder
        p = self.sam_mask_decoder
        inter_hr = [d.conv_s0(inter_feats[0]), d.conv_s1(inter_feats[1])]
        inter_pix = inter_feats[2] + self.interactivity_no_mem_embed.view(1, -1, 1, 1).to(inter_feats[2].dtype)
        prop_hr = [p.conv_s0(prop_feats[0]), p.conv_s1(prop_feats[1])]
        return {
            "inter_hr": inter_hr,
            "inter_pix": inter_pix,
            "prop_hr": prop_hr,
            "prop_seq": prop_feats[2].flatten(2).permute(2, 0, 1),  # HW, 1, C
            "prop_pos_seq": prop_pos[2].flatten(2).permute(2, 0, 1),
            "prop_pix": prop_feats[2],
        }

    def propagation_pe(self, device):
        key = str(device)
        pe = self._prop_pe.get(key)
        if pe is None:
            pe = self.image_pe_layer((72, 72)).unsqueeze(0)
            self._prop_pe[key] = pe
        return pe

    # ------------------------------------------------------------------ heads
    def _mix_no_obj_ptr(self, obj_ptr, appearing):
        lam = appearing.float().to(obj_ptr.dtype)
        return lam * obj_ptr + (1 - lam) * self.no_obj_ptr_linear(obj_ptr)

    def interactive_heads(self, feats, point_coords, point_labels, mask_inputs=None, multimask=False):
        """Interactive SAM decoder for N objects. point_coords [N, P, 2] in 1008 px; labels [N, P] (-1 = pad).
        mask_inputs: [N, 1, 288, 288] low-res mask prompt or None."""
        pe = self.interactive_sam_prompt_encoder
        sparse, dense = pe((point_coords, point_labels), mask_inputs)
        dt = feats["inter_pix"].dtype
        low_multi, ious, tokens, obj_logits = self.interactive_sam_mask_decoder(
            feats["inter_pix"], pe.get_dense_pe().to(dt), sparse.to(dt), dense.to(dt), multimask, feats["inter_hr"])
        return self._finish(low_multi, ious, tokens, obj_logits, multimask, interactive=True)

    def _finish(self, low_multi, ious, tokens, obj_logits, multimask, interactive):
        obj_logits = obj_logits.float()
        appearing = obj_logits > 0
        low_multi = torch.where(appearing[:, None, None], low_multi.float(), torch.full_like(low_multi.float(), NO_OBJ_SCORE))
        ious = ious.float()
        if multimask:
            best = torch.argmax(ious, dim=-1)
            bi = torch.arange(ious.shape[0], device=ious.device)
            low = low_multi[bi, best].unsqueeze(1)
            tok = tokens[bi, best] if tokens.size(1) > 1 else tokens[:, 0]
        else:
            low = low_multi
            tok = tokens[:, 0]
        proj = self.interactive_obj_ptr_proj if interactive else self.obj_ptr_proj
        obj_ptr = self._mix_no_obj_ptr(proj(tok), appearing)
        return {"low": low, "obj_logits": obj_logits, "obj_ptr": obj_ptr, "ious": ious}

    def mask_as_output(self, feats, masks_1152: Tensor):
        """masks_1152: [N, 1, 1152, 1152] float in [0, 1]."""
        n = masks_1152.shape[0]
        dev = masks_1152.device
        dt = feats["inter_pix"].dtype
        m = masks_1152.to(dt)
        out = self.interactive_heads(feats, torch.zeros(n, 1, 2, device=dev), -torch.ones(n, 1, dtype=torch.int32, device=dev),
                                     mask_inputs=self.interactive_mask_downsample(m), multimask=False)
        high = masks_1152.float() * 20.0 - 10.0
        low = F.interpolate(high, size=(LOW_RES, LOW_RES), mode="bilinear", align_corners=False, antialias=True)
        appearing = torch.any(masks_1152.flatten(1) > 0.0, dim=1)[:, None]
        lam = appearing.float()
        obj_logits = 20.0 * lam - 10.0
        # the interactive heads already mixed by their own score; upstream then mixes again with the mask's presence
        obj_ptr = self._mix_no_obj_ptr(out["obj_ptr"], appearing)
        return {"low": low, "obj_logits": obj_logits, "obj_ptr": obj_ptr}

    def encode_memory(self, feats, group: "TrackGroup", high_res_masks: Tensor, obj_logits: Tensor, conditioning: List[int]):
        """high_res_masks [N, 1, 1008, 1008] logits (float32). Returns (maskmem [B, C, 72, 72], pos)."""
        dt = feats["prop_pix"].dtype
        mask_for_mem = torch.sigmoid(high_res_masks.float()) * 2.0 - 1.0
        n = mask_for_mem.shape[0]
        cond = torch.zeros(n, device=mask_for_mem.device, dtype=mask_for_mem.dtype)
        if conditioning:
            cond[conditioning] = 1.0
        cond_map = cond.view(-1, 1, 1, 1).expand_as(mask_for_mem)
        mux_m = group.mux(mask_for_mem).squeeze(2)
        mux_c = group.mux(cond_map).squeeze(2)
        x = torch.cat([mux_m, mux_c], dim=1)  # B, 32, 1008, 1008
        x = self.maskmem_backbone.mask_downsampler(x).to(dt)
        feat = self.maskmem_backbone.pix_feat_proj(feats["prop_pix"]) + x
        feat = self.maskmem_backbone.fuser(feat)
        pos = self.maskmem_backbone.position_encoding(feat).to(feat.dtype)
        app = (group.mux(obj_logits.float()) > 0).float()  # B, 16, 1
        no_obj = ((1 - app) * self.no_obj_embed_spatial.float().unsqueeze(0)).sum(dim=1)  # B, C
        feat = feat + no_obj.to(feat.dtype)[..., None, None]
        return feat, pos

    def memory_conditioned(self, feats, group: "TrackGroup", frame_idx: int, num_frames: int):
        B = group.num_buckets
        C = self.hidden_dim
        vis = feats["prop_seq"]  # HW, 1, C
        mem = self.gather_memory(feats, group, frame_idx, num_frames)
        if mem is None:
            return vis.expand(-1, B, -1).permute(1, 2, 0).reshape(B, C, 72, 72)
        return self.attend_memory(vis, feats["prop_pos_seq"], B, *mem)

    def attend_memory(self, vis, vis_pos, B: int, mem_img, memory, mem_img_pos, memory_pos, num_ptr_tokens: int):
        """GPU half of memory_conditioned (fixed shapes for a fixed memory layout: CUDA-graph friendly)."""
        out = self.transformer.encoder(vis, vis.expand(-1, B, -1), mem_img, memory, vis_pos.expand(-1, B, -1),
                                       mem_img_pos, memory_pos, num_ptr_tokens)
        return out.permute(1, 2, 0).reshape(B, self.hidden_dim, 72, 72)

    def gather_memory(self, feats, group: "TrackGroup", frame_idx: int, num_frames: int):
        """Python half of memory_conditioned: picks the memories and object pointers for this frame and concatenates
        them. Returns None when the group has no memory yet, else (mem_img, memory, mem_img_pos, memory_pos,
        num_ptr_tokens)."""
        B = group.num_buckets
        C = self.hidden_dim
        vis = feats["prop_seq"]  # HW, 1, C
        dev = vis.device
        reverse = group.reverse
        cond_sel, cond_unsel = select_closest_cond_frames(frame_idx, group.cond, MAX_COND_FRAMES)
        sign = -1 if reverse else 1
        t_pos_and_prevs = [((frame_idx - t) * sign, out, True) for t, out in cond_sel.items()]
        for t_pos in range(1, NUM_MASKMEM):
            t_rel = NUM_MASKMEM - t_pos
            prev = frame_idx + t_rel if reverse else frame_idx - t_rel
            out = group.noncond.get(prev)
            if out is None:
                out = cond_unsel.get(prev)
            t_pos_and_prevs.append((t_pos, out, False))
        prompt, prompt_pos, img_feat, img_pos = [], [], [], []
        for t_pos, prev, _is_cond in t_pos_and_prevs:
            if prev is None or prev.get("maskmem") is None:
                continue
            prompt.append(prev["maskmem"].flatten(2).permute(2, 0, 1))
            if t_pos <= 0 or t_pos >= NUM_MASKMEM:
                tpos = self.maskmem_tpos_enc[NUM_MASKMEM - 1]
            else:
                tpos = self.maskmem_tpos_enc[NUM_MASKMEM - t_pos - 1]
            mpos = prev["maskmem_pos"].flatten(2).permute(2, 0, 1)
            prompt_pos.append(mpos + tpos.to(mpos.dtype))
            img_feat.append(prev["img"])
            img_pos.append(prev["img_pos"] + tpos.to(prev["img_pos"].dtype))
        # object pointers
        max_ptrs = min(num_frames, MAX_OBJ_PTRS)
        pos_and_outs = [(abs(frame_idx - t), out) for t, out in cond_sel.items()]
        for t_diff in range(1, max_ptrs):
            t = frame_idx + t_diff if reverse else frame_idx - t_diff
            if t < 0 or t >= num_frames:
                break
            out = group.noncond.get(t, cond_unsel.get(t))
            if out is not None:
                pos_and_outs.append((t_diff, out))
        num_ptr_tokens = 0
        pos_and_outs = [(p, o) for p, o in pos_and_outs if "obj_ptr" in o]
        if pos_and_outs:
            pos_list = [p for p, _ in pos_and_outs]
            ptrs = torch.cat([o["obj_ptr"] for _, o in pos_and_outs], dim=1).transpose(0, 1)  # 16*n, B, C
            # pinned + non_blocking: a pageable host-to-device copy would wait for the whole queued GPU work
            rel = torch.tensor(pos_list, dtype=torch.float32)
            if dev.type == "cuda":
                rel = rel.pin_memory().to(dev, non_blocking=True)
            rel = rel / max(max_ptrs - 1, 1)
            obj_pos = self.obj_ptr_tpos_proj(get_1d_sine_pe(rel, C).to(self.obj_ptr_tpos_proj.weight.dtype))
            obj_pos = obj_pos.unsqueeze(1).expand(-1, B, -1).repeat_interleave(self.multiplex_count, dim=0)
            prompt.append(ptrs.to(vis.dtype))
            prompt_pos.append(obj_pos.to(vis.dtype))
            num_ptr_tokens = ptrs.shape[0]
        if not img_feat:
            return None
        memory = torch.cat([p.to(vis.dtype) for p in prompt], 0)
        memory_pos = torch.cat([p.to(vis.dtype) for p in prompt_pos], 0)
        mem_img = torch.cat([x.to(vis.dtype) for x in img_feat], 0)
        mem_img_pos = torch.cat([x.to(vis.dtype) for x in img_pos], 0)
        return mem_img, memory, mem_img_pos, memory_pos, num_ptr_tokens

    def propagation_heads(self, feats, group: "TrackGroup", pix_with_mem):
        valid = group.valid_mask().unsqueeze(-1).to(pix_with_mem.dtype)  # B, 16, 1
        extra = valid * self.output_valid_embed.unsqueeze(0).to(valid.dtype) + (1 - valid) * self.output_invalid_embed.unsqueeze(0).to(valid.dtype)
        masks, ious, tokens, obj_logits = self.sam_mask_decoder(pix_with_mem, self.propagation_pe(pix_with_mem.device).to(pix_with_mem.dtype),
                                                                feats["prop_hr"], extra)
        masks, ious, tokens, obj_logits = group.demux(masks), group.demux(ious), group.demux(tokens), group.demux(obj_logits)
        return self._finish(masks, ious, tokens, obj_logits, True, interactive=False)


def select_closest_cond_frames(frame_idx, cond_frame_outputs, max_cond_frame_num):
    if max_cond_frame_num == -1 or len(cond_frame_outputs) <= max_cond_frame_num:
        return cond_frame_outputs, {}
    selected = {}
    idx_before = max((t for t in cond_frame_outputs if t < frame_idx), default=None)
    if idx_before is not None:
        selected[idx_before] = cond_frame_outputs[idx_before]
    idx_after = min((t for t in cond_frame_outputs if t >= frame_idx), default=None)
    if idx_after is not None:
        selected[idx_after] = cond_frame_outputs[idx_after]
    num_remain = max_cond_frame_num - len(selected)
    inds_remain = sorted((t for t in cond_frame_outputs if t not in selected), key=lambda x: abs(x - frame_idx))[:num_remain]
    selected.update((t, cond_frame_outputs[t]) for t in inds_remain)
    unselected = {t: v for t, v in cond_frame_outputs.items() if t not in selected}
    return selected, unselected


class TrackGroup:
    """Objects that share a memory bank (upstream: one multiplex state). Slots are filled bucket by bucket."""

    def __init__(self, obj_ids: List[int], device, multiplex_count=MULTIPLEX, reverse=False, start_frame=0):
        self.obj_ids = list(obj_ids)
        self.multiplex_count = multiplex_count
        n = len(obj_ids)
        self.num_buckets = max(1, (n + multiplex_count - 1) // multiplex_count)
        self.slots = torch.arange(n, device=device)  # object index -> flat slot
        self.device = device
        self.reverse = reverse
        self.start_frame = start_frame
        self.cond: Dict[int, dict] = {}
        self.noncond: Dict[int, dict] = {}

    def clone_for_direction(self, reverse):
        g = TrackGroup(self.obj_ids, self.device, self.multiplex_count, reverse, self.start_frame)
        g.cond = dict(self.cond)
        return g

    def valid_mask(self):
        v = torch.zeros(self.num_buckets * self.multiplex_count, device=self.device, dtype=torch.bool)
        v.index_fill_(0, self.slots, True)  # a scalar fill: `v[slots] = True` copies a CPU scalar (breaks graph capture)
        return v.view(self.num_buckets, self.multiplex_count)

    def mux(self, x: Tensor) -> Tensor:
        out = x.new_zeros((self.num_buckets * self.multiplex_count,) + tuple(x.shape[1:]))
        out[self.slots] = x
        return out.view((self.num_buckets, self.multiplex_count) + tuple(x.shape[1:]))

    def demux(self, x: Tensor) -> Tensor:
        flat = x.reshape((self.num_buckets * self.multiplex_count,) + tuple(x.shape[2:]))
        return flat[self.slots]

    def store(self, frame_idx, out, is_cond):
        (self.cond if is_cond else self.noncond)[frame_idx] = out
        if is_cond:
            self.noncond.pop(frame_idx, None)
        self.trim(frame_idx)

    def trim(self, frame_idx):
        """Drop memories that can no longer be attended (keeps RAM/VRAM bounded on long clips)."""
        keep_mem = NUM_MASKMEM - 1
        keep_ptr = MAX_OBJ_PTRS - 1
        for t in list(self.noncond.keys()):
            d = (frame_idx - t) if not self.reverse else (t - frame_idx)
            if d > keep_ptr or d < 0:
                del self.noncond[t]
            elif d > keep_mem:
                o = self.noncond[t]
                if "maskmem" in o:
                    self.noncond[t] = {"obj_ptr": o["obj_ptr"]}


def apply_non_overlap(masks: Tensor) -> Tensor:
    """masks [N, 1, H, W] logits: keep the highest-scoring object per pixel (others clamped to <= -10)."""
    if masks.size(0) <= 1:
        return masks
    max_inds = torch.argmax(masks, dim=0, keepdim=True)
    obj = torch.arange(masks.size(0), device=masks.device)[:, None, None, None]
    return torch.where(max_inds == obj, masks, torch.clamp(masks, max=-10.0))


def limit_points(coords: Tensor, labels: Tensor, max_points: int = 16):
    """Upstream demo keeps the first half and the last half when more than `max_points` points are given."""
    n = coords.shape[1]
    if max_points <= 0 or n <= max_points:
        return coords, labels
    first = max_points // 2
    last = max_points - first
    return (torch.cat([coords[:, :first], coords[:, -last:]], 1), torch.cat([labels[:, :first], labels[:, -last:]], 1))
