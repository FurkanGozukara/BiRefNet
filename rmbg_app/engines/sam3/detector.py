# Vendored from facebookresearch/sam3 sam3/model/{geometry_encoders.py,encoder.py,decoder.py,maskformer_segmentation.py,model_misc.py,sam3_image.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""SAM 3 open-vocabulary detector: geometry prompt encoder, fusion encoder, DETR decoder with presence token and
box relative position bias, dot-product scoring and the instance segmentation head."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn

from .common import MLP, MultiheadAttention, PositionEmbeddingSine, gen_sineembed_for_position, inverse_sigmoid


def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


class EncoderLayer(nn.Module):
    """Pre-norm layer: self-attn (optionally with pos on q/k), cross-attn to `memory`, ReLU FFN."""

    def __init__(self, d_model=256, ffn=2048, heads=8, batch_first=True, pos_at_attn=True, pos_at_ca_keys=False):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, heads, batch_first=batch_first)
        self.cross_attn_image = MultiheadAttention(d_model, heads, batch_first=batch_first)
        self.linear1 = nn.Linear(d_model, ffn)
        self.linear2 = nn.Linear(ffn, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.pos_at_attn = pos_at_attn
        self.pos_at_ca_keys = pos_at_ca_keys

    def forward(self, tgt, memory, tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None):
        t2 = self.norm1(tgt)
        q = k = t2 + query_pos if self.pos_at_attn else t2
        tgt = tgt + self.self_attn(q, k, t2, key_padding_mask=tgt_key_padding_mask)[0]
        t2 = self.norm2(tgt)
        key = memory + pos if self.pos_at_ca_keys else memory
        tgt = tgt + self.cross_attn_image(t2, key, memory, key_padding_mask=memory_key_padding_mask)[0]
        t2 = self.norm3(tgt)
        return tgt + self.linear2(F.relu(self.linear1(t2)))


class GeometryEncoder(nn.Module):
    """Encodes point / box prompts (+ a CLS token) into prompt tokens [N, B, 256] (seq-first)."""

    def __init__(self, d_model=256, num_layers=3, roi_size=7):
        super().__init__()
        self.d_model = d_model
        self.roi_size = roi_size
        self.pos_enc = PositionEmbeddingSine(d_model)
        self.label_embed = nn.Embedding(2, d_model)
        self.cls_embed = nn.Embedding(1, d_model)
        self.points_direct_project = nn.Linear(2, d_model)
        self.points_pool_project = nn.Linear(d_model, d_model)
        self.points_pos_enc_project = nn.Linear(d_model, d_model)
        self.boxes_direct_project = nn.Linear(4, d_model)
        self.boxes_pool_project = nn.Conv2d(d_model, d_model, roi_size)
        self.boxes_pos_enc_project = nn.Linear(d_model + 2, d_model)
        self.final_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.img_pre_norm = nn.LayerNorm(d_model)
        self.encode = nn.ModuleList([EncoderLayer(d_model, batch_first=False, pos_at_attn=False, pos_at_ca_keys=True)
                                     for _ in range(num_layers)])
        self.encode_norm = nn.LayerNorm(d_model)

    def _encode_points(self, points, labels, img):
        # points [N, B, 2] normalized xy
        n, bs = points.shape[:2]
        emb = self.points_direct_project(points)
        grid = points.transpose(0, 1).unsqueeze(2) * 2 - 1
        sampled = F.grid_sample(img, grid.to(img.dtype), align_corners=False).squeeze(-1).permute(2, 0, 1)
        emb = emb + self.points_pool_project(sampled)
        x, y = points.unbind(-1)
        ex, ey = self.pos_enc._encode_xy(x.flatten().float(), y.flatten().float())
        enc = torch.cat([ex.view(n, bs, -1), ey.view(n, bs, -1)], -1).to(emb.dtype)
        emb = emb + self.points_pos_enc_project(enc)
        return emb + self.label_embed(labels.long())

    def _encode_boxes(self, boxes, labels, img):
        # boxes [N, B, 4] normalized cxcywh
        n, bs = boxes.shape[:2]
        emb = self.boxes_direct_project(boxes)
        H, W = img.shape[-2:]
        xyxy = box_cxcywh_to_xyxy(boxes) * torch.tensor([W, H, W, H], dtype=boxes.dtype, device=boxes.device).view(1, 1, 4)
        sampled = torchvision.ops.roi_align(img.float(), list(xyxy.float().transpose(0, 1).unbind(0)), self.roi_size)
        proj = self.boxes_pool_project(sampled.to(img.dtype)).view(bs, n, self.d_model).transpose(0, 1)
        emb = emb + proj
        cx, cy, w, h = boxes.unbind(-1)
        enc = self.pos_enc.encode_boxes(cx.flatten().float(), cy.flatten().float(), w.flatten().float(), h.flatten().float())
        emb = emb + self.boxes_pos_enc_project(enc.view(n, bs, -1).to(emb.dtype))
        return emb + self.label_embed(labels.long())

    def forward(self, img_feat_seq, img_pos_seq, feat_hw, points=None, point_labels=None, boxes=None, box_labels=None):
        """img_feat_seq / img_pos_seq: [HW, B, C]. points [N, B, 2], boxes [M, B, 4] (normalized)."""
        H, W = feat_hw
        bs = img_feat_seq.shape[1]
        img = self.img_pre_norm(img_feat_seq).permute(1, 2, 0).reshape(bs, -1, H, W)
        parts = []
        if points is not None and points.shape[0] > 0:
            parts.append(self._encode_points(points, point_labels, img))
        if boxes is not None and boxes.shape[0] > 0:
            parts.append(self._encode_boxes(boxes, box_labels, img))
        parts.append(self.cls_embed.weight.view(1, 1, self.d_model).repeat(1, bs, 1).to(img_feat_seq.dtype))
        x = torch.cat(parts, 0)
        mask = torch.zeros(bs, x.shape[0], dtype=torch.bool, device=x.device)
        x = self.norm(self.final_proj(x))
        for lay in self.encode:
            x = lay(x, img_feat_seq, tgt_key_padding_mask=mask, pos=img_pos_seq)
        return self.encode_norm(x), mask


class FusionEncoder(nn.Module):
    def __init__(self, d_model=256, num_layers=6):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, batch_first=True, pos_at_attn=True) for _ in range(num_layers)])

    def forward(self, src, pos, prompt, prompt_mask):
        """src/pos: [B, C, H, W]; prompt [L, B, C] seq-first. Returns memory [HW, B, C], pos [HW, B, C]."""
        x = src.flatten(2).transpose(1, 2)
        p = pos.flatten(2).transpose(1, 2)
        pr = prompt.transpose(0, 1)
        for layer in self.layers:
            x = layer(x, pr, memory_key_padding_mask=prompt_mask, query_pos=p)
        return x.transpose(0, 1), p.transpose(0, 1)


class DecoderLayer(nn.Module):
    def __init__(self, d_model=256, ffn=2048, heads=8):
        super().__init__()
        self.cross_attn = MultiheadAttention(d_model, heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ca_text = MultiheadAttention(d_model, heads)
        self.catext_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiheadAttention(d_model, heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ffn)
        self.linear2 = nn.Linear(ffn, d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, query_pos, memory_text, text_mask, memory, memory_pos, cross_attn_bias, presence):
        tgt = torch.cat([presence, tgt], 0)
        query_pos = torch.cat([torch.zeros_like(presence), query_pos], 0)
        q = tgt + query_pos
        tgt = self.norm2(tgt + self.self_attn(q, q, tgt)[0])
        tgt = self.catext_norm(tgt + self.ca_text(tgt + query_pos, memory_text, memory_text, key_padding_mask=text_mask)[0])
        bias = torch.cat([torch.zeros_like(cross_attn_bias[:, :, :1]), cross_attn_bias], 2)
        tgt = self.norm1(tgt + self.cross_attn(tgt + query_pos, memory + memory_pos, memory, attn_bias=bias)[0])
        tgt = self.norm3(tgt + self.linear2(F.relu(self.linear1(tgt))))
        return tgt[1:], tgt[:1]


class Decoder(nn.Module):
    def __init__(self, d_model=256, num_layers=6, num_queries=200, heads=8):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.layers = nn.ModuleList([DecoderLayer(d_model, 2048, heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.bbox_embed = MLP(d_model, d_model, 4, 3)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.reference_points = nn.Embedding(num_queries, 4)
        self.boxRPB_embed_x = MLP(2, d_model, heads, 2)
        self.boxRPB_embed_y = MLP(2, d_model, heads, 2)
        self.presence_token = nn.Embedding(1, d_model)
        self.presence_token_head = MLP(d_model, d_model, 1, 3)
        self.presence_token_out_norm = nn.LayerNorm(d_model)
        self.ref_point_head = MLP(2 * d_model, d_model, d_model, 2)

    def _rpb(self, ref_boxes, H, W):
        xyxy = box_cxcywh_to_xyxy(ref_boxes).transpose(0, 1)  # B, Q, 4
        bs, nq, _ = xyxy.shape
        ch = torch.arange(0, H, device=xyxy.device, dtype=torch.float32) / H
        cw = torch.arange(0, W, device=xyxy.device, dtype=torch.float32) / W
        dy = (ch.view(1, -1, 1) - xyxy.reshape(-1, 1, 4)[:, :, 1:4:2]).view(bs, nq, -1, 2)
        dx = (cw.view(1, -1, 1) - xyxy.reshape(-1, 1, 4)[:, :, 0:3:2]).view(bs, nq, -1, 2)
        dx = dx * 8
        dx = torch.sign(dx) * torch.log2(torch.abs(dx) + 1.0) / np.log2(8)
        dy = dy * 8
        dy = torch.sign(dy) * torch.log2(torch.abs(dy) + 1.0) / np.log2(8)
        wdt = self.boxRPB_embed_x.layers[0].weight.dtype
        dx = self.boxRPB_embed_x(dx.to(wdt))
        dy = self.boxRPB_embed_y(dy.to(wdt))
        B = dy.unsqueeze(3) + dx.unsqueeze(2)  # B, Q, H, W, heads
        return B.flatten(2, 3).permute(0, 3, 1, 2).contiguous()  # B, heads, Q, HW

    def forward(self, memory, memory_pos, feat_hw, memory_text, text_mask):
        bs = memory.shape[1]
        dt = memory.dtype
        out = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        ref = self.reference_points.weight.unsqueeze(1).repeat(1, bs, 1).float().sigmoid()
        presence = self.presence_token.weight[None].expand(1, bs, -1)
        H, W = feat_hw
        last_ref = ref
        for layer in self.layers:
            last_ref = ref
            qse = gen_sineembed_for_position(ref, self.d_model).to(dt)
            query_pos = self.ref_point_head(qse)
            bias = self._rpb(ref, H, W)
            out, presence = layer(out, query_pos, memory_text, text_mask, memory, memory_pos, bias, presence)
            delta = self.bbox_embed(self.norm(out)).float()
            ref = (delta + inverse_sigmoid(ref)).sigmoid()
        hs = self.norm(out)  # Q, B, C
        presence_logit = self.presence_token_head(self.presence_token_out_norm(presence)).squeeze(-1)  # 1, B
        boxes = ref  # refined boxes of the last layer (cxcywh, normalized), Q, B, 4
        return hs, boxes, presence_logit, last_ref


class DotProductScoring(nn.Module):
    def __init__(self, d_model=256, d_proj=256):
        super().__init__()
        self.prompt_mlp = MLP(d_model, 2048, d_model, 2, residual=True, out_norm=nn.LayerNorm(d_model))
        self.prompt_proj = nn.Linear(d_model, d_proj)
        self.hs_proj = nn.Linear(d_model, d_proj)
        self.scale = float(1.0 / np.sqrt(d_proj))

    def forward(self, hs, prompt, prompt_mask):
        """hs [B, Q, C]; prompt [L, B, C]; returns logits [B, Q]."""
        prompt = self.prompt_mlp(prompt)
        valid = (~prompt_mask).to(prompt.dtype).permute(1, 0)[..., None]
        pooled = (prompt * valid).sum(0) / torch.clamp(valid.sum(0), min=1.0)
        pp = self.prompt_proj(pooled)
        scores = torch.matmul(self.hs_proj(hs), pp.unsqueeze(-1)).squeeze(-1) * self.scale
        return scores.clamp(-12.0, 12.0)


class PixelDecoder(nn.Module):
    def __init__(self, hidden_dim=256, stages=3):
        super().__init__()
        self.conv_layers = nn.ModuleList([nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1) for _ in range(stages)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, hidden_dim) for _ in range(stages)])

    def forward(self, feats):
        prev = feats[-1]
        for i, f in enumerate(feats[:-1][::-1]):
            prev = f + F.interpolate(prev, size=f.shape[-2:], mode="nearest")
            prev = F.relu(self.norms[i](self.conv_layers[i](prev)))
        return prev


class MaskPredictor(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.mask_embed = MLP(hidden_dim, hidden_dim, hidden_dim, 3)


class SegmentationHead(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.pixel_decoder = PixelDecoder(d_model, 3)
        self.mask_predictor = MaskPredictor(d_model)
        self.cross_attend_prompt = MultiheadAttention(d_model, 8)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.semantic_seg_head = nn.Conv2d(d_model, 1, 1)
        self.instance_seg_head = nn.Conv2d(d_model, d_model, 1)

    def forward(self, fpn, queries, memory, prompt, prompt_mask):
        """fpn: [288, 144, 72] maps [B, C, h, w]; queries [B, Q, C]; memory [HW, B, C]. Returns logits [B, Q, 288, 288]."""
        t2 = self.cross_attn_norm(memory)
        memory = memory + self.cross_attend_prompt(t2, prompt, prompt, key_padding_mask=prompt_mask)[0]
        last = fpn[-1]
        enc = memory.permute(1, 2, 0).reshape(-1, *last.shape[1:])
        feats = [f.clone() for f in fpn[:-1]] + [enc]
        pix = self.pixel_decoder(feats)
        inst = self.instance_seg_head(pix)
        return torch.einsum("bqc,bchw->bqhw", self.mask_predictor.mask_embed(queries), inst)


class Detector(nn.Module):
    """Holds the detector heads (backbone and text encoder live in the engine)."""

    def __init__(self, d_model=256):
        super().__init__()
        self.geometry_encoder = GeometryEncoder(d_model)
        self.transformer = nn.Module()
        self.transformer.encoder = FusionEncoder(d_model)
        self.transformer.decoder = Decoder(d_model)
        self.segmentation_head = SegmentationHead(d_model)
        self.dot_prod_scoring = DotProductScoring(d_model)

    def forward(self, fpn, fpn_pos, text_mem, text_mask, points=None, point_labels=None, boxes=None, box_labels=None):
        """fpn/fpn_pos: detector-head feature lists [B, C, h, w] (last = 72x72 level).
        text_mem [L, B, C] seq-first, text_mask [B, L] (True = pad).
        Returns dict: logits [B, Q] (joint, sigmoid gives the score), boxes [B, Q, 4] xyxy normalized,
        masks [B, Q, 288, 288] logits, presence [B]."""
        feat, pos = fpn[-1], fpn_pos[-1]
        H, W = feat.shape[-2:]
        feat_seq = feat.flatten(2).permute(2, 0, 1)
        pos_seq = pos.flatten(2).permute(2, 0, 1)
        geo, geo_mask = self.geometry_encoder(feat_seq, pos_seq, (H, W), points, point_labels, boxes, box_labels)
        prompt = torch.cat([text_mem.to(geo.dtype), geo], 0)
        prompt_mask = torch.cat([text_mask, geo_mask], 1)
        memory, mem_pos = self.transformer.encoder(feat, pos, prompt, prompt_mask)
        hs, boxes_out, presence_logit, _ = self.transformer.decoder(memory, mem_pos, (H, W), prompt, prompt_mask)
        hs_b = hs.transpose(0, 1)  # B, Q, C
        cls = self.dot_prod_scoring(hs_b, prompt, prompt_mask).float()
        pres = presence_logit.float().transpose(0, 1)  # B, 1
        joint = inverse_sigmoid(cls.sigmoid() * pres.sigmoid()).clamp(-10.0, 10.0)
        masks = self.segmentation_head(fpn, hs_b, memory, prompt, prompt_mask)
        return {
            "logits": joint,
            "scores": cls.sigmoid() * pres.sigmoid(),
            "boxes": box_cxcywh_to_xyxy(boxes_out.transpose(0, 1)),
            "masks": masks,
            "presence": pres.squeeze(1),
            "queries": hs_b,
        }
