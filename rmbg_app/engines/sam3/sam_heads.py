# Vendored from facebookresearch/sam3 sam3/sam/{prompt_encoder.py,mask_decoder.py,transformer.py,common.py}, sam3/model/{multiplex_mask_decoder.py,memory.py,decoder.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""SAM-style heads of the SAM 3.1 tracker: prompt encoder, interactive mask decoder, multiplex mask decoder,
two-way transformer, memory encoder and the decoupled RoPE memory attention."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common import MLP, LayerNorm2d, PositionEmbeddingSine, apply_rotary_enc, compute_axial_cis, sdpa


# ----------------------------------------------------------------------------------------------- prompt encoder

class PositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 64):
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn((2, num_pos_feats)))

    def _pe_encoding(self, coords: Tensor) -> Tensor:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix.float()
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size):
        h, w = size
        dev = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=dev, dtype=torch.float32)
        y = (grid.cumsum(dim=0) - 0.5) / h
        x = (grid.cumsum(dim=1) - 0.5) / w
        return self._pe_encoding(torch.stack([x, y], dim=-1)).permute(2, 0, 1)

    def forward_with_coords(self, coords_input: Tensor, image_size) -> Tensor:
        coords = coords_input.clone().float()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords)


class PromptEncoder(nn.Module):
    def __init__(self, embed_dim=256, image_embedding_size=(72, 72), input_image_size=(1008, 1008), mask_in_chans=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)
        self.point_embeddings = nn.ModuleList([nn.Embedding(1, embed_dim) for _ in range(4)])
        self.not_a_point_embed = nn.Embedding(1, embed_dim)
        self.mask_input_size = (4 * image_embedding_size[0], 4 * image_embedding_size[1])
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2), LayerNorm2d(mask_in_chans // 4), nn.GELU(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2), LayerNorm2d(mask_in_chans), nn.GELU(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1))
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def get_dense_pe(self) -> Tensor:
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(self, points: Tensor, labels: Tensor) -> Tensor:
        points = points + 0.5
        pad_p = torch.zeros((points.shape[0], 1, 2), device=points.device, dtype=points.dtype)
        pad_l = -torch.ones((labels.shape[0], 1), device=labels.device, dtype=labels.dtype)
        points = torch.cat([points, pad_p], dim=1)
        labels = torch.cat([labels, pad_l], dim=1)
        pe = self.pe_layer.forward_with_coords(points, self.input_image_size)
        lab = labels.unsqueeze(-1)
        pe = torch.where(lab == -1, torch.zeros_like(pe) + self.not_a_point_embed.weight.float(), pe)
        for i in range(4):
            pe = torch.where(lab == i, pe + self.point_embeddings[i].weight.float(), pe)
        return pe

    def forward(self, points: Tuple[Tensor, Tensor], masks: Optional[Tensor]):
        coords, labels = points
        bs = coords.shape[0]
        sparse = self._embed_points(coords, labels)
        if masks is not None:
            dense = self.mask_downscaling(masks)
        else:
            dense = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(bs, -1, *self.image_embedding_size)
        return sparse, dense


# ----------------------------------------------------------------------------------------------- two-way transformer

class Attention(nn.Module):
    def __init__(self, embedding_dim, num_heads, downsample_rate=1):
        super().__init__()
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def _sep(self, x):
        b, n, c = x.shape
        return x.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)

    def forward(self, q, k, v):
        q, k, v = self._sep(self.q_proj(q)), self._sep(self.k_proj(k)), self._sep(self.v_proj(v))
        out = sdpa(q, k, v, site="twoway")
        b, h, n, c = out.shape
        return self.out_proj(out.transpose(1, 2).reshape(b, n, h * c))


class MLPBlock(nn.Module):
    def __init__(self, dim, mlp_dim):
        super().__init__()
        self.lin1 = nn.Linear(dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, dim)

    def forward(self, x):
        return self.lin2(F.relu(self.lin1(x)))


class TwoWayAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_dim=2048, skip_first_layer_pe=False):
        super().__init__()
        self.self_attn = Attention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn_token_to_image = Attention(dim, num_heads, 2)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLPBlock(dim, mlp_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.cross_attn_image_to_token = Attention(dim, num_heads, 2)
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries, keys, query_pe, key_pe):
        if self.skip_first_layer_pe:
            queries = self.self_attn(queries, queries, queries)
        else:
            q = queries + query_pe
            queries = queries + self.self_attn(q, q, queries)
        queries = self.norm1(queries)
        q, k = queries + query_pe, keys + key_pe
        queries = self.norm2(queries + self.cross_attn_token_to_image(q, k, keys))
        queries = self.norm3(queries + self.mlp(queries))
        q, k = queries + query_pe, keys + key_pe
        keys = self.norm4(keys + self.cross_attn_image_to_token(k, q, queries))
        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self, depth=2, embedding_dim=256, num_heads=8, mlp_dim=2048):
        super().__init__()
        self.layers = nn.ModuleList([TwoWayAttentionBlock(embedding_dim, num_heads, mlp_dim, i == 0) for i in range(depth)])
        self.final_attn_token_to_image = Attention(embedding_dim, num_heads, 2)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(self, image_embedding, image_pe, point_embedding):
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        queries, keys = point_embedding, image_embedding
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, image_pe)
        q, k = queries + point_embedding, keys + image_pe
        queries = self.norm_final_attn(queries + self.final_attn_token_to_image(q, k, keys))
        return queries, keys


def _upscale(output_upscaling, src, high_res_features):
    dc1, ln1, act1, dc2, act2 = output_upscaling
    feat_s0, feat_s1 = high_res_features
    up = act1(ln1(dc1(src) + feat_s1))
    return act2(dc2(up) + feat_s0)


def _upscaling(dim):
    return nn.Sequential(nn.ConvTranspose2d(dim, dim // 4, kernel_size=2, stride=2), LayerNorm2d(dim // 4), nn.GELU(),
                         nn.ConvTranspose2d(dim // 4, dim // 8, kernel_size=2, stride=2), nn.GELU())


class MaskDecoder(nn.Module):
    """Interactive SAM decoder (3 multimask outputs + 1 single, object score, stability-based dynamic multimask)."""

    def __init__(self, dim=256, num_multimask_outputs=3, stability_delta=0.05, stability_thresh=0.98):
        super().__init__()
        self.transformer = TwoWayTransformer(2, dim, 8, 2048)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.iou_token = nn.Embedding(1, dim)
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, dim)
        self.obj_score_token = nn.Embedding(1, dim)
        self.output_upscaling = _upscaling(dim)
        self.conv_s0 = nn.Conv2d(dim, dim // 8, 1)
        self.conv_s1 = nn.Conv2d(dim, dim // 4, 1)
        self.output_hypernetworks_mlps = nn.ModuleList([MLP(dim, dim, dim // 8, 3) for _ in range(self.num_mask_tokens)])
        self.iou_prediction_head = MLP(dim, 256, self.num_mask_tokens, 3)
        self.pred_obj_score_head = MLP(dim, dim, 1, 3)
        self.stability_delta = stability_delta
        self.stability_thresh = stability_thresh

    def forward(self, image_embeddings, image_pe, sparse, dense, multimask_output, high_res_features):
        n = sparse.shape[0]
        out_tokens = torch.cat([self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight], 0)
        tokens = torch.cat((out_tokens.unsqueeze(0).expand(n, -1, -1).to(sparse.dtype), sparse), dim=1)
        src = torch.repeat_interleave(image_embeddings, n, dim=0) + dense
        pos_src = torch.repeat_interleave(image_pe, n, dim=0)
        b, c, h, w = src.shape
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 1, :]
        mask_tokens_out = hs[:, 2: 2 + self.num_mask_tokens, :]
        src = src.transpose(1, 2).reshape(b, c, h, w)
        up = _upscale(self.output_upscaling, src, high_res_features)
        hyper_in = torch.stack([self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
                                for i in range(self.num_mask_tokens)], dim=1)
        b, c, h, w = up.shape
        masks = (hyper_in @ up.view(b, c, h * w)).view(b, -1, h, w)
        iou_pred = self.iou_prediction_head(iou_token_out)
        obj_logits = self.pred_obj_score_head(hs[:, 0, :])
        if multimask_output:
            masks, iou_pred = masks[:, 1:], iou_pred[:, 1:]
            tokens_out = mask_tokens_out[:, 1:]
        else:
            masks, iou_pred = self._dynamic_multimask_via_stability(masks, iou_pred)
            tokens_out = mask_tokens_out[:, 0:1]
        return masks, iou_pred, tokens_out, obj_logits

    def _dynamic_multimask_via_stability(self, all_masks, all_ious):
        mm, mi = all_masks[:, 1:], all_ious[:, 1:]
        best = torch.argmax(mi, dim=-1)
        bi = torch.arange(mi.size(0), device=all_ious.device)
        best_m, best_i = mm[bi, best].unsqueeze(1), mi[bi, best].unsqueeze(1)
        single_m, single_i = all_masks[:, 0:1], all_ious[:, 0:1]
        flat = single_m.flatten(-2)
        area_i = torch.sum(flat > self.stability_delta, dim=-1).float()
        area_u = torch.sum(flat > -self.stability_delta, dim=-1).float()
        stab = torch.where(area_u > 0, area_i / area_u, 1.0)
        stable = stab >= self.stability_thresh
        m = torch.where(stable[..., None, None].expand_as(single_m), single_m, best_m)
        i = torch.where(stable.expand_as(single_i), single_i, best_i)
        return m, i


class MultiplexMaskDecoder(nn.Module):
    """Propagation decoder: 16 multiplexed objects per bucket, 3 masks each (multimask outputs only)."""

    def __init__(self, dim=256, multiplex_count=16, num_multimask_outputs=3):
        super().__init__()
        self.transformer = TwoWayTransformer(2, dim, 8, 2048)
        self.multiplex_count = multiplex_count
        self.nper = num_multimask_outputs
        self.iou_token = nn.Embedding(multiplex_count, dim)
        self.obj_score_token = nn.Embedding(multiplex_count, dim)
        self.mask_tokens = nn.Embedding(multiplex_count * self.nper, dim)
        self.output_upscaling = _upscaling(dim)
        self.conv_s0 = nn.Conv2d(dim, dim // 8, 1)
        self.conv_s1 = nn.Conv2d(dim, dim // 4, 1)
        self.output_hypernetworks_mlps = nn.ModuleList([MLP(dim, dim, dim // 8, 3) for _ in range(self.nper)])
        self.iou_prediction_head = MLP(dim, 256, self.nper, 3)
        self.pred_obj_score_head = MLP(dim, dim, 1, 3)

    def forward(self, image_embeddings, image_pe, high_res_features, extra_per_object_embeddings):
        B = image_embeddings.shape[0]
        M, P = self.multiplex_count, self.nper
        tokens = torch.cat([self.obj_score_token.weight, self.iou_token.weight], 0).unsqueeze(0).expand(B, -1, -1)
        mask_tokens = self.mask_tokens.weight.view(1, M, P, -1).expand(B, -1, -1, -1)
        mask_tokens = (mask_tokens + extra_per_object_embeddings.unsqueeze(2)).flatten(1, 2)
        tokens = torch.cat([tokens.to(mask_tokens.dtype), mask_tokens], dim=1)
        src = image_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape
        hs, src = self.transformer(src, pos_src, tokens)
        obj_tok = hs[:, 0:M]
        iou_tok = hs[:, M:2 * M]
        mask_tok = hs[:, 2 * M: 2 * M + M * P].reshape(B, M, P, -1)
        src = src.transpose(1, 2).reshape(b, c, h, w)
        up = _upscale(self.output_upscaling, src, high_res_features)
        hyper_in = torch.stack([self.output_hypernetworks_mlps[i](mask_tok[:, :, i, :]) for i in range(P)], dim=2)
        b, c, h, w = up.shape
        masks = torch.bmm(hyper_in.flatten(1, 2), up.view(b, c, h * w)).view(b, M, P, h, w)
        iou_pred = self.iou_prediction_head(iou_tok).view(b, M, P)
        obj_logits = self.pred_obj_score_head(obj_tok)  # B, M, 1
        return masks, iou_pred, mask_tok, obj_logits


# ----------------------------------------------------------------------------------------------- memory encoder

class SimpleMaskDownSampler(nn.Module):
    def __init__(self, embed_dim=256, kernel_size=3, stride=2, padding=1, total_stride=16, interpol_size=(1152, 1152),
                 in_chans=32, starting_out_chan=4):
        super().__init__()
        num_layers = int(math.log2(total_stride) // math.log2(stride))
        self.encoder = nn.Sequential()
        cin, cout = in_chans, starting_out_chan
        for _ in range(num_layers):
            cout = cout * (stride ** 2)
            self.encoder.append(nn.Conv2d(cin, cout, kernel_size=kernel_size, stride=stride, padding=padding))
            self.encoder.append(LayerNorm2d(cout))
            self.encoder.append(nn.GELU())
            cin = cout
        self.encoder.append(nn.Conv2d(cout, embed_dim, kernel_size=1))
        self.interpol_size = list(interpol_size)

    def forward(self, x):
        if self.interpol_size != list(x.shape[-2:]):
            x = F.interpolate(x.float(), size=self.interpol_size, align_corners=False, mode="bilinear", antialias=True)
        return self.encoder(x)


class CXBlock(nn.Module):
    def __init__(self, dim=256, kernel_size=7, padding=3):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        inp = x
        x = self.norm(self.dwconv(x)).permute(0, 2, 3, 1)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = (self.gamma * x).permute(0, 3, 1, 2)
        return inp + x


class _Fuser(nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.layers = nn.ModuleList([CXBlock() for _ in range(n)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class SimpleMaskEncoder(nn.Module):
    def __init__(self, dim=256, multiplex_count=16):
        super().__init__()
        self.mask_downsampler = SimpleMaskDownSampler(in_chans=multiplex_count * 2)
        self.pix_feat_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.fuser = _Fuser(2)
        self.position_encoding = PositionEmbeddingSine(dim)

    def forward(self, pix_feat, masks):
        masks = self.mask_downsampler(masks)
        x = self.pix_feat_proj(pix_feat) + masks
        x = self.fuser(x)
        pos = self.position_encoding(x).to(x.dtype)
        return x, pos


# ----------------------------------------------------------------------------------------------- memory attention

class _RoPETable:
    def __init__(self, dim, size=72):
        self.dim = dim
        self.cache = {}

    def get(self, n, device):
        key = (n, str(device))
        t = self.cache.get(key)
        if t is None:
            s = int(math.sqrt(n))
            t = compute_axial_cis(self.dim, s, s).to(device)
            self.cache[key] = t
        return t


def _rope_attention(q, k, v, num_heads, rope: _RoPETable, num_k_exclude_rope=0, rope_k_repeat=False):
    b, n, cq = q.shape
    _, m, ck = k.shape
    q = q.reshape(b, n, num_heads, cq // num_heads).transpose(1, 2)
    k = k.reshape(k.shape[0], m, num_heads, ck // num_heads).transpose(1, 2)
    v = v.reshape(v.shape[0], m, num_heads, v.shape[2] // num_heads).transpose(1, 2)
    fc = rope.get(n, q.device)
    num_k_rope = m - num_k_exclude_rope
    q, k_r = apply_rotary_enc(q, k[:, :, :num_k_rope], fc, repeat_freqs_k=rope_k_repeat)
    if num_k_exclude_rope > 0:
        k = torch.cat([k_r, k[:, :, num_k_rope:]], dim=2)
    else:
        k = k_r
    if k.shape[0] != b:
        k = k.expand(b, -1, -1, -1)
    if v.shape[0] != b:
        v = v.expand(b, -1, -1, -1)
    out = sdpa(q, k, v, site="mem")
    return out.transpose(1, 2).reshape(b, n, -1)


class MemoryAttentionLayer(nn.Module):
    """DecoupledTransformerDecoderLayerv2 (pre-norm, RoPE self/cross attention, GELU FFN)."""

    def __init__(self, d_model=256, num_heads=8, dim_ff=2048):
        super().__init__()
        self.num_heads = num_heads
        for n in ("self_attn_q_proj", "self_attn_k_proj", "self_attn_v_proj", "self_attn_out_proj",
                  "cross_attn_q_proj", "cross_attn_k_proj", "cross_attn_v_proj", "cross_attn_out_proj",
                  "image_cross_attn_q_proj", "image_cross_attn_k_proj"):
            setattr(self, n, nn.Linear(d_model, d_model))
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.rope = _RoPETable(d_model // num_heads)

    def forward(self, image, tgt, memory_image, memory, memory_image_pos, num_k_exclude_rope):
        t2 = self.norm1(tgt)
        out = _rope_attention(self.self_attn_q_proj(t2), self.self_attn_k_proj(t2), self.self_attn_v_proj(t2),
                              self.num_heads, self.rope)
        tgt = tgt + self.self_attn_out_proj(out)
        t2 = self.norm2(tgt)
        q = self.image_cross_attn_q_proj(image) + self.cross_attn_q_proj(t2)
        k = self.image_cross_attn_k_proj(memory_image) + self.cross_attn_k_proj(memory) + memory_image_pos
        v = self.cross_attn_v_proj(memory)
        out = _rope_attention(q, k, v, self.num_heads, self.rope, num_k_exclude_rope, rope_k_repeat=True)
        tgt = tgt + self.cross_attn_out_proj(out)
        t2 = self.norm3(tgt)
        return tgt + self.linear2(F.gelu(self.linear1(t2)))


class MemoryAttention(nn.Module):
    def __init__(self, d_model=256, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([MemoryAttentionLayer(d_model) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, image, src, memory_image, memory, src_pos, memory_image_pos, memory_pos, num_obj_ptr_tokens):
        """All inputs seq-first: image [HW,1,C], src [HW,B,C], memory_image [Mi,1,C], memory [M,B,C].
        Returns [HW, B, C]."""
        output = src + 0.1 * src_pos
        output = output.transpose(0, 1)
        image = image.transpose(0, 1)
        memory = memory.transpose(0, 1)
        memory_pos = memory_pos.transpose(0, 1)
        memory_image = memory_image.transpose(0, 1)
        memory_image_pos = memory_image_pos.transpose(0, 1)
        if num_obj_ptr_tokens > 0:
            memory_image = torch.cat([memory_image, memory_image.new_zeros(
                (memory_image.shape[0], num_obj_ptr_tokens, memory_image.shape[2]))], dim=1)
            memory_image_pos = torch.cat([memory_image_pos, memory_pos[0:1, -num_obj_ptr_tokens:].to(memory_image_pos.dtype)], dim=1)
        for layer in self.layers:
            output = layer(image, output, memory_image, memory, memory_image_pos, num_obj_ptr_tokens)
        return self.norm(output).transpose(0, 1)
