# Vendored from facebookresearch/sam3 sam3/model/{text_encoder_ve.py,tokenizer_ve.py} @ 31cb7e624e4fe95301b1be1d4e809111593d2e45 (inference subset)
"""SAM 3 text encoder (CLIP-style causal transformer, 24 x 1024, context 32) and its BPE tokenizer.

The tokenizer uses the `tokenizers` library with the CLIP `tokenizer.json` shipped next to the weights instead of the
upstream pure-Python BPE (which needs ftfy/regex); ids are verified against upstream in the reference check.
"""
from __future__ import annotations

import html
import re
from collections import OrderedDict
from typing import List

import torch
from torch import nn

from .common import MultiheadAttention

SOT_ID = 49406
EOT_ID = 49407


class ClipTokenizer:
    def __init__(self, tokenizer_json: str, context_length: int = 32):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.context_length = context_length

    @staticmethod
    def clean(text: str) -> str:
        text = html.unescape(html.unescape(text)).strip()
        return re.sub(r"\s+", " ", text).strip().lower()

    def encode(self, text: str) -> List[int]:
        return list(self.tok.encode(self.clean(text), add_special_tokens=False).ids)

    def __call__(self, texts, context_length=None) -> torch.LongTensor:
        if isinstance(texts, str):
            texts = [texts]
        n = context_length or self.context_length
        out = torch.zeros(len(texts), n, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [SOT_ID] + self.encode(t) + [EOT_ID]
            if len(ids) > n:
                ids = ids[:n]
                ids[-1] = EOT_ID
            out[i, : len(ids)] = torch.tensor(ids)
        return out


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, mlp_ratio=4.0):
        super().__init__()
        self.attn = MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)
        w = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d_model, w)), ("gelu", nn.GELU()),
                                              ("c_proj", nn.Linear(w, d_model))]))

    def forward(self, x, attn_mask=None):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, attn_mask=attn_mask)[0]
        return x + self.mlp(self.ln_2(x))


class _Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x, attn_mask=None):
        for r in self.resblocks:
            x = r(x, attn_mask=attn_mask)
        return x


class TextTransformer(nn.Module):
    def __init__(self, context_length=32, vocab_size=49408, width=1024, heads=16, layers=24):
        super().__init__()
        self.context_length = context_length
        self.width = width
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.transformer = _Transformer(width, layers, heads)
        self.ln_final = nn.LayerNorm(width)

    def forward(self, text):
        n = text.shape[1]
        x = self.token_embedding(text) + self.positional_embedding[:n]
        mask = torch.full((n, n), float("-inf"), device=x.device, dtype=x.dtype).triu_(1)
        x = self.transformer(x, attn_mask=mask)
        return self.ln_final(x)


class TextEncoder(nn.Module):
    """Returns (padding mask [B, L] True = pad, memory [L, B, 256] seq-first)."""

    def __init__(self, d_model=256, width=1024, heads=16, layers=24, context_length=32):
        super().__init__()
        self.context_length = context_length
        self.encoder = TextTransformer(context_length, 49408, width, heads, layers)
        self.resizer = nn.Linear(width, d_model)

    def forward(self, tokens: torch.Tensor):
        pad_mask = tokens == 0
        mem = self.encoder(tokens).transpose(0, 1)
        return pad_mask, self.resizer(mem)
