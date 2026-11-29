"""Causal multi-head self-attention.

Two implementations of the same math:
- ``manual_attention``: softmax(Q·Kᵀ / √d) · V with a causal mask, written out by hand
  so every step is visible.
- PyTorch's ``scaled_dot_product_attention``: a fused kernel that is faster and uses
  less memory. A test checks both give the same answer.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from babygpt.config import ModelConfig
from babygpt.inference.kv_cache import KVCache


def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """q, k, v: (batch, heads, T, head_dim) -> (batch, heads, T, head_dim)."""
    T = q.size(-2)
    # How much each position attends to every other position: (batch, heads, T, T).
    # Dividing by √head_dim keeps scores from growing with dimension and saturating softmax.
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    # Causal mask: position t may only look at positions 0..t, never the future.
    allowed = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if training and dropout_p > 0:
        weights = F.dropout(weights, p=dropout_p)
    return weights @ v


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.fused = cfg.fused_attention
        # One matmul produces queries, keys and values for all heads at once.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0
    ) -> torch.Tensor:
        B, T, C = x.shape  # batch, time (tokens), channels (d_model)
        q, k, v = self.qkv(x).split(C, dim=2)
        # Split channels into heads: (B, T, C) -> (B, heads, T, head_dim).
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        p = self.dropout if self.training else 0.0
        if cache is not None:
            y = self._attend_cached(q, k, v, cache, layer)
        elif self.fused:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:
            y = manual_attention(q, k, v, dropout_p=p, training=self.training)
        # Put the heads back side by side: (B, heads, T, head_dim) -> (B, T, C).
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

    @staticmethod
    def _attend_cached(q, k, v, cache: KVCache, layer: int) -> torch.Tensor:
        """Attend the new queries over every cached key/value plus the new ones."""
        start, T = cache.pos, q.size(2)
        k_all, v_all = cache.update(layer, k, v)
        if start == 0:  # the prompt: ordinary causal attention
            return F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        if T == 1:  # one new token may look at everything before it
            return F.scaled_dot_product_attention(q, k_all, v_all)
        # Several new tokens after a cached prefix: token i sees keys up to start + i.
        allowed = torch.ones(T, start + T, dtype=torch.bool, device=q.device).tril(diagonal=start)
        return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allowed)
