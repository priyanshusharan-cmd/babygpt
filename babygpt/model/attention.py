"""Causal multi-head self-attention, plus the v2 pieces it uses (RMSNorm, RoPE).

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


class RMSNorm(nn.Module):
    """x / rms(x) * gain. Simpler than LayerNorm (no mean, no bias), used by Llama and v2.

    Computed in float32: on a T4 (float16 only) the squares would otherwise overflow.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def make_norm(cfg: ModelConfig, dim: int) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return RMSNorm(dim)
    return nn.LayerNorm(dim, bias=cfg.bias)


def rope_tables(cfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of every (position, frequency) pair: (block_size, head_dim / 2)."""
    d = cfg.head_dim
    inv_freq = 1.0 / cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    angles = torch.outer(torch.arange(cfg.block_size, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of channels by an angle that grows with position (RoPE).

    The dot product of a rotated query and key then depends only on how far apart the two
    tokens are, not where they are, so the model needs no position embeddings.
    x: (B, heads, T, head_dim); cos, sin: (T, head_dim / 2).
    """
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head, self.n_kv, self.head_dim = cfg.n_head, cfg.kv_heads, cfg.head_dim
        self.dropout = cfg.dropout
        self.fused = cfg.fused_attention
        # One matmul produces queries, keys and values for all heads at once. With
        # grouped-query attention there are fewer key/value heads than query heads, and
        # each key/value head is shared by a group of query heads (a smaller KV cache).
        qkv_out = (self.n_head + 2 * self.n_kv) * self.head_dim
        self.qkv = nn.Linear(cfg.d_model, qkv_out, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape  # batch, time (tokens), channels (d_model)
        hd = self.head_dim
        q, k, v = self.qkv(x).split([self.n_head * hd, self.n_kv * hd, self.n_kv * hd], dim=2)
        # Split channels into heads: (B, T, heads * hd) -> (B, heads, T, hd).
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_kv, hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv, hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        p = self.dropout if self.training else 0.0
        if cache is not None:
            y = self._attend_cached(q, k, v, cache, layer)
        else:
            k, v = self._expand(k), self._expand(v)
            if self.fused:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
            else:
                y = manual_attention(q, k, v, dropout_p=p, training=self.training)
        # Put the heads back side by side: (B, heads, T, head_dim) -> (B, T, C).
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

    def _expand(self, t: torch.Tensor) -> torch.Tensor:
        """Repeat each key/value head for every query head in its group."""
        if self.n_kv == self.n_head:
            return t
        return t.repeat_interleave(self.n_head // self.n_kv, dim=1)

    def _attend_cached(self, q, k, v, cache: KVCache, layer: int) -> torch.Tensor:
        """Attend the new queries over every cached key/value plus the new ones."""
        start, T = cache.pos, q.size(2)
        k_all, v_all = cache.update(layer, k, v)  # the cache stores only the key/value heads
        k_all, v_all = self._expand(k_all), self._expand(v_all)
        if start == 0:  # the prompt: ordinary causal attention
            return F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        if T == 1:  # one new token may look at everything before it
            return F.scaled_dot_product_attention(q, k_all, v_all)
        # Several new tokens after a cached prefix: token i sees keys up to start + i.
        allowed = torch.ones(T, start + T, dtype=torch.bool, device=q.device).tril(diagonal=start)
        return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allowed)
