"""The BabyGPT model: a decoder-only transformer.

tokens -> token (+ position) embeddings -> N x Block -> norm -> logits over the vocab
Each Block is: x + Attention(norm(x)), then x + MLP(norm(x)) ("pre-norm").

v1 is GPT-2 style (learned positions, LayerNorm, GELU). v2 is Llama style: RoPE, RMSNorm,
SwiGLU, grouped-query attention and QK-norm, all switched on in ModelConfig.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from babygpt.config import ModelConfig
from babygpt.inference.kv_cache import KVCache
from babygpt.model.attention import CausalSelfAttention, make_norm, rope_tables


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=cfg.bias)
        self.act = nn.GELU(approximate="tanh")  # the GELU variant GPT-2 used
        self.proj = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.act(self.fc(x))))


class SwiGLU(nn.Module):
    """silu(gate) * up, then down: a gated MLP (Llama, v2). One matmul makes gate and up."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 2 * cfg.mlp_hidden, bias=cfg.bias)
        self.proj = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc(x).chunk(2, dim=-1)
        return self.drop(self.proj(F.silu(gate) * up))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = make_norm(cfg, cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg, cfg.d_model)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer: int = 0,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cache, layer, rope)  # tokens exchange information
        x = x + self.mlp(self.ln2(x))  # each token is processed on its own
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)  # token embeddings
        self.rope = cfg.pos_emb == "rope"
        if self.rope:
            # Not saved in checkpoints: rebuilt from the config, so the context can grow
            # between training stages (1024 -> 2048) without changing any weights.
            cos, sin = rope_tables(cfg)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)  # learned position embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: the output layer reuses the token embedding matrix.
        # Saves vocab x d_model parameters and usually trains a little better.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # Each block adds two outputs to the residual stream (attention and MLP), so the
        # stream's variance grows with depth. Shrinking those output layers keeps it stable.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Total parameters, counting the tied embedding / output matrix once."""
        return sum(p.numel() for p in self.parameters())

    def new_kv_cache(self, batch_size: int = 1) -> KVCache:
        c = self.config
        p = next(self.parameters())
        return KVCache(
            c.n_layer, batch_size, c.kv_heads, c.block_size, c.head_dim, p.device, p.dtype
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token ids. Returns logits (B, T, vocab) and, given targets, the loss.

        With ``kv_cache``, idx holds only the *new* tokens; their positions continue from
        what the cache already holds. This is the classic bug spot: forgetting that offset.
        ``last_only`` returns logits for the last position only (B, 1, vocab): a prompt's
        full logits are B x T x 32K floats, which is gigabytes for a batch of long prompts.
        """
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        if start + T > self.config.block_size:
            raise ValueError(
                f"sequence of {start + T} tokens exceeds block_size {self.config.block_size}"
            )
        rope = None
        if self.rope:
            rope = (self.rope_cos[start : start + T], self.rope_sin[start : start + T])
            x = self.drop(self.wte(idx))
        else:
            pos = torch.arange(start, start + T, device=idx.device)
            x = self.drop(self.wte(idx) + self.wpe(pos))
        for i, block in enumerate(self.blocks):
            x = block(x, kv_cache, i, rope)
        if kv_cache is not None:
            kv_cache.advance(T)
        if last_only:
            x = x[:, -1:]
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            # -100 marks positions to skip; chat fine-tuning (Phase 5) uses it for user turns.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss
