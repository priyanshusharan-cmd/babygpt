"""Text generation, one token at a time.

This version recomputes the whole context for every new token. Phase 6 adds a KV
cache so each step only processes the newest token.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    stop_id: int | None = None,
) -> torch.Tensor:
    """Extend idx (B, T) by up to ``max_new_tokens`` tokens and return the result.

    temperature 0 always picks the most likely token (greedy). Higher temperature makes
    output more random. top_k keeps only the k most likely tokens before sampling.
    Generation stops early once every sequence has produced ``stop_id`` (e.g. <|end|>).
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    done = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        context = idx[:, -block_size:]  # the model can only see block_size tokens
        logits, _ = model(context)
        logits = logits[:, -1, :]  # only the prediction for the next position matters
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_id], dim=1)
        if stop_id is not None:
            done |= next_id.squeeze(1) == stop_id
            if done.all():
                break
    model.train(was_training)
    return idx
