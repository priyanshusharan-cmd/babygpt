"""Batched sampling: many replies at once, for building on-policy training data.

The model uses learned absolute positions, so prompts in one batch must have the same
length (padding would shift positions). Prompts are grouped by length and each group is
generated together with a shared KV cache, which is tens of times faster than one by one.
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_batch(
    model,
    prompts: list[list[int]],
    max_new_tokens: int,
    stop_id: int,
    temperature: float = 0.8,
    top_k: int = 50,
    batch_size: int = 64,
    seed: int = 0,
) -> list[list[int]]:
    """Sample one continuation per prompt (stopping at ``stop_id``, which is not included)."""
    model.eval()
    device = next(model.parameters()).device
    block = model.config.block_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: list[list[int] | None] = [None] * len(prompts)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    for length, idxs in by_len.items():
        budget = min(max_new_tokens, block - length)
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            if budget <= 0:
                for i in chunk:
                    out[i] = []
                continue
            x = torch.tensor([prompts[i] for i in chunk], device=device)
            cache = model.new_kv_cache(len(chunk))
            logits, _ = model(x, kv_cache=cache, last_only=True)
            logits = logits[:, -1].float()
            replies: list[list[int]] = [[] for _ in chunk]
            done = [False] * len(chunk)
            for _ in range(budget):
                if temperature == 0:
                    nxt = logits.argmax(-1).cpu()
                else:
                    scaled = logits / temperature
                    kth = torch.topk(scaled, min(top_k, scaled.size(-1))).values[:, [-1]]
                    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                    probs = F.softmax(scaled, dim=-1).cpu()
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
                for r, t in enumerate(nxt.tolist()):
                    if done[r]:
                        continue
                    if t == stop_id:
                        done[r] = True
                    else:
                        replies[r].append(t)
                if all(done) or cache.pos + 1 > block:
                    break
                logits, _ = model(nxt.to(device).unsqueeze(1), kv_cache=cache)
                logits = logits[:, -1].float()
            for r, i in enumerate(chunk):
                out[i] = replies[r]
    return [o or [] for o in out]
