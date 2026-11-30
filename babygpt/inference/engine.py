"""Streaming inference engine: KV cache, sampling controls, and per-token alternatives.

Usage:
    engine = Engine(model)
    for event in engine.stream(prompt_ids, stop_ids={end_id}):
        print(event.id, event.alternatives)   # alternatives = model's top-5 (id, prob)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from babygpt.model.gpt import GPT


@dataclass
class TokenEvent:
    id: int
    alternatives: list[tuple[int, float]]  # the model's top-5 next tokens, most likely first
    tool: bool = False  # inserted by a tool (e.g. a calculator result), not sampled


def sample_next(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    recent_ids: Iterable[int] = (),
    generator: torch.Generator | None = None,
) -> int:
    """Pick the next token id from a 1-D tensor of logits."""
    logits = logits.float().clone()
    if repetition_penalty != 1.0:
        # Make tokens that already appeared less likely, so replies don't loop.
        seen = torch.tensor(sorted(set(recent_ids)), dtype=torch.long)
        if seen.numel():
            vals = logits[seen]
            logits[seen] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )
    if temperature == 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        # Nucleus sampling: keep the smallest set of tokens whose probability adds up to top_p.
        sorted_probs, order = probs.sort(descending=True)
        outside = sorted_probs.cumsum(0) - sorted_probs > top_p  # always keeps the top token
        sorted_probs[outside] = 0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))


class Engine:
    def __init__(self, model: GPT) -> None:
        self.model = model.eval()
        self.block_size = model.config.block_size

    def _prefill(self, ids: list[int]):
        device = next(self.model.parameters()).device
        cache = self.model.new_kv_cache(1)
        logits, _ = self.model(torch.tensor([ids], device=device), kv_cache=cache)
        return cache, logits[0, -1]

    @torch.no_grad()
    def stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int | None = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        stop_ids: Iterable[int] = (),
        seed: int | None = None,
        tool: Callable[[list[int]], list[int]] | None = None,
        greedy_when: Callable[[list[int]], bool] | None = None,
    ) -> Iterator[TokenEvent]:
        """Yield generated tokens one at a time. Stops before yielding a stop token.

        ``tool`` sees the reply's ids after every token and may return ids to insert
        (e.g. a calculator result). Inserted tokens are yielded with ``tool=True`` and
        fed to the model as if it had written them. ``greedy_when`` sees the reply so far
        and can switch sampling off (temperature 0), e.g. while copying a search query.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        stop = set(stop_ids)
        device = next(self.model.parameters()).device
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        ids = list(prompt_ids)[-self.block_size :]  # a prompt longer than the context is trimmed
        cache, logits = self._prefill(ids)
        reply: list[int] = []
        # The repetition penalty only looks at tokens the model sampled itself. Copying from
        # the prompt (a search query from the question) or from tool output (an answer from a
        # Wikipedia passage) is what we want, so those tokens are never penalised.
        sampled: list[int] = []
        while len(reply) < max_new_tokens:
            logits_cpu = logits.float().cpu()
            temp = 0.0 if greedy_when is not None and greedy_when(reply) else temperature
            next_id = sample_next(
                logits_cpu, temp, top_k, top_p, repetition_penalty, sampled[-64:], gen
            )
            if next_id in stop:
                return
            top = F.softmax(logits_cpu, dim=-1).topk(5)
            yield TokenEvent(
                next_id, [(int(i), float(p)) for p, i in zip(top.values, top.indices, strict=True)]
            )
            feed = [next_id]
            reply.append(next_id)
            sampled.append(next_id)
            for extra in tool(reply) if tool else []:
                yield TokenEvent(extra, [], tool=True)
                feed.append(extra)
                reply.append(extra)
            ids += feed
            if cache.pos + len(feed) > self.block_size:
                # Context full: rebuild the cache from the most recent half of the tokens.
                cache, logits = self._prefill(ids[-(self.block_size // 2) :])
            else:
                out, _ = self.model(torch.tensor([feed], device=device), kv_cache=cache)
                logits = out[0, -1]

    def generate(self, prompt_ids: list[int], **kwargs) -> list[int]:
        return [e.id for e in self.stream(prompt_ids, **kwargs)]
