"""Measure generation speed with and without the KV cache.

Usage:
    python scripts/bench_generate.py                      # random weights, 42M shape
    python scripts/bench_generate.py --ckpt out/sft_42m/best.pt --device cpu

Speed doesn't depend on whether the weights are trained, so random weights give the
same numbers as the real model.
"""

from __future__ import annotations

import argparse
import time

import torch

from babygpt.config import ModelConfig
from babygpt.inference.engine import Engine
from babygpt.inference.sampling import generate
from babygpt.model.gpt import GPT
from babygpt.utils import pick_device


def tokens_per_second(fn, n_tokens: int) -> float:
    fn()  # warm-up
    t0 = time.perf_counter()
    fn()
    return n_tokens / (time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args(argv)
    device = pick_device(args.device)
    torch.manual_seed(0)
    if args.ckpt:
        from babygpt.sample import load_model

        model, _ = load_model(args.ckpt, device)
    else:
        cfg = ModelConfig(vocab_size=32768, block_size=512, n_layer=8, n_head=8, d_model=512)
        model = GPT(cfg).to(device).eval()
    engine = Engine(model)
    print(f"{model.num_params() / 1e6:.1f}M params on {device}, {args.tokens} new tokens\n")
    print(f"{'prompt':>8} | {'no cache':>10} | {'KV cache':>10} | speed-up")
    for prompt_len in (16, 128, 256):
        prompt = torch.randint(0, model.config.vocab_size, (1, prompt_len), device=device)
        slow = tokens_per_second(
            lambda p=prompt: generate(model, p, args.tokens, temperature=0), args.tokens
        )
        fast = tokens_per_second(
            lambda p=prompt: engine.generate(
                p[0].tolist(), max_new_tokens=args.tokens, temperature=0, repetition_penalty=1.0
            ),
            args.tokens,
        )
        print(f"{prompt_len:>8} | {slow:>7.1f} t/s | {fast:>7.1f} t/s | {fast / slow:.1f}x")


if __name__ == "__main__":
    main()
