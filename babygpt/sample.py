"""Generate text from a trained checkpoint.

Usage:
    python -m babygpt.sample --ckpt out/shakespeare/latest.pt --prompt "ROMEO:" --tokens 500
"""

from __future__ import annotations

import argparse

import torch

from babygpt.config import config_from_dict
from babygpt.inference.sampling import generate
from babygpt.model.gpt import GPT
from babygpt.tokenizer.load import start_ids, tokenizer_from_meta
from babygpt.train import checkpoint
from babygpt.utils import pick_device


def load_model(path: str, device: torch.device) -> tuple[GPT, dict]:
    ckpt = checkpoint.load(path, device)
    cfg = config_from_dict(ckpt["config"])
    model = GPT(cfg.model).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sample text from a BabyGPT checkpoint.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_model(args.ckpt, device)
    tokenizer = tokenizer_from_meta(ckpt["tokenizer"])
    torch.manual_seed(args.seed)
    idx = torch.tensor([start_ids(tokenizer, args.prompt)], device=device)
    out = generate(model, idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
