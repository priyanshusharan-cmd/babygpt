"""Chat with a fine-tuned BabyGPT in the terminal.

Usage:
    python -m babygpt.chat --ckpt out/sft_42m/best.pt
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from babygpt.data.chat_format import render_prompt
from babygpt.inference.sampling import generate
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import END


def reply(
    model: GPT,
    tok: BPETokenizer,
    messages: list[dict[str, Any]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int | None = 50,
) -> tuple[str, bool]:
    """Generate the assistant's next message. Returns (text, stopped_cleanly)."""
    device = next(model.parameters()).device
    ids = render_prompt(messages, tok)
    # Keep room to answer: drop the oldest tokens if the conversation is too long.
    keep = max(1, model.config.block_size - max_new_tokens)
    ids = ids[-keep:]
    end = tok.special_tokens[END]
    out = generate(
        model,
        torch.tensor([ids], device=device),
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_id=end,
    )[0, len(ids) :].tolist()
    stopped = end in out
    if stopped:
        out = out[: out.index(end)]
    return tok.decode(out).strip(), stopped


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Chat with BabyGPT.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    tok = tokenizer_from_meta(ckpt["tokenizer"])
    print("BabyGPT is ready. Type a message, or 'reset' to start over, 'quit' to exit.\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "quit":
            break
        if text == "reset":
            history = []
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        answer, _ = reply(model, tok, history, temperature=args.temperature)
        history.append({"role": "assistant", "content": answer})
        print(f"babygpt> {answer}\n")


if __name__ == "__main__":
    main()
