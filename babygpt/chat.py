"""Chat with a fine-tuned BabyGPT in the terminal.

Usage:
    python -m babygpt.chat --ckpt out/sft_42m/best.pt [--index indexes/simple_wiki]

The search tool uses the Wikipedia index from ``python -m babygpt.rag.index`` when it exists.
Without one, every search gets "nothing found", so the model never answers from search
results it invented itself.
"""

from __future__ import annotations

import argparse
from typing import Any

from babygpt.data.chat_format import render_prompt
from babygpt.data.identity import SYSTEM_PROMPT
from babygpt.inference.engine import Engine
from babygpt.inference.tools import inside_tool_call, tool_hook
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import END


def reply(
    model: GPT,
    tok: BPETokenizer,
    messages: list[dict[str, Any]],
    max_new_tokens: int = 256,
    temperature: float = 0.4,
    top_k: int | None = 50,
    repetition_penalty: float = 1.0,
    tools: bool = True,
    searcher=None,
) -> tuple[str, bool]:
    """Generate the assistant's next message. Returns (text, stopped_cleanly).

    ``repetition_penalty`` > 1 discourages loops in chat; keep it at 1 for maths, where
    numbers legitimately repeat. With ``tools`` the calculator answers <calc> calls.
    """
    ids = render_prompt(messages, tok)
    # Keep room to answer: drop the oldest tokens if the conversation is too long.
    keep = max(1, model.config.block_size - max_new_tokens)
    ids = ids[-keep:]
    end = tok.special_tokens[END]
    out, stopped = [], True
    events = Engine(model).stream(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=1.0,
        repetition_penalty=repetition_penalty,
        stop_ids={end},
        tool=tool_hook(tok, searcher) if tools else None,
        greedy_when=inside_tool_call(tok) if tools else None,
    )
    for event in events:
        out.append(event.id)
    stopped = len(out) < max_new_tokens  # the engine stops early only at <|end|>
    return tok.decode(out).strip(), stopped


class NoSearch:
    """Stands in for a missing index: every search finds nothing."""

    def search(self, query: str, k: int = 1) -> list[str]:
        return []


def load_searcher(path: str | None):
    """The Wikipedia index at ``path`` if it exists, else ``NoSearch``."""
    from pathlib import Path

    if path and Path(path).is_dir():
        from babygpt.rag.index import WikiSearch

        return WikiSearch.load(path)
    return NoSearch()


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Chat with BabyGPT.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--index", default="indexes/simple_wiki", help="Wikipedia index")
    args = parser.parse_args(argv)

    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    tok = tokenizer_from_meta(ckpt["tokenizer"])
    searcher = load_searcher(args.index)
    if isinstance(searcher, NoSearch):
        print(f"(no search index at {args.index}: searches will find nothing)")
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
        answer, _ = reply(
            model,
            tok,
            [{"role": "system", "content": SYSTEM_PROMPT}, *history],
            temperature=args.temperature,
            repetition_penalty=1.1,
            searcher=searcher,
        )
        history.append({"role": "assistant", "content": answer})
        print(f"babygpt> {answer}\n")


if __name__ == "__main__":
    main()
