"""Tokenize the v1.3.0+ fine-tuning mix (v1.4.0 adds --simple).

    python -m babygpt.data.sft_v1_3 --tokenizer tokenizers/bpe32k.json --out data/sft_v1_3 \\
        --chat 300000 --maths 60000 --identity 6000 --squad 50000 \\
        --known-qa data/known_qa.jsonl --index indexes/simple_wiki

Sources: real SmolTalk chats, step-by-step maths (with the calculator), persona chats
(identity from the system prompt), SQuAD search chats, and trivia questions answered
directly when the base model knows them or by searching otherwise.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterator
from itertools import islice
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    from babygpt.data import identity, search_qa, simple_qa
    from babygpt.data.prepare_sft import prepare, stream_conversations
    from babygpt.data.reasoning import interleave
    from babygpt.data.reasoning import iter_conversations as maths_conversations
    from babygpt.rag.index import WikiSearch
    from babygpt.tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Tokenize the v1.3.0 fine-tuning mix.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--chat", type=int, default=300_000)
    parser.add_argument("--maths", type=int, default=60_000)
    parser.add_argument("--identity", type=int, default=6_000)
    parser.add_argument("--squad", type=int, default=50_000)
    parser.add_argument("--simple", type=int, default=0, help="simple Wikipedia questions (v1.4)")
    parser.add_argument("--known-qa", required=True, help="from babygpt.data.known_qa")
    parser.add_argument("--index", required=True, help="from babygpt.rag.index")
    parser.add_argument("--max-len", type=int, default=513)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    searcher = WikiSearch.load(args.index)
    trivia = list(search_qa.trivia_conversations(args.known_qa, searcher, args.seed))
    print(f"trivia conversations: {len(trivia):,}", flush=True)

    def with_prompt(chats: Iterator[list[dict]]) -> Iterator[list[dict]]:
        return (identity.with_system_prompt(c, rng) for c in chats)

    chat = islice(stream_conversations(), args.chat) if args.chat else iter(())
    sources = [
        (with_prompt(chat), args.chat),
        (maths_conversations(args.maths, args.seed), args.maths),
        (identity.iter_conversations(args.identity, args.seed), args.identity),
        (with_prompt(search_qa.squad_conversations(args.squad, args.seed)), args.squad),
        (with_prompt(iter(trivia)), len(trivia)),
        (with_prompt(simple_qa.iter_conversations(args.simple, args.seed)), args.simple),
    ]
    tok = BPETokenizer.load(args.tokenizer)
    meta = prepare(interleave(sources, args.seed), tok, Path(args.out), args.max_len)
    print(
        f"conversations {meta['conversations']} | tokens {meta['tokens']} -> {args.out}", flush=True
    )


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
