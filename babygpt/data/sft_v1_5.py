"""Tokenize the v1.5.0 fine-tuning mix (context-first RAG, multi-turn, everyday chats).

    python -m babygpt.data.sft_v1_5 --tokenizer tokenizers/bpe32k.json --out data/sft_v1_5 \\
        --known-qa data/known_qa.jsonl --index indexes/simple_wiki

Sources (default sizes): 300K real chats (10% with a distractor passage), 60K maths with
the calculator, 6K persona chats, 60K SQuAD questions with their paragraph, trivia with a
retrieved passage, 120K simple questions (right passage / distractor / none), everyday
conversations x3, and 40K multi-turn chats that change topic every turn.
"""

from __future__ import annotations

import argparse
import random
from itertools import islice
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    from babygpt.data import identity, rag_v15
    from babygpt.data.identity import SYSTEM_PROMPT
    from babygpt.data.prepare_sft import prepare, stream_conversations
    from babygpt.data.reasoning import interleave
    from babygpt.data.reasoning import iter_conversations as maths_conversations
    from babygpt.rag.index import WikiSearch
    from babygpt.tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Tokenize the v1.5.0 fine-tuning mix.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--chat", type=int, default=300_000)
    parser.add_argument("--maths", type=int, default=60_000)
    parser.add_argument("--identity", type=int, default=6_000)
    parser.add_argument("--squad", type=int, default=60_000)
    parser.add_argument("--simple", type=int, default=120_000)
    parser.add_argument("--multi-turn", type=int, default=40_000)
    parser.add_argument("--everyday-epochs", type=int, default=3)
    parser.add_argument("--known-qa", required=True, help="from babygpt.data.known_qa")
    parser.add_argument("--index", required=True, help="from babygpt.rag.index")
    parser.add_argument("--max-len", type=int, default=513)
    parser.add_argument("--seed", type=int, default=15)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    searcher = WikiSearch.load(args.index)
    pool = rag_v15.article_pool(args.simple)
    simple = list(rag_v15.simple_chats(pool, args.seed))
    trivia = list(rag_v15.trivia_chats(args.known_qa, searcher, args.seed))
    personas = list(identity.iter_conversations(args.identity, args.seed))
    print(
        f"simple {len(simple):,} | trivia {len(trivia):,} | personas {len(personas):,}", flush=True
    )

    # Single exchanges under BabyGPT's plain system prompt, for the multi-turn mixes.
    plain = [c for c in simple if c[0]["content"] == SYSTEM_PROMPT]
    plain += [c[:3] for c in personas if c[0]["content"] == SYSTEM_PROMPT and len(c) >= 3]
    short_chats = []
    for c in islice(stream_conversations(), 20_000):
        turns = [m for m in c if m["role"] in ("user", "assistant")][:2]
        if len(turns) == 2 and turns[0]["role"] == "user" and len(turns[1]["content"].split()) < 90:
            short_chats.append([{"role": "system", "content": SYSTEM_PROMPT}, *turns])
    multi = list(rag_v15.multi_turn_chats(args.multi_turn, plain + short_chats, args.seed))

    chats = islice(stream_conversations(), args.chat) if args.chat else iter(())
    chats = (
        rag_v15.with_distractor(identity.with_system_prompt(c, rng, rate=1.0), pool, rng)
        for c in chats
    )
    everyday = list(rag_v15.everyday_chats(args.everyday_epochs))
    sources = [
        (chats, args.chat),
        (maths_conversations(args.maths, args.seed), args.maths),
        (iter(personas), len(personas)),
        (rag_v15.squad_chats(args.squad, args.seed), args.squad),
        (iter(trivia), len(trivia)),
        (iter(simple), len(simple)),
        (iter(everyday), len(everyday)),
        (iter(multi), len(multi)),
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
