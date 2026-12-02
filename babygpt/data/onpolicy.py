"""On-policy preference pairs: the model's own right and wrong answers (for DPO, v1.5).

    python -m babygpt.data.onpolicy --ckpt out/v1.5.0/sft/best.pt --index indexes/simple_wiki \\
        --known-qa data/known_qa.jsonl --out data/dpo_v1_5

v1.4's DPO used made-up "bad" replies that were easy to tell apart, so the model learned
shortcuts (like replying shorter) and got worse. Here the model answers questions whose
answers we can check (reading a passage, maths) several times; a correct and a wrong
answer *it actually wrote* become one pair. Both come from the same model, so the only
difference DPO can learn from is being right. When every sample is wrong, the reference
answer is used as the chosen reply for some of them.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from babygpt.data.chat_format import render_prompt


def qa_items(n: int, known_path: str, searcher, seed: int) -> list[dict]:
    """Questions with a passage that contains the answer: SQuAD plus retrieved trivia."""
    import json

    from datasets import load_dataset

    from babygpt.data.identity import SYSTEM_PROMPT
    from babygpt.data.rag_v15 import grounded_reply
    from babygpt.rag.context import trim, with_passage

    items: list[dict] = []
    ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=20_000):
        if len(items) >= n // 2:
            break
        answers = row["answers"]["text"]
        passage = f"{row['title'].replace('_', ' ')}: {row['context']}"
        if answers and answers[0].lower() in trim(passage).lower():
            items.append(_qa(SYSTEM_PROMPT, passage, row["question"], answers[0], with_passage,
                             grounded_reply))  # fmt: skip
    rows = [json.loads(line) for line in Path(known_path).read_text().splitlines() if line]
    random.Random(seed).shuffle(rows)
    rows = rows[: n * 2]
    hits = searcher.search_many([r["question"] for r in rows], k=1)
    for r, h in zip(rows, hits, strict=True):
        if len(items) >= n:
            break
        a = r["answer"].rstrip(".")
        if h and a.lower() in trim(h[0]).lower():
            items.append(_qa(SYSTEM_PROMPT, h[0], r["question"], a, with_passage, grounded_reply))
    return items


def _qa(system, passage, question, answer, with_passage, grounded_reply) -> dict:
    return {
        "kind": "qa",
        "messages": [
            {"role": "system", "content": with_passage(system, passage)},
            {"role": "user", "content": question.strip()},
        ],
        "gold": answer.strip().rstrip("."),
        "reference": grounded_reply(passage, answer),
    }


def maths_items(n: int, seed: int) -> list[dict]:
    from babygpt.data.reasoning import SYSTEM_THINK, make_problem, reply_text

    rng = random.Random(seed)
    items = []
    for i in range(n):
        p = make_problem(rng, ["add", "sub", "mul", "word"][i % 4])
        items.append(
            {
                "kind": "maths",
                "messages": [
                    {"role": "system", "content": SYSTEM_THINK},
                    {"role": "user", "content": p.prompt},
                ],
                "gold": p.answer,
                "reference": reply_text(p, think=True),
            }
        )
    return items


def is_right(item: dict, text: str) -> bool:
    if item["kind"] == "maths":
        from babygpt.data.reasoning import extract_answer

        return extract_answer(text) == item["gold"]
    lowered = text.lower()
    return item["gold"].lower() in lowered and "not sure" not in lowered


def build_pairs(
    model, tok, items: list[dict], k: int, seed: int, budgets: dict[str, int], batch_size: int = 32
):
    """Sample ``k`` replies per item; return preference pairs and per-kind accuracy."""
    from babygpt.inference.batch import sample_batch

    end = tok.special_tokens["<|end|>"]
    prompts = [render_prompt(it["messages"], tok) for it in items]
    keep = [i for i, p in enumerate(prompts) if len(p) < model.config.block_size - 64]
    samples: dict[int, list[str]] = {i: [] for i in keep}
    for kind, budget in budgets.items():
        idx = [i for i in keep if items[i]["kind"] == kind]
        for s in range(k):
            outs = sample_batch(model, [prompts[i] for i in idx], budget, end,
                                temperature=0.9, seed=seed + s, batch_size=batch_size)  # fmt: skip
            for i, ids in zip(idx, outs, strict=True):
                samples[i].append(tok.decode(ids).strip())
    rng = random.Random(seed)
    pairs, stats = [], {}
    for i in keep:
        item = items[i]
        clean = [s for s in samples[i] if "<calc>" not in s and "<search>" not in s and s]
        right = [s for s in clean if is_right(item, s)]
        wrong = [s for s in clean if not is_right(item, s)]
        st = stats.setdefault(item["kind"], [0, 0])
        st[0] += len(right)
        st[1] += len(clean)
        if right and wrong:
            pairs.append((item["messages"], rng.choice(right), rng.choice(wrong)))
        elif wrong and rng.random() < 0.5:
            pairs.append((item["messages"], item["reference"], rng.choice(wrong)))
    accuracy = {kind: r / max(t, 1) for kind, (r, t) in stats.items()}
    return pairs, accuracy


def main(argv: list[str] | None = None) -> None:
    from babygpt.data.dpo_pairs import tokenize_pair
    from babygpt.rag.index import WikiSearch
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Build on-policy DPO pairs.")
    parser.add_argument("--ckpt", required=True, help="the fine-tuned chat model")
    parser.add_argument("--index", required=True)
    parser.add_argument("--known-qa", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-qa", type=int, default=8000)
    parser.add_argument("--n-maths", type=int, default=3000)
    parser.add_argument("--k", type=int, default=4, help="samples per question")
    parser.add_argument("--seed", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32, help="replies sampled at once")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    tok = tokenizer_from_meta(ckpt["tokenizer"])
    searcher = WikiSearch.load(args.index)
    items = qa_items(args.n_qa, args.known_qa, searcher, args.seed)
    items += maths_items(args.n_maths, args.seed)
    pairs, accuracy = build_pairs(model, tok, items, args.k, args.seed, {"qa": 80, "maths": 320},
                                  args.batch_size)  # fmt: skip
    rows = [t for p in pairs if (t := tokenize_pair(p, tok, model.config.block_size))]
    random.Random(args.seed).shuffle(rows)
    n_val = max(1, len(rows) // 50)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"train": rows[n_val:], "val": rows[:n_val], "fingerprint": tok.fingerprint(),
                "sample_accuracy": accuracy}, out / "pairs.pt")  # fmt: skip
    acc = ", ".join(f"{k} {v:.0%}" for k, v in accuracy.items())
    print(f"{len(rows) - n_val:,} train / {n_val:,} val on-policy pairs | sample accuracy: {acc}",
          flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
