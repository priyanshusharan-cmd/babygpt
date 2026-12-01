"""How much does BabyGPT know? A fixed set of factual questions with known answers.

Usage:
    python -m babygpt.eval.facts --ckpt out/v1.2.0/chat/best.pt --out facts.json
    python -m babygpt.eval.facts --ckpt out/v1.2.0/base/best.pt --base   # completion style

Chat models answer the question; base models complete a sentence ("The capital of Japan
is"). An answer counts if it contains any accepted answer. Greedy decoding, so results
repeat. None of these facts appear in BabyGPT's generated chat data, and the factual Q&A
training data drops questions about these subjects, so the score measures what the model
learned from pretraining, not answers it memorised in fine-tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ruff: noqa: E501  (one fact per line reads better)

# (subject, chat question, base-model sentence start, accepted answers)
FACTS: list[tuple[str, str, str, list[str]]] = [
    ("Japan", "What is the capital of Japan?", "The capital of Japan is", ["Tokyo"]),
    ("Kenya", "What is the capital of Kenya?", "The capital of Kenya is", ["Nairobi"]),
    ("Peru", "What is the capital of Peru?", "The capital of Peru is", ["Lima"]),
    ("Hungary", "What is the capital of Hungary?", "The capital of Hungary is", ["Budapest"]),
    ("Finland", "What is the capital of Finland?", "The capital of Finland is", ["Helsinki"]),
    ("Denmark", "What is the capital of Denmark?", "The capital of Denmark is", ["Copenhagen"]),
    ("Chile", "What is the capital of Chile?", "The capital of Chile is", ["Santiago"]),
    ("Cuba", "What is the capital of Cuba?", "The capital of Cuba is", ["Havana"]),
    ("Hamlet", "Who wrote Hamlet?", "Hamlet was written by", ["Shakespeare"]),
    (
        "Pride and Prejudice",
        "Who wrote Pride and Prejudice?",
        "Pride and Prejudice was written by",
        ["Austen"],
    ),
    ("War and Peace", "Who wrote War and Peace?", "War and Peace was written by", ["Tolstoy"]),
    (
        "Mona Lisa",
        "Who painted the Mona Lisa?",
        "The Mona Lisa was painted by",
        ["Leonardo", "da Vinci"],
    ),
    (
        "Starry Night",
        "Who painted The Starry Night?",
        "The Starry Night was painted by",
        ["Van Gogh", "Gogh"],
    ),
    ("telephone", "Who invented the telephone?", "The telephone was invented by", ["Bell"]),
    ("light bulb", "Who invented the light bulb?", "The light bulb was invented by", ["Edison"]),
    ("penicillin", "Who discovered penicillin?", "Penicillin was discovered by", ["Fleming"]),
    (
        "evolution",
        "Who proposed the theory of evolution by natural selection?",
        "The theory of evolution by natural selection was proposed by",
        ["Darwin"],
    ),
    (
        "gravity",
        "Who described the law of universal gravitation?",
        "The law of universal gravitation was described by",
        ["Newton"],
    ),
    (
        "Moon landing",
        "Who was the first person to walk on the Moon?",
        "The first person to walk on the Moon was",
        ["Armstrong"],
    ),
    (
        "Mahatma Gandhi",
        "Which country did Mahatma Gandhi lead to independence?",
        "Mahatma Gandhi led the independence movement of",
        ["India"],
    ),
    ("Taj Mahal", "In which country is the Taj Mahal?", "The Taj Mahal is in", ["India", "Agra"]),
    ("Eiffel Tower", "In which city is the Eiffel Tower?", "The Eiffel Tower is in", ["Paris"]),
    ("Colosseum", "In which city is the Colosseum?", "The Colosseum is in", ["Rome"]),
    (
        "Statue of Liberty",
        "In which city is the Statue of Liberty?",
        "The Statue of Liberty is in",
        ["New York"],
    ),
    ("Great Wall", "In which country is the Great Wall?", "The Great Wall is in", ["China"]),
    ("Nile", "On which continent is the Nile River?", "The Nile River is in", ["Africa", "Egypt"]),
    (
        "Amazon River",
        "On which continent is the Amazon River?",
        "The Amazon River is in",
        ["South America", "Brazil"],
    ),
    ("Sahara", "On which continent is the Sahara Desert?", "The Sahara Desert is in", ["Africa"]),
    (
        "Mars",
        "Which planet is known as the Red Planet?",
        "The planet known as the Red Planet is",
        ["Mars"],
    ),
    (
        "Saturn",
        "Which planet is famous for its rings?",
        "The planet famous for its rings is",
        ["Saturn"],
    ),
    (
        "Mercury",
        "Which planet is closest to the Sun?",
        "The planet closest to the Sun is",
        ["Mercury"],
    ),
    (
        "oxygen",
        "What is the chemical symbol for oxygen?",
        "The chemical symbol for oxygen is",
        ["O"],
    ),
    ("gold", "What is the chemical symbol for gold?", "The chemical symbol for gold is", ["Au"]),
    ("diamond", "What element are diamonds made of?", "Diamonds are made of", ["carbon"]),
    (
        "speed of light",
        "What travels faster, light or sound?",
        "Between light and sound, the faster one is",
        ["light"],
    ),
    (
        "heart",
        "Which organ pumps blood around the body?",
        "The organ that pumps blood around the body is the",
        ["heart"],
    ),
    ("bones", "How many bones are in the adult human body?", "The adult human body has", ["206"]),
    ("mammal", "Is a whale a fish or a mammal?", "A whale is a", ["mammal"]),
    ("World War II", "In which year did World War II end?", "World War II ended in", ["1945"]),
    ("World War I", "In which year did World War I begin?", "World War I began in", ["1914"]),
    (
        "Columbus",
        "In which year did Columbus first reach the Americas?",
        "Columbus first reached the Americas in",
        ["1492"],
    ),
    ("Berlin Wall", "In which year did the Berlin Wall fall?", "The Berlin Wall fell in", ["1989"]),
    (
        "Olympics",
        "How often are the Summer Olympic Games held?",
        "The Summer Olympic Games are held every",
        ["four", "4"],
    ),
    (
        "football",
        "How many players does a football team have on the field?",
        "A football team has this many players on the field:",
        ["11", "eleven"],
    ),
    (
        "Spanish",
        "What language is spoken in Mexico?",
        "The main language spoken in Mexico is",
        ["Spanish"],
    ),
    (
        "Portuguese",
        "What language is spoken in Brazil?",
        "The main language spoken in Brazil is",
        ["Portuguese"],
    ),
    ("yen", "What is the currency of Japan?", "The currency of Japan is the", ["yen"]),
    ("rupee", "What is the currency of India?", "The currency of India is the", ["rupee"]),
    (
        "Everest",
        "In which mountain range is Mount Everest?",
        "Mount Everest is in the",
        ["Himalaya"],
    ),
    (
        "Atlantic",
        "Which ocean lies between Europe and North America?",
        "The ocean between Europe and North America is the",
        ["Atlantic"],
    ),
]

SUBJECTS = [f[0] for f in FACTS]


def is_correct(answer: str, accepted: list[str]) -> bool:
    text = f" {answer.lower()} "
    for a in accepted:
        a = a.lower()
        if len(a) <= 2:  # short answers like "O" or "Au" must stand alone as a word
            if any(f"{p}{a}{q}" in text for p in " (\"'" for q in " .,)\"'"):
                return True
        elif a in text:
            return True
    return False


def run(model, tok, base: bool = False, searcher=None, rag: str = "tool") -> dict:
    """``rag``: "tool" (the model calls <search>, v1.3-v1.4) or "context" (the passage is
    looked up first and put in the system prompt, v1.5)."""
    import torch

    from babygpt.chat import reply
    from babygpt.data.identity import SYSTEM_PROMPT
    from babygpt.rag.context import retrieve, with_passage

    context = searcher is not None and rag == "context"
    from babygpt.inference.engine import Engine
    from babygpt.tokenizer.load import start_ids

    results = []
    for subject, question, prefix, accepted in FACTS:
        if base:
            ids = Engine(model).generate(
                start_ids(tok, prefix), max_new_tokens=12, temperature=0, repetition_penalty=1.0
            )
            answer = prefix + tok.decode(ids)
        else:
            with torch.no_grad():
                answer, _ = reply(
                    model,
                    tok,
                    [
                        {
                            "role": "system",
                            "content": with_passage(SYSTEM_PROMPT, retrieve(question, searcher))
                            if context
                            else SYSTEM_PROMPT,
                        },
                        {"role": "user", "content": question},
                    ],
                    240 if searcher and not context else 64,  # room for an inserted passage
                    temperature=0,
                    searcher=None if context else searcher,
                )
        results.append(
            {"subject": subject, "answer": answer, "correct": is_correct(answer, accepted)}
        )
    return {
        "accuracy": sum(r["correct"] for r in results) / len(results),
        "mode": "base" if base else (f"chat+search ({rag})" if searcher else "chat"),
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Factual knowledge test.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--base", action="store_true", help="sentence completion (base models)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--index", default=None, help="Wikipedia search index: answer with search")
    parser.add_argument("--rag", default="tool", choices=["tool", "context"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    searcher = None
    if args.index:
        from babygpt.rag.index import WikiSearch

        searcher = WikiSearch.load(args.index)
    report = run(
        model,
        tokenizer_from_meta(ckpt["tokenizer"]),
        base=args.base,
        searcher=searcher,
        rag=args.rag,
    )
    print(f"facts ({report['mode']}): {report['accuracy']:.0%} of {len(FACTS)} correct")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
