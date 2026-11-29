"""Blend several document streams into one, in fixed proportions.

    mix_by_chars([(wiki_docs, 0.5), (fineweb_docs, 0.4), (simple_docs, 0.1)])

Proportions are by amount of text, not by number of documents: a Wikipedia article and a
web page can differ a lot in length. Each next document comes from the source that is
furthest behind its target share, so the blend is even all the way through, not just on
average. Characters stand in for tokens (they track closely for the same tokenizer).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass
class Source:
    name: str
    weight: float  # share of the blend's text, normalised to sum to 1
    epochs: int = 1  # read the whole source this many times (for small, high-value sets)


def parse_mix(spec: str) -> list[Source]:
    """'wikipedia:0.5,simple-wikipedia*2:0.1,fineweb-edu:0.4' -> Sources.

    ``*N`` reads that dataset N times. A name without a weight gets weight 1. Weights are
    normalised to sum to 1.
    """
    parts = []
    for item in spec.split(","):
        name, _, weight = item.strip().partition(":")
        name, _, epochs = name.partition("*")
        parts.append(Source(name, float(weight) if weight else 1.0, int(epochs or 1)))
    if not parts or any(p.weight <= 0 or p.epochs < 1 for p in parts):
        raise ValueError(f"bad dataset mix {spec!r}: weights and epochs must be positive")
    total = sum(p.weight for p in parts)
    return [Source(p.name, p.weight / total, p.epochs) for p in parts]


def mix_by_chars(sources: list[tuple[Iterable[str], float]]) -> Iterator[str]:
    """Yield documents so each source's share of characters tracks its weight.

    When a source runs out, the others continue in their relative proportions.
    """
    live = [[iter(docs), weight, 0] for docs, weight in sources if weight > 0]
    total = 0
    while live:
        # The source with the biggest deficit: (target share of all text so far) - its text.
        src = max(live, key=lambda s: s[1] * (total + 1) / sum(x[1] for x in live) - s[2])
        try:
            doc = next(src[0])
        except StopIteration:
            live.remove(src)
            continue
        src[2] += len(doc)
        total += len(doc)
        yield doc
