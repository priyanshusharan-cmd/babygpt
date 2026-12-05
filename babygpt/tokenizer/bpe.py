"""Byte-level BPE tokenizer, written from scratch.

How it works:
1. Text is split into chunks with a regex (words, numbers, punctuation, spaces), so
   merges never cross a word boundary.
2. Every chunk starts as its UTF-8 bytes, ids 0-255. Any text can be encoded, so there
   is never an "unknown token".
3. Training repeatedly finds the most frequent adjacent pair of ids and merges it into
   a new id (256, 257, ...) until the vocabulary is full.
4. Encoding replays those merges in the order they were learned.

Ties are broken by the smaller pair, so training is fully deterministic.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import regex

from babygpt.tokenizer.special import SPECIAL_TOKENS

# The split pattern GPT-4's tokenizer uses: contractions, words with an optional leading
# space or symbol, numbers of up to 3 digits, punctuation runs, newlines and spaces.
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)
# v2: the same, except every digit is its own token ("859" -> 8, 5, 9), as in Llama 2,
# Mistral and SmolLM. Carries and place value then line up with tokens.
DIGIT_SPLIT_PATTERN = GPT4_SPLIT_PATTERN.replace(r"\p{N}{1,3}", r"\p{N}")
assert DIGIT_SPLIT_PATTERN != GPT4_SPLIT_PATTERN

Pair = tuple[int, int]


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ids, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def learn_merges(chunk_counts: Counter[bytes], num_merges: int) -> list[Pair]:
    """Learn up to ``num_merges`` merges from chunks and how often each chunk occurs.

    Each distinct chunk is processed once and weighted by its count, and after a merge
    only the chunks that contain the merged pair are updated. That makes training
    thousands of times faster than re-scanning the whole text for every merge.
    """
    words = [list(chunk) for chunk in chunk_counts]
    counts = list(chunk_counts.values())
    pair_counts: Counter[Pair] = Counter()
    where: defaultdict[Pair, set[int]] = defaultdict(set)  # pair -> chunks containing it
    for wi, (w, c) in enumerate(zip(words, counts, strict=True)):
        for p in zip(w, w[1:], strict=False):
            pair_counts[p] += c
            where[p].add(wi)

    # Max-heap of (-count, pair). Entries go stale as counts change; a popped entry is
    # only used if its count still matches. Ties pop the smaller pair first.
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []
    for i in range(num_merges):
        best = None
        while heap:
            neg_count, p = heapq.heappop(heap)
            if -neg_count > 0 and pair_counts.get(p) == -neg_count:
                best = p
                break
        if best is None:
            break  # nothing left to merge: every chunk is a single token
        new_id = 256 + i
        merges.append(best)
        changed: set[Pair] = set()
        for wi in list(where[best]):
            old, c = words[wi], counts[wi]
            new = merge(old, best, new_id)
            words[wi] = new
            old_pairs = list(zip(old, old[1:], strict=False))
            new_pairs = list(zip(new, new[1:], strict=False))
            for p in old_pairs:
                pair_counts[p] -= c
            for p in new_pairs:
                pair_counts[p] += c
            for p in set(old_pairs) - set(new_pairs):
                where[p].discard(wi)
            for p in new_pairs:
                where[p].add(wi)
            changed.update(old_pairs)
            changed.update(new_pairs)
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
        del where[best]
    return merges


class BPETokenizer:
    def __init__(
        self,
        merges: Iterable[Pair],
        special_tokens: list[str] | None = None,
        pattern: str = GPT4_SPLIT_PATTERN,
    ) -> None:
        self.merges: list[Pair] = [tuple(p) for p in merges]
        self.ranks: dict[Pair, int] = {p: 256 + i for i, p in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for p, idx in self.ranks.items():
            self.vocab[idx] = self.vocab[p[0]] + self.vocab[p[1]]
        self.pattern = pattern
        self._split = regex.compile(pattern)
        specials = SPECIAL_TOKENS if special_tokens is None else special_tokens
        first = 256 + len(self.merges)
        self.special_tokens: dict[str, int] = {t: first + j for j, t in enumerate(specials)}
        self.special_by_id: dict[int, str] = {i: t for t, i in self.special_tokens.items()}
        self._cache: dict[str, list[int]] = {}

    # ----- training -----
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
        pattern: str = GPT4_SPLIT_PATTERN,
    ) -> BPETokenizer:
        """Learn merges until 256 bytes + merges + special tokens = ``vocab_size``.

        Stops early (with a smaller vocabulary) if the text runs out of pairs to merge.
        """
        specials = SPECIAL_TOKENS if special_tokens is None else special_tokens
        num_merges = vocab_size - 256 - len(specials)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(specials)}")
        chunk_counts = Counter(m.group().encode("utf-8") for m in regex.finditer(pattern, text))
        return cls(learn_merges(chunk_counts, num_merges), specials, pattern)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    # ----- encoding -----
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this chunk.
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.ranks.get(p, 1 << 62))
            if pair not in self.ranks:
                break
            ids = merge(ids, pair, self.ranks[pair])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as ordinary text."""
        ids: list[int] = []
        for m in self._split.finditer(text):
            ids.extend(self._encode_chunk(m.group()))
        return ids

    def encode(
        self, text: str, allowed_special: Literal["none", "all"] | set[str] = "none"
    ) -> list[int]:
        """Encode text. Special tokens only become special ids when explicitly allowed.

        The default ("none") means a user who types "<|assistant|>" gets plain text, not
        the control token, so they can't fake a chat turn.
        """
        if allowed_special == "none":
            return self.encode_ordinary(text)
        allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
        unknown = allowed - set(self.special_tokens)
        if unknown:
            raise ValueError(f"unknown special tokens: {sorted(unknown)}")
        if not allowed:
            return self.encode_ordinary(text)
        splitter = "(" + "|".join(regex.escape(t) for t in sorted(allowed)) + ")"
        ids: list[int] = []
        for part in regex.split(splitter, text):
            if part in allowed:
                ids.append(self.special_tokens[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self.special_by_id:
                parts.append(self.special_by_id[i].encode("utf-8"))
            else:
                raise ValueError(f"token id {i} is not in the vocabulary")
        # A token can end mid-character (e.g. half an emoji); show those bytes as "�".
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_bytes(self, i: int) -> bytes:
        return self.vocab[i]

    # ----- saving -----
    def to_dict(self) -> dict:
        return {
            "type": "bpe",
            "version": 1,
            "pattern": self.pattern,
            "merges": [list(p) for p in self.merges],
            "special_tokens": self.special_tokens,
        }

    def fingerprint(self) -> str:
        """Short hash of the tokenizer, stored with datasets to catch mismatches."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_dict(cls, data: dict) -> BPETokenizer:
        if data.get("type") != "bpe":
            raise ValueError("not a BPE tokenizer")
        specials = sorted(data["special_tokens"], key=data["special_tokens"].get)
        tok = cls([tuple(p) for p in data["merges"]], specials, data["pattern"])
        if tok.special_tokens != data["special_tokens"]:
            raise ValueError("inconsistent special token ids")
        return tok

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        try:
            return cls.from_dict(json.loads(Path(path).read_text()))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
