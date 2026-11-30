"""A local Wikipedia search engine for BabyGPT's search tool (retrieval-augmented generation).

Build it once (downloads Simple English Wikipedia, ~290 MB of text):
    python -m babygpt.rag.index --out indexes/simple_wiki

Articles are split into short passages ("Title: text", about 120 words) and indexed with
BM25, a classic keyword-ranking method: passages that share rare words with the query rank
highest. Everything runs offline; no external API.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

PASSAGE_WORDS = 120


def chunk_article(title: str, text: str, words: int = PASSAGE_WORDS) -> Iterator[str]:
    """Split an article into passages of about ``words`` words, each starting with its title."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    current: list[str] = []
    for para in paragraphs:
        for word in para.split():
            current.append(word)
            if len(current) >= words:
                yield f"{title}: {' '.join(current)}"
                current = []
    if len(current) >= 8:  # skip tiny leftovers
        yield f"{title}: {' '.join(current)}"


def _tokenize(texts: list[str]):
    import bm25s
    import Stemmer

    return bm25s.tokenize(
        texts, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False
    )


class WikiSearch:
    """Search passages by keywords. ``search("capital of Japan")`` -> best passages.

    Ranking: BM25 picks candidates; then, if the question names an article ("Who painted the
    Mona Lisa?"), that article's lead passage (its opening summary) wins, because summaries
    answer most simple questions. Leads are stored as ``leads.json`` next to the index.
    """

    CANDIDATES = 8

    def __init__(self, retriever, leads: dict[str, int] | None = None) -> None:
        self.retriever = retriever
        self.leads = leads if leads is not None else self._find_leads(retriever.corpus)

    @staticmethod
    def _text(item) -> str:
        return item if isinstance(item, str) else item["text"]

    @classmethod
    def _find_leads(cls, corpus) -> dict[str, int]:
        leads: dict[str, int] = {}
        for i in range(len(corpus)):
            leads.setdefault(cls._text(corpus[i]).split(":", 1)[0], i)
        return leads

    @classmethod
    def build(cls, passages: list[str]) -> WikiSearch:
        import bm25s

        retriever = bm25s.BM25()
        # Titles count extra: a passage from the "Japan" article should beat one that only
        # mentions Japan. The lead passage of each article (the summary) gets one more boost.
        texts, seen = [], set()
        for p in passages:
            title = p.split(":", 1)[0]
            boost = 3 if title not in seen else 2
            seen.add(title)
            texts.append(f"{(title + ' ') * boost}{p}")
        retriever.index(_tokenize(texts), show_progress=False)
        retriever.corpus = passages
        return cls(retriever)

    @classmethod
    def load(cls, path: str | Path) -> WikiSearch:
        import json

        import bm25s

        retriever = bm25s.BM25.load(str(path), load_corpus=True)
        leads_file = Path(path) / "leads.json"
        leads = json.loads(leads_file.read_text()) if leads_file.exists() else None
        return cls(retriever, leads)

    def save(self, path: str | Path) -> None:
        import json

        corpus = self.retriever.corpus
        self.retriever.save(str(path), corpus=[self._text(c) for c in corpus])
        (Path(path) / "leads.json").write_text(json.dumps(self.leads))

    def _rerank(self, query: str, hits: list[str]) -> list[str]:
        """Prefer the lead passage of the longest article title named in the query."""
        q = f" {re.sub(r'[^a-z0-9 ]', ' ', query.lower())} "
        named = [
            h.split(":", 1)[0]
            for h in hits
            if f" {re.sub(r'[^a-z0-9 ]', ' ', h.split(':', 1)[0].lower()).strip()} " in q
        ]
        if not named:
            return hits
        title = max(named, key=len)
        lead = self._text(self.retriever.corpus[self.leads[title]]) if title in self.leads else None
        if lead is None:
            return hits
        return [lead, *[h for h in hits if h != lead]]

    def _retrieve(self, queries: list[str], k: int) -> list[list[str]]:
        n = min(max(k, self.CANDIDATES), len(self.retriever.corpus))
        results, _ = self.retriever.retrieve(_tokenize(queries), k=n, show_progress=False)
        return [
            self._rerank(q, [self._text(r) for r in row])[:k]
            for q, row in zip(queries, results, strict=True)
        ]

    def search(self, query: str, k: int = 1) -> list[str]:
        if not query.strip():
            return []
        tokens = _tokenize([query])
        if not tokens.ids or not tokens.ids[0]:
            return []  # only stopwords
        return self._retrieve([query], k)[0]

    def search_many(self, queries: list[str], k: int = 1) -> list[list[str]]:
        return self._retrieve(queries, k)


def wikipedia_articles(name: str = "simple-wikipedia") -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    from babygpt.data.download_text import DATASETS

    repo, config, _ = DATASETS[name]
    for row in load_dataset(repo, config, split="train", streaming=True):
        yield row["title"], row["text"]


def passages_from(
    articles: Iterable[tuple[str, str]], max_articles: int | None = None
) -> list[str]:
    out: list[str] = []
    for i, (title, text) in enumerate(articles):
        if max_articles is not None and i >= max_articles:
            break
        out.extend(chunk_article(title, text))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Wikipedia search index.")
    parser.add_argument("--dataset", default="simple-wikipedia")
    parser.add_argument("--out", default="indexes/simple_wiki")
    parser.add_argument("--max-articles", type=int, default=None, help="for quick test builds")
    args = parser.parse_args(argv)
    passages = passages_from(wikipedia_articles(args.dataset), args.max_articles)
    print(f"{len(passages):,} passages, indexing ...", flush=True)
    WikiSearch.build(passages).save(args.out)
    print(f"saved search index -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
