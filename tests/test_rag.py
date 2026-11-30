import json

import pytest

from babygpt.inference.tools import (
    CONTEXT_WORDS,
    NOT_FOUND,
    context_block,
    search_call,
    tool_hook,
)
from babygpt.rag.index import WikiSearch, chunk_article

pytest.importorskip("bm25s")

PASSAGES = [
    "Tokyo: Tokyo is the capital of Japan and its largest city.",
    "Paris: Paris is the capital of France, on the river Seine.",
    "Cats: Cats are small furry animals that people keep as pets.",
]


class FakeSearch:
    def __init__(self, passage):
        self.passage, self.queries = passage, []

    def search(self, query, k=1):
        self.queries.append(query)
        return [self.passage] if self.passage else []

    def search_many(self, queries, k=1):
        return [self.search(q, k) for q in queries]


def test_chunk_article_titles_and_sizes():
    chunks = list(chunk_article("Moon", " ".join(["word"] * 300), words=120))
    assert len(chunks) == 3 and all(c.startswith("Moon: ") for c in chunks)
    assert list(chunk_article("Tiny", "too short")) == []  # tiny leftovers are skipped


def test_search_finds_the_right_passage_and_round_trips(tmp_path):
    index = WikiSearch.build(PASSAGES)
    assert index.search("What is the capital of Japan?")[0].startswith("Tokyo")
    index.save(tmp_path / "idx")
    loaded = WikiSearch.load(tmp_path / "idx")
    assert loaded.search("pet animals")[0].startswith("Cats")
    assert loaded.search("the of and") == []  # only stopwords
    assert [r[0][:5] for r in loaded.search_many(["France capital", "Japan"])] == ["Paris", "Tokyo"]


def test_search_call_inserts_a_trimmed_passage():
    long = "Topic: " + " ".join(["w"] * 500)
    out = search_call("Let me check. <search>topic</search>", FakeSearch(long))
    assert out.startswith("<context>Topic:") and out.endswith("...</context>")
    assert len(out.split()) <= CONTEXT_WORDS + 2
    assert search_call("<search>x</search>", FakeSearch(None)) == context_block(None)
    assert NOT_FOUND in context_block(None)
    assert search_call("<search>x</search>", None) is None  # no searcher: no tool
    assert search_call("no call here", FakeSearch("a")) is None


def test_tool_hook_runs_search_through_the_tokenizer():
    from babygpt.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.train("search context Tokyo capital Japan " * 40, vocab_size=256 + 30 + 4)
    fake = FakeSearch("Tokyo: Tokyo is the capital of Japan.")
    hook = tool_hook(tok, fake)
    inserted = hook(tok.encode_ordinary("<search>capital of Japan</search>"))
    assert tok.decode(inserted) == "<context>Tokyo: Tokyo is the capital of Japan.</context>"
    assert fake.queries == ["capital of Japan"]
    assert hook(tok.encode_ordinary("just text")) == []


def test_trivia_conversations_known_search_and_not_found(tmp_path):
    from babygpt.data.search_qa import in_passage, trivia_conversations

    rows = [
        {"question": "Who wrote Hamlet?", "answer": "Shakespeare.", "known": True},
        {"question": "Capital of Japan?", "answer": "Tokyo.", "known": False},
        {"question": "Capital of Mars?", "answer": "Olympus.", "known": False},
    ]
    path = tmp_path / "known.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    fake = FakeSearch("Tokyo: Tokyo is the capital of Japan.")
    convs = list(trivia_conversations(path, fake, seed=0, not_found_rate=1.0))
    replies = [c[1]["content"] for c in convs]
    assert "<search>" not in replies[0] and "Shakespeare" in replies[0]  # known: answer directly
    assert replies[1].startswith("<search>Capital of Japan?</search><context>Tokyo")
    assert replies[1].endswith(("Tokyo.", "Tokyo."))
    assert "not sure" in replies[2] or "rather not guess" in replies[2]  # not in the passage
    assert in_passage("Tokyo", "Tokyo: x") and not in_passage("Kyoto", "Tokyo: x")


def test_knows_matches_greedy_decoding(tiny_model):
    """'Known' means greedy decoding would produce the answer exactly."""
    from babygpt.data.known_qa import knows
    from babygpt.inference.engine import Engine

    class Tok:  # maps characters to ids 1..60; id 0 is <|bos|>
        special_tokens = {"<|bos|>": 0}

        def encode_ordinary(self, text):  # spaces are dropped, so " " + answer == answer
            return [1 + (ord(c) % 60) for c in text if c != " "]

    tok = Tok()
    prompt = [0, *tok.encode_ordinary("Question: Who?\nAnswer:")]
    greedy = Engine(tiny_model).generate(prompt, max_new_tokens=3, temperature=0)

    def as_answer(ids):  # an answer string whose " " + text encodes to these ids
        return "".join(chr(next(c for c in range(33, 200) if 1 + c % 60 == i)) for i in ids)

    right = as_answer(greedy)
    wrong = as_answer([greedy[0] % 60 + 1, *greedy[1:]])  # first token changed
    assert knows(tiny_model, tok, [("Who?", right), ("Who?", wrong)]) == [True, False]


def test_search_prefers_the_named_articles_lead_passage(tmp_path):
    passages = [
        "Mona Lisa: The Mona Lisa is a portrait painted by Leonardo da Vinci.",
        "Mona Lisa: It hangs in the Louvre. Other articles about painting and painters.",
        "Painting: Painting is putting paint on a surface. Painters painted the Mona Lisa.",
    ]
    index = WikiSearch.build(passages)
    assert index.search("Who painted the Mona Lisa?")[0] == passages[0]
    index.save(tmp_path / "idx")
    assert (tmp_path / "idx" / "leads.json").exists()
    assert WikiSearch.load(tmp_path / "idx").search("Mona Lisa painter")[0] == passages[0]


def test_simple_questions_from_article_leads():
    import random

    from babygpt.data.simple_qa import conversation, lead_answer, usable_title

    text = "Photosynthesis (/foʊtə/) is how plants make food. They use light. More text here."
    assert lead_answer(text) == "Photosynthesis is how plants make food. They use light."
    assert lead_answer("Mercury may refer to many things in different areas of life.") is None
    assert not usable_title("1999") and not usable_title("List of rivers")
    assert not usable_title("Hamlet")  # a facts-test subject
    chat = conversation(random.Random(1), "Photosynthesis", text)
    assert "Photosynthesis" in chat[0]["content"]
    assert chat[1]["content"].endswith("They use light.")
