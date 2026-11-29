"""Run prepare_tokens' real command line with every blend option (streaming faked)."""

import json

import pytest

from babygpt.data import download_text, prepare_tokens
from babygpt.tokenizer.bpe import BPETokenizer


@pytest.fixture
def bpe_tokenizer_path(tmp_path):
    path = tmp_path / "tok.json"
    BPETokenizer.train("Article web page Simple " * 50, vocab_size=256 + 20 + 4).save(path)
    return path


def test_blend_cli_uses_every_option(tmp_path, monkeypatch, bpe_tokenizer_path):
    calls = []

    def fake_stream(name, min_chars=0):
        calls.append((name, min_chars))
        docs = {
            "wikipedia": ["stub"] + [f"Article {i} " + "w" * 300 for i in range(40)],
            "fineweb-edu": [f"web page {i} " + "f" * 200 for i in range(60)],
            "simple-wikipedia": [f"Simple {i} " + "s" * 100 for i in range(5)],
        }[name]
        return (d for d in docs if len(d) >= min_chars)

    monkeypatch.setattr(download_text, "stream_docs", fake_stream)
    out = tmp_path / "mix"
    prepare_tokens.main(
        [
            "--dataset", "wikipedia:0.6,fineweb-edu:0.3,simple-wikipedia*2:0.1",
            "--skip", "fineweb-edu=10",
            "--min-chars", "wikipedia=100",
            "--max-tokens", "1e9",
            "--tokenizer", str(bpe_tokenizer_path),
            "--out", str(out),
            "--workers", "1",
        ]
    )  # fmt: skip
    meta = json.loads((out / "meta.json").read_text())
    assert meta["documents"] == 40 + 50 + 2 * 5  # stub dropped, 10 skipped, simple read twice
    assert ("wikipedia", 100) in calls and ("fineweb-edu", 0) in calls
    assert calls.count(("simple-wikipedia", 0)) == 2
