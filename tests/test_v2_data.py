"""v2 data: the digit-split tokenizer, --part slices, and combining dataset parts."""

import json

import numpy as np
import pytest

from babygpt.data import download_text, prepare_tokens
from babygpt.data.combine import combine
from babygpt.data.loader import get_batch, load_dataset
from babygpt.data.shards import ShardWriter, write_meta
from babygpt.tokenizer.bpe import DIGIT_SPLIT_PATTERN, BPETokenizer

TEXT = "In 1773 the sum 859 + 914 = 1773 was checked twice. " * 40


def test_digit_split_tokenizer_gives_one_token_per_digit():
    tok = BPETokenizer.train(TEXT, vocab_size=256 + 60 + 4, pattern=DIGIT_SPLIT_PATTERN)
    ids = tok.encode("12345")
    assert len(ids) == 5 and tok.decode(ids) == "12345"
    assert tok.decode(tok.encode(TEXT)) == TEXT
    assert all(
        len(tok.token_bytes(i).strip(b" ")) <= 1 or not tok.token_bytes(i).isdigit()
        for i in range(256, 256 + len(tok.merges))
    )  # fmt: skip  no multi-digit tokens


def test_real_v2_tokenizer_splits_digits():
    tok = BPETokenizer.load("tokenizers/bpe32k-v2.json")
    assert tok.vocab_size == 32768 and tok.pattern == DIGIT_SPLIT_PATTERN
    assert len(tok.encode("2026")) == 4


def make_part(root, name, fingerprint, n_train, n_val):
    d = root / name
    for split, n in (("train", n_train), ("val", n_val)):
        w = ShardWriter(d, split, shard_size=300)
        w.add(np.arange(n) % 50)
        shards = w.close()
        if split == "train":
            train = shards
    write_meta(d, {"tokenizer": "bpe", "vocab_size": 64, "fingerprint": fingerprint,
                   "documents": 3, "total_tokens": n_train + n_val,
                   "shards": {"train": train, "val": shards}})  # fmt: skip
    return d


def test_combine_parts_into_one_dataset(tmp_path):
    a = make_part(tmp_path, "part1", "abc", 700, 100)
    b = make_part(tmp_path, "part2", "abc", 500, 80)
    meta = combine([a, b], tmp_path / "data" / "v2_main")
    assert meta["documents"] == 6 and len(meta["shards"]["train"]) == 3 + 2
    train, val, _ = load_dataset(tmp_path / "data" / "v2_main")
    assert len(train) == 1200 and len(val) == 180
    x, y = get_batch(train, 4, 16)
    assert x.shape == (4, 16) and bool((y[:, :-1] == x[:, 1:]).all())


def test_combine_refuses_different_tokenizers(tmp_path):
    a = make_part(tmp_path, "part1", "abc", 400, 50)
    b = make_part(tmp_path, "part2", "xyz", 400, 50)
    with pytest.raises(ValueError, match="can't be combined"):
        combine([a, b], tmp_path / "out")


def test_part_option_reaches_every_stream(tmp_path, monkeypatch):
    calls = []

    def fake_stream(name, min_chars=0, part=None):
        calls.append((name, part))
        return (f"{name} doc {i} " + "x" * 50 for i in range(10))

    monkeypatch.setattr(download_text, "stream_docs", fake_stream)
    tok = tmp_path / "tok.json"
    BPETokenizer.train("doc x " * 50, vocab_size=256 + 10 + 4).save(tok)
    prepare_tokens.main(
        ["--dataset", "dclm:0.5,finemath-3plus:0.5", "--part", "2/3", "--tokenizer", str(tok),
         "--out", str(tmp_path / "out"), "--workers", "1"]
    )  # fmt: skip
    assert sorted(calls) == [("dclm", (1, 3)), ("finemath-3plus", (1, 3))]
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["documents"] == 20


def test_bad_part_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        prepare_tokens.main(
            ["--dataset", "dclm", "--part", "4/3", "--tokenizer", "t.json", "--out", "o"]
        )
