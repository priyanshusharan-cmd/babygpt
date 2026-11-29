import json
import math

import numpy as np
import pytest
import torch

from babygpt.config import config_from_dict
from babygpt.data.download_text import write_jsonl
from babygpt.data.loader import get_batch, load_dataset
from babygpt.data.prepare_tokens import is_val, iter_docs, iter_text_docs, prepare
from babygpt.data.shards import ShardedTokens, ShardWriter, check_tokenizer
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import BOS
from babygpt.train.pretrain import train

STORIES = [
    f"Story {i}. Once upon a time a {animal} named {name} found a {thing} in the park."
    for i, (animal, name, thing) in enumerate(
        [
            ("cat", "Tom", "ball"),
            ("dog", "Max", "box"),
            ("bird", "Sue", "hat"),
            ("fox", "Ann", "key"),
        ]
        * 25
    )
]


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "bpe.json"
    BPETokenizer.train("\n\n".join(STORIES), vocab_size=256 + 64 + 4).save(path)
    return path


@pytest.fixture
def prepared(tmp_path, tokenizer_path):
    out = tmp_path / "data" / "stories"
    meta = prepare(STORIES, tokenizer_path, out, val_percent=20, shard_size=500, workers=1)
    return out, meta


def test_shard_roundtrip(tmp_path):
    writer = ShardWriter(tmp_path, "train", shard_size=10)
    writer.add(range(25))
    shards = writer.close()
    assert [s["tokens"] for s in shards] == [10, 10, 5]
    tokens = ShardedTokens([tmp_path / s["file"] for s in shards])
    assert len(tokens) == 25
    assert np.array_equal(tokens[0:25], np.arange(25))


def test_uint16_overflow_raises(tmp_path):
    writer = ShardWriter(tmp_path, "train", shard_size=10)
    with pytest.raises(ValueError, match="uint16"):
        writer.add([1, 2, 65_536])


def test_loader_crosses_shards(tmp_path):
    writer = ShardWriter(tmp_path, "train", shard_size=7)
    writer.add(range(30))
    tokens = ShardedTokens([tmp_path / s["file"] for s in writer.close()])
    assert np.array_equal(tokens[5:16], np.arange(5, 16))  # spans shards 0, 1 and 2
    x, y = get_batch(tokens, batch_size=8, block_size=12)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)  # data is 0..29, so shard joins are seamless


def test_bos_between_documents(prepared, tokenizer_path):
    out, meta = prepared
    bos = BPETokenizer.load(tokenizer_path).special_tokens[BOS]
    train, val, _ = load_dataset(out)
    for split in (train, val):
        ids = split[0 : len(split)]
        assert ids[0] == bos
    assert (train[0 : len(train)] == bos).sum() + (val[0 : len(val)] == bos).sum() == len(STORIES)


def test_train_val_disjoint(prepared, tokenizer_path):
    out, meta = prepared
    tok = BPETokenizer.load(tokenizer_path)
    train, val, _ = load_dataset(out)

    def docs(split):
        text = tok.decode(split[0 : len(split)].tolist())
        return {d for d in text.split(BOS) if d}

    train_docs, val_docs = docs(train), docs(val)
    assert train_docs and val_docs
    assert not train_docs & val_docs
    assert train_docs | val_docs == set(STORIES)


def test_split_is_deterministic():
    assert [is_val(s, 20) for s in STORIES] == [is_val(s, 20) for s in STORIES]


def test_tokenizer_hash_check(prepared, tmp_path):
    _, meta = prepared
    check_tokenizer(meta, meta["fingerprint"])  # same tokenizer: fine
    other = BPETokenizer.train("completely different text " * 20, vocab_size=256 + 10 + 4)
    with pytest.raises(ValueError, match="Re-run the prepare step"):
        check_tokenizer(meta, other.fingerprint())


def test_workers_give_identical_shards(tmp_path, tokenizer_path):
    a = prepare(STORIES, tokenizer_path, tmp_path / "a", val_percent=20, workers=1)
    b = prepare(STORIES, tokenizer_path, tmp_path / "b", val_percent=20, workers=2)
    assert a["shards"] == b["shards"]
    for s in a["shards"]["train"]:
        assert (tmp_path / "a" / s["file"]).read_bytes() == (
            tmp_path / "b" / s["file"]
        ).read_bytes()


def test_iter_text_docs(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("first doc\nline two\n\n\nsecond doc\n\nthird")
    assert list(iter_text_docs(path)) == ["first doc\nline two", "second doc", "third"]


def test_train_on_sharded_dataset(prepared):
    out, meta = prepared
    cfg = config_from_dict(
        {
            "model": {
                "vocab_size": meta["vocab_size"],
                "block_size": 16,
                "n_layer": 2,
                "n_head": 2,
                "d_model": 32,
            },
            "train": {
                "dataset": "stories",
                "out_dir": str(out.parent / "run"),
                "batch_size": 4,
                "max_steps": 10,
                "warmup_steps": 2,
                "eval_interval": 5,
                "eval_steps": 2,
                "log_interval": 5,
                "device": "cpu",
                "dtype": "float32",
            },
        }
    )
    result = train(cfg, data_dir=out.parent, log=lambda _: None)
    assert math.isfinite(result["val_loss"])
    assert "===== step 10" in (out.parent / "run" / "samples.txt").read_text()
    assert json.loads((out / "meta.json").read_text())["tokenizer"] == "bpe"


def test_iter_docs_reads_jsonl_with_paragraphs(tmp_path):
    path = tmp_path / "docs.jsonl"
    write_jsonl(["Para one.\n\nPara two.", "Second story."], path, max_bytes=10_000)
    assert list(iter_docs(path)) == ["Para one.\n\nPara two.", "Second story."]
