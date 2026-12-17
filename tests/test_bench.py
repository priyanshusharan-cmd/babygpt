import csv
import json
import re

import pytest
import torch

from babygpt.config import ModelConfig
from babygpt.eval import bench
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer

TEXT = "the cat sat on the mat. "


def tiny(tok):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=2, d_model=32)
    return GPT(cfg).eval()


def test_arithmetic_problems_are_right_and_repeatable():
    probs = bench.arithmetic_problems(30)
    assert probs == bench.arithmetic_problems(30)
    for prompt, answer in probs:
        a, op, b = re.search(r"What is (\d+) (.) (\d+)\?", prompt).groups()
        assert answer == {"+": int(a) + int(b), "-": int(a) - int(b), "*": int(a) * int(b)}[op]
        assert answer >= 0
    assert {re.search(r"\d+ (.) \d+", p).group(1) for p, _ in probs} == {"+", "-", "*"}


def test_cached_task_is_read_and_limited(tmp_path):
    rows = [{"ctx": "Question: q?\nAnswer:", "endings": ["a", "b"], "label": 1}] * 5
    (tmp_path / "arc_easy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert bench.load_task("arc_easy", tmp_path, limit=3) == rows[:3]


def test_empty_download_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.LOADERS, "sciq", lambda: [])
    with pytest.raises(ValueError, match="no questions"):
        bench.load_task("sciq", tmp_path, None)
    assert not (tmp_path / "sciq.jsonl").exists()


def test_task_that_cannot_load_is_skipped(tmp_path, monkeypatch):
    def broken():
        raise ConnectionError("no internet")

    monkeypatch.setitem(bench.LOADERS, "sciq", broken)
    monkeypatch.setattr(bench, "RETRY_WAIT", 0.0)
    tok = BPETokenizer.train(TEXT * 20, vocab_size=256 + 20 + 4)
    rows = [{"ctx": "the cat sat on the", "endings": ["dog", "mat."], "label": 1}]
    (tmp_path / "arc_easy.jsonl").write_text(json.dumps(rows[0]) + "\n")
    logs = []
    res = bench.evaluate(tiny(tok), tok, ["sciq", "arc_easy", "arithmetic"], tmp_path, 3,
                         log=logs.append)  # fmt: skip
    assert "sciq" not in res and any("sciq" in line and "skipped" in line for line in logs)
    assert res["arc_easy"]["examples"] == 1 and 0 <= res["arc_easy"]["accuracy"] <= 1
    assert res["arithmetic"]["examples"] == 3


def test_history_has_one_row_per_checkpoint(tmp_path):
    path = tmp_path / "bench.csv"
    bench.append_history(path, 100, 3.1, {"hellaswag": {"accuracy": 0.3}})
    bench.append_history(path, 200, None, {"arithmetic": {"accuracy": 0.1}})
    rows = list(csv.DictReader(path.open()))
    assert [r["step"] for r in rows] == ["100", "200"]
    assert rows[0]["hellaswag"] == "0.3" and rows[0]["arithmetic"] == ""
    assert rows[1]["val_loss"] == "" and rows[1]["arithmetic"] == "0.1"


def test_flaky_download_is_retried(tmp_path, monkeypatch):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("server disconnected")
        return [{"ctx": "q", "endings": ["a", "b"], "label": 0}]

    monkeypatch.setitem(bench.LOADERS, "sciq", flaky)
    monkeypatch.setattr(bench, "RETRY_WAIT", 0.0)
    assert bench._retry(lambda: bench.load_task("sciq", tmp_path, None))[0]["ctx"] == "q"
    assert len(calls) == 3 and (tmp_path / "sciq.jsonl").exists()
