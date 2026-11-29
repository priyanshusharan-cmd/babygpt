import numpy as np
import pytest

from babygpt.data.prepare_shakespeare import build_splits
from babygpt.tokenizer.char import CharTokenizer

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n"


def test_char_roundtrip():
    tok = CharTokenizer.fit(TEXT)
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_vocab_is_sorted_and_unique():
    tok = CharTokenizer.fit("banana")
    assert tok.chars == ["a", "b", "n"]
    assert tok.encode("nab") == [2, 0, 1]


def test_unknown_character_raises():
    tok = CharTokenizer.fit("abc")
    with pytest.raises(ValueError, match="'z'"):
        tok.encode("abz")


def test_save_and_load_dict():
    tok = CharTokenizer.fit(TEXT)
    again = CharTokenizer.from_dict(tok.to_dict())
    assert again.encode(TEXT) == tok.encode(TEXT)


def test_build_splits_is_90_10_and_roundtrips():
    text = TEXT * 50
    tok, train_ids, val_ids = build_splits(text)
    assert train_ids.dtype == np.uint16
    assert len(train_ids) == int(len(text) * 0.9)
    assert len(train_ids) + len(val_ids) == len(text)
    assert tok.decode(train_ids.tolist()) + tok.decode(val_ids.tolist()) == text
