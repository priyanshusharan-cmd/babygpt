import pytest

from babygpt.data.mix import mix_by_chars, parse_mix


def test_parse_mix_normalises():
    a, b = parse_mix("a:3,b*2:1")
    assert (a.name, a.weight, a.epochs) == ("a", 0.75, 1)
    assert (b.name, b.weight, b.epochs) == ("b", 0.25, 2)
    assert parse_mix("fineweb-edu")[0].weight == 1.0
    with pytest.raises(ValueError):
        parse_mix("a:0")


def test_mix_tracks_character_shares():
    long_docs = ("L" * 100 for _ in range(1000))  # few long documents
    short_docs = ("s" * 10 for _ in range(10_000))  # many short ones
    out = list(mix_by_chars([(long_docs, 0.5), (short_docs, 0.5)]))
    first = out[:200]
    chars_long = sum(len(d) for d in first if d[0] == "L")
    chars_short = sum(len(d) for d in first if d[0] == "s")
    assert abs(chars_long - chars_short) <= 100  # even by text, not by document count
    assert sum(d[0] == "L" for d in out) == 1000 and sum(d[0] == "s" for d in out) == 10_000


def test_mix_continues_when_a_source_runs_out():
    out = list(mix_by_chars([(iter(["a"] * 3), 0.5), (iter(["b"] * 10), 0.5)]))
    assert out.count("a") == 3 and out.count("b") == 10
