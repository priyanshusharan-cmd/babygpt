from babygpt.chat import NoSearch, load_searcher
from babygpt.inference.tools import NOT_FOUND, search_call


def test_missing_index_finds_nothing(tmp_path):
    searcher = load_searcher(str(tmp_path / "no-index-here"))
    assert isinstance(searcher, NoSearch)
    block = search_call("<search>capital of Japan</search>", searcher)
    assert block == f"<context>{NOT_FOUND}</context>"


def test_no_index_path_given():
    assert isinstance(load_searcher(None), NoSearch)


class _CharTok:
    """Tokenizer stand-in: one id per character."""

    def decode(self, ids):
        return "".join(map(chr, ids))

    def encode_ordinary(self, text):
        return [ord(c) for c in text]


def _run(text, searcher=None):
    from babygpt.inference.tools import tool_hook

    tok = _CharTok()
    return tok.decode(tool_hook(tok, searcher)(tok.encode_ordinary(text)))


def test_calc_answered_after_merged_angle_brackets():
    assert _run("<calc>23+48</calc>") == "<result>71</result>"
    assert _run("<calc>23+48</calc><") == "result>71</result>"


def test_search_answered_after_merged_angle_brackets():
    assert _run("<search>Japan</search><", NoSearch()) == f"context>{NOT_FOUND}</context>"
    assert _run("plain text<") == ""
