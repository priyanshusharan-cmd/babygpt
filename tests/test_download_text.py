from babygpt.data.download_text import read_jsonl, write_jsonl


def test_write_jsonl_stops_at_limit(tmp_path):
    docs = (f"story number {i}" for i in range(1000))
    written, n_docs = write_jsonl(docs, tmp_path / "out.jsonl", max_bytes=100)
    assert 100 <= written < 120  # stops right after crossing the limit
    assert n_docs < 1000


def test_documents_with_blank_lines_survive(tmp_path):
    out = tmp_path / "out.jsonl"
    docs = ["Para one.\n\nPara two.", "", "   ", "Second story."]
    _, n_docs = write_jsonl(docs, out, max_bytes=10_000)
    assert n_docs == 2
    assert list(read_jsonl(out)) == ["Para one.\n\nPara two.", "Second story."]
