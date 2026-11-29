from babygpt.data.factual_qa import conversations, keep
from babygpt.eval.facts import FACTS, is_correct


def test_is_correct_matches_whole_short_answers():
    assert is_correct("The capital of Japan is Tokyo.", ["Tokyo"])
    assert is_correct("It is Au.", ["Au"])
    assert not is_correct("Gold is shiny and valuable.", ["Au"])  # 'au' inside a word
    assert not is_correct("Kyoto", ["Tokyo"])


def test_facts_are_well_formed_and_unique():
    subjects = [f[0] for f in FACTS]
    assert len(FACTS) >= 50 and len(set(subjects)) == len(subjects)
    assert all(q.endswith("?") and answers for _, q, _, answers in FACTS)


def test_qa_drops_test_subjects_and_long_answers():
    assert not keep("Who wrote Hamlet and when?", "Shakespeare")  # a test subject
    assert not keep("Name every country in Europe", "x" * 100)
    assert keep("Who wrote The Hobbit?", "J. R. R. Tolkien")
    (chat,) = list(conversations(iter([("who wrote the hobbit", "J. R. R. Tolkien")])))
    assert chat[0]["content"] == "Who wrote the hobbit?"
    assert chat[1]["content"] == "J. R. R. Tolkien."


def test_identity_data_never_teaches_test_facts():
    from babygpt.data import identity

    taught = " ".join(m["content"] for c in identity.iter_conversations(3000, 1) for m in c)
    for subject in ["Japan", "Kenya", "Peru", "Hungary", "Finland", "Denmark", "Chile", "Cuba"]:
        assert f"capital of {subject}" not in taught


def test_identity_data_never_contains_chat_test_prompts():
    from babygpt.data import identity
    from babygpt.eval.chat_suite import load_prompts

    prompts = {
        (p.get("prompt") or p["messages"][-1]["content"]).lower().rstrip("?.!")
        for p in load_prompts()
    }
    taught = {
        m["content"].lower().rstrip("?.!")
        for c in identity.iter_conversations(20000, 1)
        for m in c
        if m["role"] == "user"
    }
    assert not prompts & taught
