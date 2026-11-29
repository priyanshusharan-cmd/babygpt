import json

import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from babygpt.config import ModelConfig  # noqa: E402
from babygpt.model.gpt import GPT  # noqa: E402
from babygpt.tokenizer.bpe import BPETokenizer  # noqa: E402
from server.app import create_app  # noqa: E402

CORPUS = "Hello there! How are you today? I am fine, thank you very much. " * 30


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(CORPUS, vocab_size=256 + 60 + 4)


@pytest.fixture
def client(tok):
    torch.manual_seed(0)
    model = GPT(
        ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, d_model=32)
    )
    return TestClient(create_app(model.eval(), tok, rate_limit=5))


def events(response) -> list:
    out = []
    for block in response.text.strip().split("\n\n"):
        assert block.startswith("data: "), block
        data = block[len("data: ") :]
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


def chat(client, **body):
    return client.post("/api/chat", json={"max_tokens": 8, "temperature": 0.8, **body})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["params"] > 0


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "BabyGPT" in r.text


def test_chat_streams(client):
    r = chat(client, message="Hello!")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    assert ev[-1] == "[DONE]"
    assert ev[-2]["type"] == "done"
    tokens = [e for e in ev if isinstance(e, dict) and e["type"] == "token"]
    assert all(len(t["alternatives"]) == 5 for t in tokens)
    assert "".join(t["text"] for t in tokens).strip() == ev[-2]["reply"]


@pytest.mark.parametrize(
    "body",
    [
        {"message": "hi", "temperature": -1},
        {"message": "hi", "max_tokens": 10_000},
        {"message": "   "},
    ],
    ids=["negative-temperature", "too-many-tokens", "empty-message"],
)
def test_invalid_params_422(client, body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_long_input_handled(client):
    r = chat(client, message="Hello there! " * 4000)  # ~52,000 characters
    assert r.status_code == 200 and events(r)[-1] == "[DONE]"


def test_conversation_saved(client):
    done = events(chat(client, message="How are you?"))[-2]
    conv = client.get(f"/api/conversations/{done['conversation_id']}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert conv["messages"][0]["content"] == "How are you?"
    assert conv["title"] == "How are you?"
    listed = client.get("/api/conversations").json()
    assert any(c["id"] == done["conversation_id"] for c in listed)


def test_follow_up_and_regenerate(client):
    conv_id = events(chat(client, message="Hello!"))[-2]["conversation_id"]
    events(chat(client, message="Thank you!", conversation_id=conv_id))
    assert len(client.get(f"/api/conversations/{conv_id}").json()["messages"]) == 4
    events(chat(client, conversation_id=conv_id, regenerate=True))
    msgs = client.get(f"/api/conversations/{conv_id}").json()["messages"]
    assert [m["role"] for m in msgs] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]  # replaced, not added


def test_delete_conversation(client):
    conv_id = events(chat(client, message="Hello!"))[-2]["conversation_id"]
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 200
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404


def test_unknown_conversation_404(client):
    assert chat(client, message="hi", conversation_id="nope").status_code == 404


def test_rate_limit_429(client):
    codes = [chat(client, message="hi").status_code for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429


def test_reasoning_mode_is_not_saved_in_history(client):
    done = events(chat(client, message="What is 2 + 3?", reasoning=True))[-2]
    msgs = client.get(f"/api/conversations/{done['conversation_id']}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == "What is 2 + 3?"
