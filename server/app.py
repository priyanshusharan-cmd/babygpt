"""FastAPI server: streams BabyGPT's replies over Server-Sent Events.

Run:
    python -m server --ckpt out/sft_42m/best.pt          # then open http://127.0.0.1:8000

Endpoints:
    GET  /                          the chat web page
    GET  /health                    model name and size
    GET  /api/conversations         list chats
    GET  /api/conversations/{id}    messages of one chat
    DELETE /api/conversations/{id}
    POST /api/chat                  stream a reply (SSE): token events, then [DONE]
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from babygpt.data.chat_format import render_prompt
from babygpt.data.identity import SYSTEM_PROMPT
from babygpt.data.reasoning import SYSTEM_THINK
from babygpt.inference.engine import Engine
from babygpt.inference.tools import inside_tool_call, tool_hook
from babygpt.model.gpt import GPT
from babygpt.rag.context import retrieve, with_passage
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import END
from server.db import ChatStore

STATIC = Path(__file__).parent / "static"
MAX_INPUT_CHARS = 20_000  # longer messages are cut; the model only sees its context anyway


class ChatRequest(BaseModel):
    message: str = Field("", max_length=200_000)
    conversation_id: str | None = None
    regenerate: bool = False
    temperature: float = Field(0.4, ge=0.0, le=2.0)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(256, ge=1, le=512)
    reasoning: bool = False  # ask the model to think step by step first


class RateLimiter:
    """At most ``limit`` requests per ``window`` seconds from one client."""

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit, self.window = limit, window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def sse(payload: dict | str) -> str:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n"


def create_app(
    model: GPT,
    tok: BPETokenizer,
    db_path: str | Path = ":memory:",
    rate_limit: int = 30,
    memory_turns: int = 1,
    model_name: str = "BabyGPT",
    searcher=None,
    rag: str = "context",
) -> FastAPI:
    """``searcher`` (a WikiSearch) lets the model look things up with <search> calls."""
    app = FastAPI(title="BabyGPT")
    engine = Engine(model)
    store = ChatStore(db_path)
    limiter = RateLimiter(rate_limit)
    gen_lock = threading.Lock()  # one generation at a time keeps a small CPU server responsive
    end_id = tok.special_tokens[END]

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": model_name, "params": model.num_params()}

    @app.get("/api/conversations")
    def list_conversations() -> list[dict]:
        return store.list_conversations()

    @app.get("/api/conversations/{conv_id}")
    def get_conversation(conv_id: str) -> dict:
        conv = store.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        return {**conv, "messages": store.messages(conv_id)}

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str) -> dict:
        if not store.delete_conversation(conv_id):
            raise HTTPException(404, "conversation not found")
        return {"deleted": conv_id}

    @app.post("/api/chat")
    def chat(req: ChatRequest, request: Request) -> StreamingResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "Too many messages. Wait a minute and try again.")
        text = req.message.strip()[:MAX_INPUT_CHARS]
        if req.regenerate:
            if not req.conversation_id or store.get_conversation(req.conversation_id) is None:
                raise HTTPException(404, "conversation not found")
            conv_id = req.conversation_id
            store.drop_last_assistant(conv_id)
        else:
            if not text:
                raise HTTPException(422, "message must not be empty")
            if req.conversation_id:
                if store.get_conversation(req.conversation_id) is None:
                    raise HTTPException(404, "conversation not found")
                conv_id = req.conversation_id
            else:
                conv_id = store.create_conversation(text)["id"]
            store.add_message(conv_id, "user", text)
        # A 42M model gets stuck repeating an earlier canned reply in long chats, so by
        # default it only sees the latest question (memory_turns=1). Raise it for bigger models.
        history = store.messages(conv_id)[-(2 * memory_turns - 1) :]
        # The system prompt is added to the prompt, not saved in the chat. Reasoning mode uses
        # the step-by-step instruction it was trained with; normal chat tells BabyGPT who it is.
        system = SYSTEM_THINK if req.reasoning else SYSTEM_PROMPT
        if rag == "context" and not req.reasoning and history:
            # Look the question up first and hand the passage to the model (v1.5).
            system = with_passage(system, retrieve(history[-1]["content"], searcher))
        history = [{"role": "system", "content": system}, *history]
        prompt = render_prompt(history, tok)

        calc = tool_hook(tok, searcher if rag == "tool" else None)

        def stream() -> Iterator[str]:
            ids: list[int] = []
            sent = ""
            alts: list[dict] = []
            with gen_lock:
                for event in engine.stream(
                    prompt,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stop_ids={end_id},
                    # Numbers repeat in worked maths, so only discourage repeats in chat.
                    repetition_penalty=1.0 if req.reasoning else 1.1,
                    tool=calc,
                    greedy_when=inside_tool_call(tok),
                ):
                    ids.append(event.id)
                    full = tok.decode(ids)
                    if full.endswith("�"):
                        continue  # wait for the rest of a multi-byte character
                    piece, sent = full[len(sent) :], full
                    alts = [
                        {"text": tok.decode([i]), "prob": round(p, 4)}
                        for i, p in event.alternatives
                    ]
                    yield sse({"type": "token", "text": piece, "alternatives": alts})
            full = tok.decode(ids)
            if len(full) > len(sent):
                # The reply ended mid-character: send what was held back so the streamed
                # text always matches the saved reply.
                yield sse({"type": "token", "text": full[len(sent) :], "alternatives": alts})
            reply = full.strip()
            store.add_message(conv_id, "assistant", reply)
            yield sse({"type": "done", "conversation_id": conv_id, "reply": reply})
            yield sse("[DONE]")

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def create_app_from_checkpoint(
    ckpt: str, device: str = "auto", index: str | None = None, **kwargs
) -> FastAPI:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    model, meta = load_model(ckpt, pick_device(device))
    tok = tokenizer_from_meta(meta["tokenizer"])
    name = f"BabyGPT {model.num_params() / 1e6:.0f}M" + (" chat" if meta.get("sft") else "")
    searcher = None
    if index and Path(index).exists():
        from babygpt.rag.index import WikiSearch

        searcher = WikiSearch.load(index)
        print(f"Wikipedia search on ({index})")
    return create_app(model, tok, model_name=name, searcher=searcher, **kwargs)
