"""SQLite storage for conversations and messages."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created REAL NOT NULL
);
"""


class ChatStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def create_conversation(self, title: str) -> dict:
        conv = {
            "id": uuid.uuid4().hex[:12],
            "title": title[:60] or "New chat",
            "created": time.time(),
        }
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO conversations (id, title, created) VALUES (:id, :title, :created)",
                conv,
            )
        return conv

    def list_conversations(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM conversations ORDER BY created DESC").fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conv_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return dict(row) if row else None

    def delete_conversation(self, conv_id: str) -> bool:
        with self.lock, self.conn:
            return (
                self.conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,)).rowcount > 0
            )

    def add_message(self, conv_id: str, role: str, content: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created) "
                "VALUES (?, ?, ?, ?)",
                (conv_id, role, content, time.time()),
            )

    def messages(self, conv_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def drop_last_assistant(self, conv_id: str) -> bool:
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT id, role FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT 1",
                (conv_id,),
            ).fetchone()
            if row and row["role"] == "assistant":
                self.conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
                return True
        return False
