"""SQLite session/event persistence and JSONL trajectory export."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.types import HarnessEvent, Message


class SessionStore:
    """SQLite-backed store for sessions and streaming HarnessEvents."""

    def __init__(self, db_path: str | Path = "sessions.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    harness_class TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    approval_mode TEXT NOT NULL DEFAULT 'default',
                    status TEXT NOT NULL,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY,
                    messages_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )

    def create_session(
        self,
        session_id: str,
        *,
        harness_class: str = "BaseHarness",
        cwd: str = ".",
        approval_mode: str = "default",
        status: str = "created",
    ) -> dict[str, Any]:
        """Insert a new session row and return its metadata dict."""
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, harness_class, cwd, approval_mode, status, total_cost_usd, created_at)
                VALUES (?, ?, ?, ?, ?, 0.0, ?)
                """,
                (session_id, harness_class, cwd, approval_mode, status, created_at),
            )
        return {
            "id": session_id,
            "harness_class": harness_class,
            "cwd": cwd,
            "approval_mode": approval_mode,
            "status": status,
            "total_cost_usd": 0.0,
            "created_at": created_at,
        }

    def update_session(
        self,
        session_id: str,
        *,
        status: str | None = None,
        total_cost_usd: float | None = None,
    ) -> None:
        """Update session status and/or total_cost_usd."""
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if total_cost_usd is not None:
            updates.append("total_cost_usd = ?")
            params.append(total_cost_usd)
        if not updates:
            return
        params.append(session_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {', '.join(updates)} WHERE id = ?", params)

    def append_event(self, session_id: str, seq: int, event: HarnessEvent) -> None:
        """Persist a single HarnessEvent for a session."""
        payload = json.dumps(
            {
                "type": event.type.value,
                "turn": event.turn,
                "timestamp": event.timestamp.isoformat(),
                "data": event.data,
            }
        )
        created_at = event.timestamp.isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (session_id, seq, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, seq, event.type.value, payload, created_at),
            )

    def save_messages(self, session_id: str, messages: list[Message]) -> None:
        """Persist the full conversation so a session can resume after a restart."""
        payload = json.dumps([m.model_dump(mode="json") for m in messages])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (session_id, messages_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, payload, datetime.now(UTC).isoformat()),
            )

    def load_messages(self, session_id: str) -> list[Message]:
        """Load a session's saved conversation (empty list if none)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT messages_json FROM conversations WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return []
        return [Message.model_validate(m) for m in json.loads(row["messages_json"])]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch session metadata and ordered events, or None if not found."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return None
            event_rows = conn.execute(
                "SELECT seq, event_type, payload_json, created_at FROM events WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()

        events = [
            {
                "seq": er["seq"],
                "event_type": er["event_type"],
                "payload": json.loads(er["payload_json"]),
                "created_at": er["created_at"],
            }
            for er in event_rows
        ]
        return {
            "id": row["id"],
            "harness_class": row["harness_class"],
            "cwd": row["cwd"],
            "approval_mode": row["approval_mode"],
            "status": row["status"],
            "total_cost_usd": row["total_cost_usd"],
            "created_at": row["created_at"],
            "events": events,
        }

    def export_jsonl(
        self,
        session_id: str,
        output_path: str | Path | None = None,
    ) -> str:
        """Export a compact JSONL trajectory digest for a session."""
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")

        lines: list[str] = [
            json.dumps(
                {
                    "kind": "session",
                    "id": session["id"],
                    "harness_class": session["harness_class"],
                    "cwd": session["cwd"],
                    "status": session["status"],
                    "total_cost_usd": session["total_cost_usd"],
                }
            )
        ]
        for ev in session["events"]:
            payload = ev["payload"]
            lines.append(
                json.dumps(
                    {
                        "kind": "event",
                        "seq": ev["seq"],
                        "type": ev["event_type"],
                        "turn": payload.get("turn", 0),
                        "data": payload.get("data", {}),
                    }
                )
            )
        content = "\n".join(lines) + "\n"
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(content, encoding="utf-8")
        return content
