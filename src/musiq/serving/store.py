"""Listening history in SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    agent TEXT NOT NULL,
    preferences TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    track_id TEXT NOT NULL,
    feedback INTEGER NOT NULL,
    reward REAL NOT NULL,
    reason TEXT,
    PRIMARY KEY (session_id, position)
);
"""


class Store:
    """One connection guarded by a lock: plenty for a local, single-listener app."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._transaction() as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db:
            yield self._db

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def create_session(self, session_id: str, agent: str, preferences: dict[str, Any]) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO sessions (id, agent, preferences) VALUES (?, ?, ?)",
                (session_id, agent, json.dumps(preferences)),
            )

    def update_session(self, session_id: str, agent: str, preferences: dict[str, Any]) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE sessions SET agent = ?, preferences = ? WHERE id = ?",
                (agent, json.dumps(preferences), session_id),
            )

    def add_event(
        self, session_id: str, position: int, track_id: str, feedback: int, reward: float,
        reason: str | None,
    ) -> None:  # fmt: skip
        with self._transaction() as db:
            db.execute(
                "INSERT INTO events (session_id, position, track_id, feedback, reward, reason) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, position, track_id, feedback, reward, reason),
            )

    def session(self, session_id: str) -> dict[str, Any] | None:
        with self._transaction() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return None
            events = db.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY position", (session_id,)
            ).fetchall()
        return {
            **dict(row),
            "preferences": json.loads(row["preferences"]),
            "events": [dict(event) for event in events],
        }

    def sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Most recent sessions in which something was played, with their events."""
        with self._transaction() as db:
            ids = [
                row["id"]
                for row in db.execute(
                    "SELECT id FROM sessions s WHERE EXISTS "
                    "(SELECT 1 FROM events e WHERE e.session_id = s.id) "
                    "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (limit,),
                )
            ]
        return [found for i in ids if (found := self.session(i))]

    def clear(self) -> int:
        """Delete all history and return how many sessions were removed."""
        with self._transaction() as db:
            return db.execute("DELETE FROM sessions").rowcount
