"""SQLite persistence: runs, per-node checkpoints (for resume) and trace events."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from agentflow.models import RunState

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id         TEXT PRIMARY KEY,
    question   TEXT NOT NULL,
    mode       TEXT NOT NULL,
    playbook   TEXT,
    status     TEXT NOT NULL,
    error      TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    run_id     TEXT NOT NULL REFERENCES runs(id),
    seq        INTEGER NOT NULL,
    node       TEXT NOT NULL,
    next_node  TEXT NOT NULL,
    state      TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq    INTEGER NOT NULL,
    ts     REAL NOT NULL,
    type   TEXT NOT NULL,
    node   TEXT,
    data   TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""


class RunStore:
    """One connection guarded by a lock: simple, and safe for the engine's single event loop plus
    the API's worker threads."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall()
            self._conn.commit()
            return rows

    def create_run(self, state: RunState) -> None:
        now = time.time()
        self._exec(
            "INSERT INTO runs (id, question, mode, playbook, status, error, created_at, "
            "updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                state.run_id,
                state.question,
                state.mode,
                state.playbook,
                state.status,
                None,
                now,
                now,
            ),
        )

    def update_run(self, state: RunState) -> None:
        self._exec(
            "UPDATE runs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
            (state.status, state.error, time.time(), state.run_id),
        )

    def save_checkpoint(self, state: RunState, node: str, next_node: str) -> int:
        rows = self._exec(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS seq FROM checkpoints WHERE run_id = ?",
            (state.run_id,),
        )
        seq = rows[0]["seq"]
        self._exec(
            "INSERT INTO checkpoints (run_id, seq, node, next_node, state, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (state.run_id, seq, node, next_node, state.model_dump_json(), time.time()),
        )
        self.update_run(state)
        return seq

    def latest_checkpoint(self, run_id: str) -> tuple[str, RunState] | None:
        rows = self._exec(
            "SELECT next_node, state FROM checkpoints WHERE run_id = ? ORDER BY seq DESC LIMIT 1",
            (run_id,),
        )
        if not rows:
            return None
        return rows[0]["next_node"], RunState.model_validate_json(rows[0]["state"])

    def add_event(self, run_id: str, event: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO events (run_id, seq, ts, type, node, data) VALUES (?, ?, ?, ?, ?, ?)",
            (
                run_id,
                event["seq"],
                event["ts"],
                event["type"],
                event.get("node"),
                json.dumps(
                    {k: v for k, v in event.items() if k not in {"seq", "ts", "type", "node"}}
                ),
            ),
        )

    def events(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM events WHERE run_id = ? ORDER BY seq", (run_id,))
        return [
            {
                "seq": r["seq"],
                "ts": r["ts"],
                "type": r["type"],
                "node": r["node"],
                **json.loads(r["data"]),
            }
            for r in rows
        ]

    def next_event_seq(self, run_id: str) -> int:
        rows = self._exec(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS seq FROM events WHERE run_id = ?", (run_id,)
        )
        return rows[0]["seq"]

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM runs WHERE id = ?", (run_id,))
        return dict(rows[0]) if rows else None
