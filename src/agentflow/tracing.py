"""Structured execution trace: every node, attempt, LLM call, tool call, retry and checkpoint is an
event. Events go to memory, SQLite (for the API/viewer) and optionally a JSONL file."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentflow.store import RunStore


class Tracer:
    def __init__(
        self,
        run_id: str,
        store: RunStore | None = None,
        jsonl_path: Path | None = None,
        echo: bool = False,
    ) -> None:
        self.run_id = run_id
        self.store = store
        self.jsonl_path = jsonl_path
        self.echo = echo
        self.events: list[dict[str, Any]] = []
        self._seq = store.next_event_seq(run_id) if store else 1
        if jsonl_path:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, type_: str, node: str | None = None, **data: Any) -> dict[str, Any]:
        event = {"seq": self._seq, "ts": time.time(), "type": type_, "node": node, **data}
        self._seq += 1
        self.events.append(event)
        if self.store:
            self.store.add_event(self.run_id, event)
        if self.jsonl_path:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=str) + "\n")
        if self.echo:
            detail = ", ".join(f"{k}={v}" for k, v in data.items() if k in _ECHO_KEYS)
            print(f"  [{type_:<15}] {node or '':<9} {detail}")
        return event

    def of_type(self, type_: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == type_]


_ECHO_KEYS = {
    "attempt",
    "step_id",
    "tool",
    "agent",
    "duration_ms",
    "verdict",
    "issues",
    "error",
    "next",
}
