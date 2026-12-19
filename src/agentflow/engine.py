"""A small, typed graph engine.

Nodes are async functions ``(state, ctx) -> state``. Edges carry optional predicates; the first
matching edge wins. After every node the full state is checkpointed, so a failed or interrupted run
can be resumed from the node that did not complete. Transient errors are retried with exponential
backoff and jitter; any other error fails the run cleanly (status, error, trace, checkpoint).
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from agentflow.errors import TransientError, WorkflowError
from agentflow.models import RunState
from agentflow.store import RunStore
from agentflow.tracing import Tracer

END = "END"


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 2.0

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return (rng or random).uniform(0, ceiling)  # full jitter


@dataclass
class NodeContext:
    run_id: str
    node: str
    attempt: int
    tracer: Tracer


NodeFn = Callable[[RunState, NodeContext], Awaitable[RunState]]


@dataclass
class _Node:
    fn: NodeFn
    retry: RetryPolicy


@dataclass
class _Edge:
    target: str
    when: Callable[[RunState], bool] | None = None


@dataclass
class Workflow:
    name: str
    start: str
    nodes: dict[str, _Node] = field(default_factory=dict)
    edges: dict[str, list[_Edge]] = field(default_factory=dict)

    def add_node(self, name: str, fn: NodeFn, retry: RetryPolicy | None = None) -> Workflow:
        if name in self.nodes or name == END:
            raise WorkflowError(f"duplicate or reserved node name: {name}")
        self.nodes[name] = _Node(fn, retry or RetryPolicy())
        return self

    def add_edge(
        self, source: str, target: str, when: Callable[[RunState], bool] | None = None
    ) -> Workflow:
        self.edges.setdefault(source, []).append(_Edge(target, when))
        return self

    def validate(self) -> None:
        if self.start not in self.nodes:
            raise WorkflowError(f"start node {self.start!r} is not defined")
        for source, edges in self.edges.items():
            for edge in edges:
                if source not in self.nodes or (
                    edge.target not in self.nodes and edge.target != END
                ):
                    raise WorkflowError(
                        f"edge {source} -> {edge.target} references an unknown node"
                    )

    def next_node(self, source: str, state: RunState) -> str:
        for edge in self.edges.get(source, []):
            if edge.when is None or edge.when(state):
                return edge.target
        raise WorkflowError(f"no edge out of {source!r} matches the current state")

    async def run(
        self,
        state: RunState,
        tracer: Tracer,
        store: RunStore | None = None,
        start_at: str | None = None,
        max_steps: int = 50,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> RunState:
        self.validate()
        current = start_at or self.start
        tracer.emit("run_resumed" if start_at else "run_started", node=current, workflow=self.name)
        run_started = time.perf_counter()
        steps = 0
        while current != END:
            steps += 1
            if steps > max_steps:
                return self._fail(state, current, tracer, store, f"step limit {max_steps} exceeded")
            node = self.nodes[current]
            for attempt in range(1, node.retry.max_attempts + 1):
                ctx = NodeContext(state.run_id, current, attempt, tracer)
                tracer.emit("node_started", node=current, attempt=attempt)
                started = time.perf_counter()
                try:
                    new_state = await node.fn(state.model_copy(deep=True), ctx)
                except TransientError as exc:
                    duration = _ms(started)
                    tracer.emit(
                        "node_failed",
                        node=current,
                        attempt=attempt,
                        error=str(exc),
                        retryable=True,
                        duration_ms=duration,
                    )
                    if attempt == node.retry.max_attempts:
                        return self._fail(state, current, tracer, store, f"{current}: {exc}")
                    delay = node.retry.delay(attempt, rng)
                    tracer.emit(
                        "retry", node=current, attempt=attempt, delay_ms=round(delay * 1000)
                    )
                    await sleep(delay)
                except Exception as exc:  # non-transient: fail cleanly, keep the checkpoint
                    tracer.emit(
                        "node_failed",
                        node=current,
                        attempt=attempt,
                        error=str(exc),
                        retryable=False,
                        duration_ms=_ms(started),
                    )
                    return self._fail(state, current, tracer, store, f"{current}: {exc}")
                else:
                    tracer.emit(
                        "node_completed", node=current, attempt=attempt, duration_ms=_ms(started)
                    )
                    state = new_state
                    break
            try:
                nxt = self.next_node(current, state)
            except WorkflowError as exc:
                return self._fail(state, current, tracer, store, str(exc))
            if store:
                store.save_checkpoint(state, current, nxt)
            tracer.emit("checkpoint", node=current, next=nxt)
            current = nxt
        state.status = "completed"
        if store:
            store.update_run(state)
        tracer.emit("run_completed", node=None, duration_ms=_ms(run_started), steps=steps)
        return state

    def _fail(
        self, state: RunState, node: str, tracer: Tracer, store: RunStore | None, message: str
    ) -> RunState:
        state.status = "failed"
        state.error = message
        if store:
            # The failed node is the resume point: `resume` re-runs it with the last good state.
            store.save_checkpoint(state, node, node)
        tracer.emit("run_failed", node=node, error=message)
        return state


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
