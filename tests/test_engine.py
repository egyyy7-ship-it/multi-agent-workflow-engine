from __future__ import annotations

import pytest

from agentflow.engine import END, RetryPolicy, Workflow
from agentflow.errors import TransientError, WorkflowError
from agentflow.models import RunState
from agentflow.store import RunStore
from agentflow.tracing import Tracer
from tests.conftest import no_sleep


def make_state() -> RunState:
    return RunState(run_id="run_engine", question="q")


def counter_node(label: str):
    async def node(state: RunState, ctx):
        state.revisions += 1 if label == "loop" else 0
        state.pending.append(label)
        return state

    return node


async def test_edges_route_by_predicate_and_checkpoint_each_node() -> None:
    store = RunStore(":memory:")
    state = make_state()
    store.create_run(state)
    wf = Workflow("t", start="a")
    wf.add_node("a", counter_node("a")).add_node("loop", counter_node("loop"))
    wf.add_node("done", counter_node("done"))
    wf.add_edge("a", "loop")
    wf.add_edge("loop", "done", when=lambda s: s.revisions >= 2)
    wf.add_edge("loop", "loop")
    wf.add_edge("done", END)
    tracer = Tracer(state.run_id, store)
    result = await wf.run(state, tracer, store)
    assert result.status == "completed"
    assert result.pending == ["a", "loop", "loop", "done"]
    assert store.latest_checkpoint(state.run_id)[0] == END
    types = [e["type"] for e in store.events(state.run_id)]
    assert types[0] == "run_started" and types[-1] == "run_completed"
    assert types.count("checkpoint") == 4


async def test_transient_errors_are_retried_with_backoff() -> None:
    attempts = {"n": 0}
    slept: list[float] = []

    async def flaky(state, ctx):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientError("rate limited")
        return state

    async def record_sleep(delay: float) -> None:
        slept.append(delay)

    wf = Workflow("t", start="flaky").add_node("flaky", flaky, RetryPolicy(3, 0.1, 1.0))
    wf.add_edge("flaky", END)
    tracer = Tracer("run_engine")
    result = await wf.run(make_state(), tracer, sleep=record_sleep)
    assert result.status == "completed"
    assert len(slept) == 2 and all(0 <= d <= 1.0 for d in slept)
    assert [e["attempt"] for e in tracer.of_type("node_failed")] == [1, 2]


async def test_failures_mark_the_run_and_store_a_resume_point() -> None:
    store = RunStore(":memory:")
    state = make_state()
    store.create_run(state)

    async def broken(state, ctx):
        raise ValueError("bad input")

    wf = Workflow("t", start="ok").add_node("ok", counter_node("ok")).add_node("broken", broken)
    wf.add_edge("ok", "broken").add_edge("broken", END)
    result = await wf.run(state, Tracer(state.run_id, store), store, sleep=no_sleep)
    assert result.status == "failed" and "bad input" in result.error
    next_node, saved = store.latest_checkpoint(state.run_id)
    assert next_node == "broken" and saved.pending == ["ok"]
    assert store.get_run(state.run_id)["status"] == "failed"

    async def fixed(state, ctx):
        state.pending.append("fixed")
        return state

    wf.nodes["broken"].fn = fixed
    saved.status = "running"
    resumed = await wf.run(saved, Tracer(state.run_id, store), store, start_at=next_node)
    assert resumed.status == "completed" and resumed.pending == ["ok", "fixed"]


async def test_step_limit_and_invalid_graphs() -> None:
    wf = Workflow("t", start="a").add_node("a", counter_node("a"))
    wf.add_edge("a", "a")
    result = await wf.run(make_state(), Tracer("run_engine"), max_steps=5)
    assert result.status == "failed" and "step limit" in result.error

    with pytest.raises(WorkflowError, match="unknown node"):
        bad = Workflow("t", start="a").add_node("a", counter_node("a"))
        bad.add_edge("a", "missing")
        bad.validate()
    with pytest.raises(WorkflowError, match="reserved"):
        Workflow("t", start="a").add_node(END, counter_node("x"))
    stuck = Workflow("t", start="a").add_node("a", counter_node("a"))
    stuck.add_edge("a", END, when=lambda s: False)
    assert (await stuck.run(make_state(), Tracer("r"))).status == "failed"
