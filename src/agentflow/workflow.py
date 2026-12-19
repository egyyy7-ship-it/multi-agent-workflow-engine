"""The research workflow graph:

    plan -> research -> execute -> review --approve--> report -> END
                ^                    |
                +------ revise <-----+ (errors, revisions left)

The reviewer's issues drive the next iteration: steps with errors (and everything downstream of
them) are re-run, and facts reported as missing become targeted follow-up research.
"""

from __future__ import annotations

import asyncio
import random
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from agentflow.agents import AgentContext, Executor, Planner, Researcher, Reviewer, steps_to_revise
from agentflow.engine import END, NodeContext, Workflow
from agentflow.errors import WorkflowError
from agentflow.llm import Chaos, LLMClient
from agentflow.models import Plan, RunState
from agentflow.report import compose_report
from agentflow.store import RunStore
from agentflow.tools.corpus import Corpus
from agentflow.tracing import Tracer


@dataclass(frozen=True)
class WorkflowOptions:
    max_revisions: int = 2
    research_concurrency: int = 3
    research_top_k: int = 2


def _downstream(plan: Plan, roots: set[str]) -> set[str]:
    affected = set(roots)
    changed = True
    while changed:
        changed = False
        for step in plan.steps:
            if step.id not in affected and affected.intersection(step.depends_on):
                affected.add(step.id)
                changed = True
    return affected


def build_workflow(ctx: AgentContext, playbook: Plan | None, options: WorkflowOptions) -> Workflow:
    planner, researcher, executor, reviewer = Planner(), Researcher(), Executor(), Reviewer()

    async def plan(state: RunState, n: NodeContext) -> RunState:
        state.plan = await planner.plan(state.question, ctx, playbook)
        state.pending = [s.id for s in state.plan.steps]
        n.tracer.emit(
            "plan",
            node="plan",
            steps=[
                {"id": s.id, "kind": s.kind, "title": s.title, "depends_on": s.depends_on}
                for s in state.plan.steps
            ],
        )
        return state

    async def research(state: RunState, n: NodeContext) -> RunState:
        assert state.plan is not None
        semaphore = asyncio.Semaphore(options.research_concurrency)
        top_k = options.research_top_k + 2 * state.revisions  # widen when re-researching

        async def one(key: str, step_id: str, missing: list[str] | None):
            async with semaphore:
                step = state.plan.step(step_id)
                return key, await researcher.research(step, ctx, missing=missing, top_k=top_k)

        jobs = [
            one(s.id, s.id, None)
            for s in state.plan.steps
            if s.kind == "research" and s.id in state.pending
        ]
        jobs += [
            one(f"{sid}:followup-{state.revisions}", sid, sorted(set(missing)))
            for sid, missing in state.followups.items()
        ]
        for key, notes in await asyncio.gather(*jobs):  # research steps run concurrently
            state.research[key] = notes
        state.followups = {}
        n.tracer.emit("research_done", node="research", notes=len(jobs), facts=len(state.facts()))
        return state

    async def execute(state: RunState, n: NodeContext) -> RunState:
        assert state.plan is not None
        for step in state.plan.steps:  # in order: later steps use earlier results
            if step.kind != "research" and step.id in state.pending:
                state.results[step.id] = await executor.execute(step, state, ctx)
        return state

    async def review(state: RunState, n: NodeContext) -> RunState:
        result = await reviewer.review(state, ctx)
        state.reviews.append(result)
        n.tracer.emit(
            "review",
            node="review",
            verdict=result.verdict,
            score=result.score,
            issues=[i.model_dump() for i in result.issues],
        )
        return state

    async def revise(state: RunState, n: NodeContext) -> RunState:
        assert state.plan is not None
        steps, followups = steps_to_revise(state.reviews[-1])
        rerun = _downstream(state.plan, steps)
        state.pending = [s.id for s in state.plan.steps if s.id in rerun]
        state.followups = followups
        state.revisions += 1
        n.tracer.emit(
            "revise",
            node="revise",
            pending=state.pending,
            followups=followups,
            revision=state.revisions,
        )
        return state

    async def report(state: RunState, n: NodeContext) -> RunState:
        state.report = compose_report(state, ctx.corpus)
        return state

    def approved(state: RunState) -> bool:
        return state.reviews[-1].verdict == "approve" or state.revisions >= options.max_revisions

    wf = Workflow(name="research-brief", start="plan")
    for name, fn in [
        ("plan", plan),
        ("research", research),
        ("execute", execute),
        ("review", review),
        ("revise", revise),
        ("report", report),
    ]:
        wf.add_node(name, fn)
    wf.add_edge("plan", "research")
    wf.add_edge("research", "execute")
    wf.add_edge("execute", "review")
    wf.add_edge("review", "report", when=approved)
    wf.add_edge("review", "revise")
    wf.add_edge("revise", "research")
    wf.add_edge("report", END)
    return wf


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:12]}"


async def run_workflow(
    question: str,
    corpus: Corpus,
    store: RunStore,
    *,
    playbook: Plan | None = None,
    playbook_name: str | None = None,
    llm: LLMClient | None = None,
    chaos: float = 0.0,
    seed: int | None = None,
    options: WorkflowOptions = WorkflowOptions(),
    run_id: str | None = None,
    jsonl_dir: Path | None = None,
    echo: bool = False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> RunState:
    state = RunState(
        run_id=run_id or new_run_id(),
        question=question,
        mode="anthropic" if llm is not None else "offline",
        playbook=playbook_name,
    )
    if store.get_run(state.run_id) is None:  # the API registers runs before scheduling them
        store.create_run(state)
    return await _execute(
        state,
        corpus,
        store,
        playbook,
        llm,
        chaos,
        seed,
        options,
        jsonl_dir,
        echo,
        sleep,
        start_at=None,
    )


async def resume_workflow(
    run_id: str,
    corpus: Corpus,
    store: RunStore,
    *,
    playbook: Plan | None = None,
    llm: LLMClient | None = None,
    chaos: float = 0.0,
    seed: int | None = None,
    options: WorkflowOptions = WorkflowOptions(),
    jsonl_dir: Path | None = None,
    echo: bool = False,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> RunState:
    checkpoint = store.latest_checkpoint(run_id)
    if checkpoint is None:
        raise WorkflowError(f"run {run_id} has no checkpoint to resume from")
    next_node, state = checkpoint
    if next_node == END and state.status == "completed":
        return state
    state.status, state.error = "running", None
    return await _execute(
        state,
        corpus,
        store,
        playbook,
        llm,
        chaos,
        seed,
        options,
        jsonl_dir,
        echo,
        sleep,
        start_at=next_node,
    )


async def _execute(
    state, corpus, store, playbook, llm, chaos, seed, options, jsonl_dir, echo, sleep, start_at
):
    tracer = Tracer(
        state.run_id,
        store,
        jsonl_path=(jsonl_dir / f"{state.run_id}.jsonl") if jsonl_dir else None,
        echo=echo,
    )
    rng = random.Random(seed)
    ctx = AgentContext(
        corpus=corpus, tracer=tracer, llm=llm, chaos=Chaos(chaos, seed), sleep=sleep, rng=rng
    )
    workflow = build_workflow(ctx, playbook, options)
    return await workflow.run(state, tracer, store, start_at=start_at, sleep=sleep, rng=rng)
