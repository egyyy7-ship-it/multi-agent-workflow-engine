from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from agentflow.agents import Executor, Planner, Researcher, Reviewer, structured_call, verify
from agentflow.agents.base import with_retries
from agentflow.errors import AgentError, TransientError
from agentflow.models import (
    Calculation,
    Evidence,
    Fact,
    Finding,
    Plan,
    ResearchNotes,
    RunState,
    Step,
    StepResult,
)
from tests.conftest import FakeLLM

# ---- offline agents -----------------------------------------------------------------------------


async def test_researcher_extracts_relevant_facts_and_verbatim_findings(ctx, playbook) -> None:
    notes = await Researcher().research(playbook.step("S1"), ctx, top_k=2)
    names = {f.name for f in notes.facts}
    assert {"monthly_support_tickets", "average_handling_cost_per_ticket"} <= names
    assert not any(n.startswith("pgvector") for n in names)  # unrelated facts filtered out
    for finding in notes.findings:
        assert ctx.corpus.contains_quote(finding.evidence[0].source_id, finding.evidence[0].quote)
    assert ctx.tracer.of_type("tool_call")[0]["tool"] == "search"


async def test_followup_research_targets_missing_facts(ctx, playbook) -> None:
    notes = await Researcher().research(
        playbook.step("S5"), ctx, missing=["deflection_points_per_search_success_point"]
    )
    assert any(f.name == "deflection_points_per_search_success_point" for f in notes.facts)


def _fact(name: str, value: float, source: str = "support-metrics-2026-q3") -> Fact:
    return Fact(name=name, label=name, value=value, source_id=source, quote=f"{name}: {value}")


def _state(plan: Plan, **research) -> RunState:
    return RunState(run_id="r", question="q", plan=plan, research=research)


async def test_executor_computes_with_the_calculator_and_cites_inputs(ctx) -> None:
    plan = Plan(
        objective="o",
        steps=[
            Step(id="S1", kind="research", title="r", query="q"),
            Step(
                id="S2",
                kind="compute",
                title="c",
                depends_on=["S1"],
                calculations=[
                    Calculation(name="gain", expression="b - a", unit="points"),
                    Calculation(name="broken", expression="gain * unknown_fact"),
                ],
            ),
        ],
    )
    state = _state(plan, S1=ResearchNotes(step_id="S1", facts=[_fact("a", 54), _fact("b", 68)]))
    result = await Executor().execute(plan.step("S2"), state, ctx)
    assert result.calculations[0].result == 14
    assert result.calculations[1].result is None
    assert "unknown_fact" in result.summary
    assert result.citations == ["support-metrics-2026-q3"]


async def test_llm_executor_proposes_expressions_but_engine_computes(ctx) -> None:
    plan = Plan(
        objective="o",
        steps=[
            Step(id="S1", kind="research", title="r", query="q"),
            Step(id="S2", kind="compute", title="c", depends_on=["S1"]),
        ],
    )
    state = _state(plan, S1=ResearchNotes(step_id="S1", facts=[_fact("a", 54), _fact("b", 68)]))
    llm = FakeLLM(
        {
            "StepResult": [
                StepResult(
                    step_id="S2",
                    summary="gain computed",
                    calculations=[Calculation(name="gain", expression="b - a", result=999)],
                )
            ]
        }
    )  # wrong model arithmetic
    ctx.llm = llm
    result = await Executor().execute(plan.step("S2"), state, ctx)
    assert result.calculations[0].result == 14  # the model's 999 is discarded
    assert "a = 54" in llm.calls[0]["prompt"]


# ---- verification and review --------------------------------------------------------------------


async def test_verification_catches_fabrication_and_bad_math(ctx) -> None:
    plan = Plan(
        objective="o",
        steps=[
            Step(id="S1", kind="research", title="r", query="q"),
            Step(id="S2", kind="compute", title="c", depends_on=["S1"]),
            Step(id="S3", kind="synthesis", title="s", depends_on=["S2"]),
        ],
    )
    state = _state(
        plan,
        S1=ResearchNotes(
            step_id="S1",
            findings=[
                Finding(
                    claim="x",
                    evidence=[Evidence(source_id="latency-budget", quote="Search is free.")],
                ),
                Finding(claim="y", evidence=[Evidence(source_id="ghost", quote="anything")]),
            ],
            facts=[
                Fact(
                    name="search_latency_budget_p95",
                    label="l",
                    value=150,
                    source_id="latency-budget",
                    quote="Search latency budget p95: 200 ms",
                )
            ],
        ),
    )
    state.results["S2"] = StepResult(
        step_id="S2",
        summary="s",
        citations=["nowhere"],
        calculations=[
            Calculation(name="double", expression="search_latency_budget_p95 * 2", result=1.0),
            Calculation(name="needs", expression="missing_fact + 1"),
            Calculation(name="cascade", expression="needs * 2"),
        ],
    )
    codes = {i.code for i in verify(state, ctx.corpus)}
    assert {
        "unverified_quote",
        "unknown_source",
        "fact_not_in_quote",
        "calculation_mismatch",
        "missing_facts",
        "upstream_failed",
        "missing_result",
    } <= codes

    review = await Reviewer().review(state, ctx)
    assert review.verdict == "revise" and review.score < 0.5


async def test_reviewer_merges_llm_issues_and_ignores_unknown_steps(ctx, playbook) -> None:
    state = RunState(run_id="r", question="q", plan=playbook)
    llm = FakeLLM(
        {
            "Review": [
                {
                    "verdict": "approve",
                    "score": 0.9,
                    "summary": "ok",
                    "issues": [
                        {"step_id": "S7", "severity": "warning", "message": "mention rollout risk"},
                        {"step_id": "S99", "severity": "error", "message": "hallucinated step"},
                    ],
                }
            ]
        }
    )
    ctx.llm = llm
    review = await Reviewer().review(state, ctx)
    assert any(i.code == "llm_review" and i.step_id == "S7" for i in review.issues)
    assert not any(i.step_id == "S99" for i in review.issues)


# ---- LLM plumbing -------------------------------------------------------------------------------


class Strict(BaseModel):
    value: int


async def test_structured_call_repairs_validation_errors(ctx) -> None:
    try:
        Strict.model_validate({"value": "not a number"})
    except ValidationError as exc:
        error = exc
    llm = FakeLLM({"Strict": [error, Strict(value=3)]})
    ctx.llm = llm
    assert (await structured_call(ctx, "tester", "sys", "prompt", Strict)).value == 3
    assert "failed validation" in llm.calls[1]["prompt"]
    assert ctx.tracer.of_type("validation_error")[0]["agent"] == "tester"
    assert ctx.tracer.of_type("llm_call")[0]["input_tokens"] == 100

    ctx.llm = FakeLLM({"Strict": [error]})
    with pytest.raises(AgentError, match="still invalid"):
        await structured_call(ctx, "tester", "sys", "prompt", Strict)


async def test_with_retries_retries_transient_failures_then_gives_up(ctx) -> None:
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("timeout")
        return "ok"

    assert await with_retries(ctx, "tool:x", flaky) == "ok"
    assert len(ctx.tracer.of_type("retry")) == 2

    async def always():
        raise TransientError("down")

    with pytest.raises(TransientError):
        await with_retries(ctx, "tool:y", always)


async def test_llm_planner_and_generic_offline_planner(ctx, playbook) -> None:
    llm = FakeLLM({"Plan": [playbook]})
    ctx.llm = llm
    plan = await Planner().plan("Should we adopt hybrid search?", ctx)
    assert plan.steps[0].id == "S1"
    assert "hybrid-search-experiment" in llm.calls[0]["prompt"]  # document catalogue provided

    ctx.llm = None
    generic = await Planner().plan("What is the search latency budget?", ctx)
    assert generic.steps[-1].kind == "synthesis"
    assert all(s.kind == "research" for s in generic.steps[:-1])
