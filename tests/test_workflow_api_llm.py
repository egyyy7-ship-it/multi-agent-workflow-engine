from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from agentflow.api import create_app
from agentflow.errors import AgentError, TransientError
from agentflow.llm import FALLBACK_BETA, AnthropicLLM, Chaos
from agentflow.models import Plan
from agentflow.report import render_markdown
from agentflow.settings import Settings
from agentflow.workflow import WorkflowOptions, resume_workflow, run_workflow
from tests.conftest import EXAMPLE, no_sleep

QUESTION = "Should our help center adopt hybrid search?"

# ---- end-to-end (offline) -----------------------------------------------------------------------


async def test_offline_workflow_revises_once_then_approves(corpus, playbook, store) -> None:
    state = await run_workflow(QUESTION, corpus, store, playbook=playbook, seed=7, sleep=no_sleep)
    assert state.status == "completed"
    assert [r.verdict for r in state.reviews] == ["revise", "approve"]
    first = state.reviews[0]
    assert any(
        i.code == "missing_facts" and "deflection_points_per_search_success_point" in i.missing
        for i in first.issues
    )
    assert any(key.startswith("S5:followup") for key in state.research)

    figures = {c.name: c.result for c in state.report.key_figures}
    assert figures["success_gain_points"] == 14
    assert figures["deflection_gain_points"] == pytest.approx(5.6)
    assert figures["tickets_avoided_per_month"] == pytest.approx(694.4)
    assert figures["monthly_savings_usd"] == pytest.approx(4305.28)
    assert figures["pgvector_net_monthly_benefit_usd"] > figures["managed_net_monthly_benefit_usd"]
    assert "deflection-model" in state.report.sources
    markdown = render_markdown(state.report)
    assert "| monthly_savings_usd | $4,305 |" in markdown

    events = store.events(state.run_id)
    assert [e["type"] for e in events].count("review") == 2
    assert store.get_run(state.run_id)["status"] == "completed"


async def test_chaos_is_absorbed_by_retries(corpus, playbook, store) -> None:
    state = await run_workflow(
        QUESTION, corpus, store, playbook=playbook, chaos=0.3, seed=3, sleep=no_sleep
    )
    assert state.status == "completed"
    assert any(e["type"] == "retry" for e in store.events(state.run_id))


async def test_failed_run_can_be_resumed(corpus, playbook, store) -> None:
    failed = await run_workflow(
        QUESTION, corpus, store, playbook=playbook, chaos=1.0, seed=1, sleep=no_sleep
    )
    assert failed.status == "failed" and "injected fault" in failed.error
    resumed = await resume_workflow(failed.run_id, corpus, store, playbook=playbook, sleep=no_sleep)
    assert resumed.status == "completed" and resumed.report is not None


async def test_revision_budget_is_enforced(corpus, playbook, store) -> None:
    state = await run_workflow(
        QUESTION,
        corpus,
        store,
        playbook=playbook,
        sleep=no_sleep,
        options=WorkflowOptions(max_revisions=0),
    )
    assert state.status == "completed" and len(state.reviews) == 1
    assert state.reviews[0].verdict == "revise"  # reported honestly, not hidden


# ---- Anthropic client wrapper (SDK client faked, no network) ------------------------------------


class _Parse:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client(result: Any) -> SimpleNamespace:
    return SimpleNamespace(messages=_Parse(result), beta=SimpleNamespace(messages=_Parse(result)))


async def test_anthropic_llm_requests_structured_output_with_fallbacks(playbook) -> None:
    response = SimpleNamespace(
        parsed_output=playbook,
        stop_reason="end_turn",
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=1200, output_tokens=300),
    )
    client = _client(response)
    llm = AnthropicLLM(client=client, effort="high")
    plan, usage = await llm.structured(system="s", prompt="p", schema=Plan)
    call = client.beta.messages.calls[0]
    assert call["output_format"] is Plan
    assert call["output_config"] == {"effort": "high"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert call["model"] == "claude-opus-5-5" and "thinking" not in call
    assert plan is playbook and usage.input_tokens == 1200

    plain = _client(response)
    await AnthropicLLM(client=plain, use_fallbacks=False).structured(
        system="s", prompt="p", schema=Plan
    )
    assert plain.messages.calls and "betas" not in plain.messages.calls[0]


def _status(cls: type, code: int) -> Exception:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("error", response=httpx2.Response(code, request=request), body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status(anthropic.RateLimitError, 429), TransientError),
        (_status(anthropic.InternalServerError, 500), TransientError),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), TransientError),
        (_status(anthropic.BadRequestError, 400), AgentError),
    ],
)
async def test_anthropic_errors_are_classified(error: Exception, expected: type) -> None:
    with pytest.raises(expected):
        await AnthropicLLM(client=_client(error)).structured(system="s", prompt="p", schema=Plan)


async def test_refusals_and_missing_output_are_agent_errors() -> None:
    refusal = SimpleNamespace(parsed_output=None, stop_reason="refusal", usage=None)
    with pytest.raises(AgentError, match="declined"):
        await AnthropicLLM(client=_client(refusal)).structured(system="s", prompt="p", schema=Plan)
    empty = SimpleNamespace(parsed_output=None, stop_reason="end_turn", usage=None)
    with pytest.raises(AgentError, match="no structured output"):
        await AnthropicLLM(client=_client(empty)).structured(system="s", prompt="p", schema=Plan)


def test_chaos_validation_and_determinism() -> None:
    with pytest.raises(ValueError):
        Chaos(1.5)
    a, b = Chaos(0.5, seed=4), Chaos(0.5, seed=4)
    outcomes = []
    for chaos in (a, b):
        row = []
        for _ in range(20):
            try:
                chaos.maybe_fail("x")
                row.append(True)
            except TransientError:
                row.append(False)
        outcomes.append(row)
    assert outcomes[0] == outcomes[1] and not all(outcomes[0])


# ---- HTTP API -----------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(
        db_path=tmp_path / "api.sqlite",
        examples_dir=EXAMPLE.parent,
        trace_dir=tmp_path / "traces",
        llm_mode="auto",
        anthropic_model="claude-opus-5-5",
        anthropic_effort="medium",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _wait(client: TestClient, run_id: str) -> dict:
    for _ in range(200):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["run"]["status"] != "running":
            return detail
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_api_runs_workflows_and_exposes_traces(client: TestClient) -> None:
    health = client.get("/api/health").json()
    assert health["default_mode"] == "offline" and health["examples"] == 1
    assert client.get("/api/examples").json()[0]["name"] == "support-search"

    started = client.post("/api/runs", json={"example": "support-search", "seed": 7})
    assert started.status_code == 202
    run_id = started.json()["run_id"]
    assert client.get("/api/runs").json()[0]["id"] == run_id  # visible immediately

    detail = _wait(client, run_id)
    assert detail["run"]["status"] == "completed"
    assert detail["state"]["report"]["key_figures"]
    assert detail["markdown"].startswith("# Business case")
    events = client.get(f"/api/runs/{run_id}/events").json()
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_completed"

    assert client.post(f"/api/runs/{run_id}/resume").status_code == 202


def test_api_validation_and_not_found(client: TestClient) -> None:
    assert (
        client.post("/api/runs", json={"example": "support-search", "chaos": 0.95}).status_code
        == 422
    )
    assert client.post("/api/runs", json={"example": "nope"}).status_code == 404
    assert client.get("/api/runs/run_missing").status_code == 404
    assert client.get("/api/runs/run_missing/events").status_code == 404
    assert client.post("/api/runs/run_missing/resume").status_code == 404
    assert "agentflow" in client.get("/").text
