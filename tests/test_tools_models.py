from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentflow.errors import CalculationError
from agentflow.models import Calculation, Fact, Plan, ResearchNotes, RunState, Step
from agentflow.tools.calculator import evaluate, variables
from agentflow.tools.corpus import Corpus, Document, fact_name

# ---- calculator --------------------------------------------------------------------------------


def test_calculator_evaluates_arithmetic_with_variables() -> None:
    env = {"a": 68.0, "b": 54.0, "rate": 0.4}
    assert evaluate("(a - b) * rate", env) == pytest.approx(5.6)
    assert evaluate("-a + 2 ** 3 % 5 // 1", env) == -65.0
    assert variables("tickets * gain / 100") == {"tickets", "gain"}


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("__import__('os').system('x')", "unsupported syntax"),
        ("a.__class__", "unsupported syntax"),
        ("a[0]", "unsupported syntax"),
        ("[x for x in a]", "unsupported syntax"),
        ("lambda: 1", "unsupported syntax"),
        ("True + 1", "booleans"),
        ("a / 0", "division by zero"),
        ("2 ** 100", "exponent too large"),
        ("a +", "invalid expression"),
        ("missing + 1", "unknown variable"),
        ("1 + " * 120 + "1", "too long"),
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression: str, message: str) -> None:
    with pytest.raises(CalculationError, match=message):
        evaluate(expression, {"a": 1.0})


# ---- corpus ------------------------------------------------------------------------------------


def test_fact_extraction_handles_units_currency_and_separators(corpus: Corpus) -> None:
    facts = {}
    for passage in corpus.passages:
        facts.update({f.name: f for f in corpus.facts_in(passage)})
    assert facts["monthly_support_tickets"].value == 12400
    assert facts["average_handling_cost_per_ticket"].unit == "USD"
    assert facts["average_handling_cost_per_ticket"].value == 6.2
    assert facts["hybrid_search_success_rate"].unit == "%"
    assert facts["hybrid_search_latency_p95"].unit == "ms"
    assert facts["pgvector_migration_effort"].value == 1.5
    assert facts["pgvector_migration_effort"].unit == "engineer-weeks"
    assert corpus.contains_quote(
        facts["monthly_support_tickets"].source_id, facts["monthly_support_tickets"].quote
    )


def test_search_ranks_body_matches_and_quote_check_is_whitespace_insensitive(
    corpus: Corpus,
) -> None:
    hits = corpus.search("deflection points per search success point", top_k=2)
    assert hits[0].passage.source_id == "deflection-model"
    assert corpus.contains_quote("latency-budget", "Search latency   budget p95:\n200 ms")
    assert not corpus.contains_quote("latency-budget", "Search latency budget p95: 150 ms")
    assert not corpus.contains_quote("nope", "anything")


def test_fact_names_and_empty_corpus() -> None:
    assert fact_name("Hybrid search latency p95") == "hybrid_search_latency_p95"
    assert fact_name("95th percentile") == "f_95th_percentile"
    with pytest.raises(ValueError):
        Corpus([])
    tiny = Corpus([Document("d", "Doc", "# Doc\n\nNo numbers here at all.")])
    assert tiny.search("numbers") and tiny.facts_in(tiny.passages[0]) == []


# ---- models ------------------------------------------------------------------------------------


def test_plan_validation_rules() -> None:
    ok = Plan(
        objective="x",
        steps=[
            Step(id="S1", kind="research", title="a", query="q"),
            Step(id="S2", kind="synthesis", title="b", depends_on=["S1"]),
        ],
    )
    assert ok.step("S2").depends_on == ["S1"]
    with pytest.raises(ValidationError, match="duplicate step id"):
        Plan(objective="x", steps=[Step(id="S1", kind="synthesis", title="a")] * 2)
    with pytest.raises(ValidationError, match="unknown or later steps"):
        Plan(
            objective="x",
            steps=[
                Step(id="S1", kind="synthesis", title="a", depends_on=["S2"]),
                Step(id="S2", kind="synthesis", title="b"),
            ],
        )
    with pytest.raises(ValidationError, match="snake_case"):
        Calculation(name="Bad Name", expression="1")


def test_state_merges_facts_from_all_research_notes() -> None:
    def fact(name: str, value: float) -> Fact:
        return Fact(name=name, label=name, value=value, source_id="s", quote=f"{name}: {value}")

    state = RunState(
        run_id="r",
        question="q",
        research={
            "S1": ResearchNotes(step_id="S1", facts=[fact("a", 1), fact("b", 2)]),
            "S5:followup-0": ResearchNotes(step_id="S5", facts=[fact("b", 3)]),
        },
    )
    assert {k: f.value for k, f in state.facts().items()} == {"a": 1, "b": 3}
