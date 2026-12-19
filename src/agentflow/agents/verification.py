"""Deterministic checks the reviewer runs on every iteration, with or without an LLM.

They target the ways LLM workflows fail silently: fabricated quotes, sources that do not exist,
numbers that do not appear in their evidence, arithmetic that does not add up, and steps that were
skipped.
"""

from __future__ import annotations

import math
import re

from agentflow.errors import CalculationError
from agentflow.models import Issue, RunState
from agentflow.tools.calculator import evaluate, variables
from agentflow.tools.corpus import Corpus


def _number_in(value: float, text: str) -> bool:
    numbers = [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
    return any(math.isclose(value, n, rel_tol=1e-9, abs_tol=1e-9) for n in numbers)


def verify(state: RunState, corpus: Corpus) -> list[Issue]:
    issues: list[Issue] = []
    if state.plan is None:
        return [Issue(severity="error", code="no_plan", message="no plan was produced")]

    env: dict[str, float] = {name: fact.value for name, fact in state.facts().items()}
    calc_names = {c.name for r in state.results.values() for c in r.calculations}
    for step in state.plan.steps:
        if step.kind == "research":
            notes = state.research.get(step.id)
            if notes is None or (not notes.findings and not notes.facts):
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="no_findings",
                        message=f"{step.id} produced no findings or facts",
                    )
                )
            continue
        result = state.results.get(step.id)
        if result is None:
            issues.append(
                Issue(
                    step_id=step.id,
                    severity="error",
                    code="missing_result",
                    message=f"{step.id} has no result",
                )
            )
            continue
        if step.kind == "synthesis" and not result.summary.strip():
            issues.append(
                Issue(
                    step_id=step.id,
                    severity="error",
                    code="empty_answer",
                    message="the final answer is empty",
                )
            )
        for calc in result.calculations:
            try:
                names = variables(calc.expression)
            except CalculationError as exc:
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="bad_expression",
                        message=f"{calc.name}: {exc}",
                    )
                )
                continue
            upstream = sorted((names - set(env)) & calc_names)
            missing = sorted(names - set(env) - calc_names)
            if upstream and not missing:
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="upstream_failed",
                        message=f"{calc.name} depends on calculations that failed: "
                        f"{', '.join(upstream)}",
                    )
                )
                continue
            if missing:
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="missing_facts",
                        message=f"{calc.name} needs facts that were not found: "
                        f"{', '.join(missing)}",
                        missing=missing,
                    )
                )
                continue
            expected = evaluate(calc.expression, env)
            if calc.result is None or not math.isclose(
                calc.result, expected, rel_tol=1e-6, abs_tol=1e-6
            ):
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="calculation_mismatch",
                        message=f"{calc.name} = {calc.result} but recomputes to {expected:g}",
                    )
                )
            env[calc.name] = expected
        for source in result.citations:
            if source not in corpus.documents:
                issues.append(
                    Issue(
                        step_id=step.id,
                        severity="error",
                        code="unknown_source",
                        message=f"{step.id} cites unknown source {source!r}",
                    )
                )

    for step_id, notes in state.research.items():
        for finding in notes.findings:
            for ev in finding.evidence:
                if ev.source_id not in corpus.documents:
                    issues.append(
                        Issue(
                            step_id=notes.step_id,
                            severity="error",
                            code="unknown_source",
                            message=f"{step_id}: evidence cites unknown source {ev.source_id!r}",
                        )
                    )
                elif not corpus.contains_quote(ev.source_id, ev.quote):
                    issues.append(
                        Issue(
                            step_id=notes.step_id,
                            severity="error",
                            code="unverified_quote",
                            message=f"{step_id}: quote not found in {ev.source_id}: "
                            f"{ev.quote[:80]!r}",
                        )
                    )
        for fact in notes.facts:
            if not corpus.contains_quote(fact.source_id, fact.quote):
                issues.append(
                    Issue(
                        step_id=notes.step_id,
                        severity="error",
                        code="unverified_quote",
                        message=f"{step_id}: fact {fact.name} quote not found in {fact.source_id}",
                    )
                )
            elif not _number_in(fact.value, fact.quote):
                issues.append(
                    Issue(
                        step_id=notes.step_id,
                        severity="error",
                        code="fact_not_in_quote",
                        message=f"{step_id}: {fact.name}={fact.value:g} does not appear "
                        "in its quote",
                    )
                )
    return issues
