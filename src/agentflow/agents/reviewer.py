"""Reviewer: approves the work or sends specific steps back, combining deterministic verification
with (optionally) an LLM's qualitative review."""

from __future__ import annotations

from agentflow.agents.base import AgentContext, structured_call
from agentflow.agents.verification import verify
from agentflow.models import Issue, Review, RunState

SYSTEM = """You are the reviewer agent of a multi-agent research workflow.
Judge whether the work answers the question correctly and completely. An automated verification
report is included: treat its errors as confirmed. Add issues only for real problems (a missing
consideration, a conclusion not supported by the figures, an unaddressed constraint), each tied to
a step id. Use severity "error" only when the answer would be wrong or misleading."""


class Reviewer:
    name = "reviewer"

    async def review(self, state: RunState, ctx: AgentContext) -> Review:
        issues = verify(state, ctx.corpus)
        llm_summary = ""
        if ctx.llm is not None and state.plan is not None:
            results = "\n".join(
                f"- {sid}: {r.summary} | "
                + ", ".join(f"{c.name}={c.result}" for c in r.calculations)
                for sid, r in state.results.items()
            )
            checks = (
                "\n".join(f"- [{i.severity}] {i.step_id}: {i.message}" for i in issues) or "- none"
            )
            prompt = (
                f"Question: {state.question}\nPlan: "
                + "; ".join(f"{s.id} {s.title}" for s in state.plan.steps)
                + f"\n\nResults:\n{results}\n\nAutomated verification:\n{checks}"
            )
            llm_review = await structured_call(
                ctx, self.name, SYSTEM, prompt, Review, node="review"
            )
            known = {s.id for s in state.plan.steps}
            issues.extend(
                i.model_copy(update={"code": "llm_review"})
                for i in llm_review.issues
                if i.step_id is None or i.step_id in known
            )
            llm_summary = llm_review.summary

        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]
        score = max(0.0, 1.0 - 0.25 * len(errors) - 0.05 * len(warnings))
        verdict = "revise" if errors else "approve"
        summary = llm_summary or (
            "All checks passed."
            if not issues
            else f"{len(errors)} error(s), {len(warnings)} warning(s)."
        )
        return Review(verdict=verdict, score=round(score, 2), issues=issues, summary=summary)


def steps_to_revise(review: Review) -> tuple[set[str], dict[str, list[str]]]:
    """Step ids that need rework, plus missing facts to research per step."""
    steps: set[str] = set()
    followups: dict[str, list[str]] = {}
    for issue in review.issues:
        if issue.severity != "error" or issue.step_id is None:
            continue
        steps.add(issue.step_id)
        if issue.code == "missing_facts":
            followups.setdefault(issue.step_id, []).extend(issue.missing)
    return steps, followups


__all__ = ["Issue", "Reviewer", "steps_to_revise"]
