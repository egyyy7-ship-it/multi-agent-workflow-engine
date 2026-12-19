"""Final report: assembled deterministically from verified state (no new claims are introduced)."""

from __future__ import annotations

from agentflow.agents.executor import format_value
from agentflow.models import Calculation, Report, ReportSection, RunState
from agentflow.tools.corpus import Corpus


def compose_report(state: RunState, corpus: Corpus) -> Report:
    assert state.plan is not None
    plan = state.plan
    synthesis = next((s for s in reversed(plan.steps) if s.kind == "synthesis"), None)
    answer = (
        state.results.get(synthesis.id).summary
        if synthesis and synthesis.id in state.results
        else ""
    )
    figures: list[Calculation] = []
    sections: list[ReportSection] = []
    cited: set[str] = set()
    for step in plan.steps:
        if step.kind == "research":
            notes = [n for k, n in state.research.items() if k == step.id]
            lines = []
            for n in notes:
                lines.extend(f"- {f.claim}" for f in n.findings)
                lines.extend(f"- {f.label}: {format_value(f.value, f.unit)}" for f in n.facts)
                cited.update(e.source_id for f in n.findings for e in f.evidence)
                cited.update(f.source_id for f in n.facts)
            sources = sorted(
                {e.source_id for n in notes for f in n.findings for e in f.evidence}
                | {f.source_id for n in notes for f in n.facts}
            )
            sections.append(
                ReportSection(
                    step_id=step.id,
                    title=step.title,
                    body="\n".join(lines) or "No findings.",
                    citations=sources,
                )
            )
        else:
            result = state.results.get(step.id)
            if result is None:
                continue
            figures.extend(c for c in result.calculations if c.result is not None)
            cited.update(result.citations)
            sections.append(
                ReportSection(
                    step_id=step.id,
                    title=step.title,
                    body=result.summary,
                    citations=result.citations,
                )
            )
    # Facts gathered by follow-up research (reviewer-requested) are cited too.
    for key, notes in state.research.items():
        if ":" in key:
            cited.update(f.source_id for f in notes.facts)
    history = [
        f"Review {i}: {r.verdict} (score {r.score:.2f})"
        + ("" if not r.issues else " - " + "; ".join(i.message for i in r.issues[:4]))
        for i, r in enumerate(state.reviews, start=1)
    ]
    return Report(
        title=plan.objective,
        objective=state.question,
        recommendation=answer,
        key_figures=figures,
        sections=sections,
        sources={s: corpus.title(s) for s in sorted(cited) if s in corpus.documents},
        review_history=history,
    )


def render_markdown(report: Report) -> str:
    out = [
        f"# {report.title}",
        "",
        f"**Question:** {report.objective}",
        "",
        "## Answer",
        "",
        report.recommendation or "_No answer was produced._",
        "",
    ]
    if report.key_figures:
        out += ["## Key figures", "", "| Figure | Value | Formula |", "|---|---:|---|"]
        for c in report.key_figures:
            out.append(f"| {c.name} | {format_value(c.result, c.unit)} | `{c.expression}` |")
        out.append("")
    for section in report.sections:
        cites = f" _(sources: {', '.join(section.citations)})_" if section.citations else ""
        out += [f"## {section.step_id}. {section.title}{cites}", "", section.body, ""]
    if report.review_history:
        out += ["## Review history", ""] + [f"- {h}" for h in report.review_history] + [""]
    if report.sources:
        out += ["## Sources", ""] + [f"- `{k}`: {v}" for k, v in report.sources.items()]
    return "\n".join(out).rstrip() + "\n"
