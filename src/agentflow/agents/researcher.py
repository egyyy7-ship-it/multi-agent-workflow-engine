"""Researcher: searches the knowledge base and records findings and numeric facts with evidence."""

from __future__ import annotations

import time

from agentflow.agents.base import AgentContext, structured_call, with_retries
from agentflow.models import Evidence, Finding, ResearchNotes, Step
from agentflow.tools.corpus import SearchHit, tokenize

SYSTEM = """You are the research agent of a multi-agent workflow.
Using ONLY the passages provided, record:
- findings: claims relevant to the step, each with one or more evidence items whose quote is
  copied verbatim from a passage and whose source_id is that passage's source id
- facts: every relevant numeric value, with a snake_case name derived from its label, the number,
  its unit, the source_id and the verbatim line it came from
Never invent sources, quotes or numbers. If the passages do not answer the step, return no
findings rather than guessing."""


class Researcher:
    name = "researcher"

    async def research(
        self,
        step: Step,
        ctx: AgentContext,
        missing: list[str] | None = None,
        top_k: int = 3,
    ) -> ResearchNotes:
        query = step.query or f"{step.title} {step.instruction}"
        if missing:  # follow-up research for facts the reviewer reported as missing
            query = " ".join(name.replace("_", " ") for name in missing)
        hits = await self._search(query, step.id, ctx, top_k)
        if ctx.llm is not None:
            passages = "\n\n".join(
                f'<passage source_id="{h.passage.source_id}" title="{h.passage.title}">\n'
                f"{h.passage.text}\n</passage>"
                for h in hits
            )
            focus = f"\nFocus on these missing facts: {', '.join(missing)}" if missing else ""
            prompt = (
                f"Step {step.id}: {step.title}\n{step.instruction}{focus}\n\n"
                f"Passages:\n{passages}\n\nReturn notes with step_id={step.id}."
            )
            notes = await structured_call(
                ctx, self.name, SYSTEM, prompt, ResearchNotes, node="research", step_id=step.id
            )
            return notes.model_copy(update={"step_id": step.id})
        return self._extract(step, hits, ctx, query)

    async def _search(
        self, query: str, step_id: str, ctx: AgentContext, top_k: int
    ) -> list[SearchHit]:
        async def call() -> list[SearchHit]:
            return ctx.corpus.search(query, top_k=top_k)

        started = time.perf_counter()
        hits = await with_retries(ctx, "tool:search", call, node="research", step_id=step_id)
        ctx.tracer.emit(
            "tool_call",
            node="research",
            tool="search",
            step_id=step_id,
            query=query,
            results=[f"{h.passage.source_id}#{h.passage.index}" for h in hits],
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return hits

    def _extract(
        self, step: Step, hits: list[SearchHit], ctx: AgentContext, query: str
    ) -> ResearchNotes:
        """Offline extraction: numeric facts from 'Label: value' lines (all facts of the best
        passage; from lower-ranked passages only facts whose label mostly matches the query) and
        the leading prose sentence of each passage as a finding, quoted verbatim."""
        findings: list[Finding] = []
        facts = []
        wanted = set(tokenize(query))
        for rank, hit in enumerate(hits):
            passage = hit.passage
            for fact in ctx.corpus.facts_in(passage):
                label_terms = set(tokenize(fact.label))
                if rank == 0 or len(label_terms & wanted) > 0.5 * max(1, len(label_terms)):
                    facts.append(fact)
            prose = [
                ln.strip()
                for ln in passage.text.splitlines()
                if ln.strip() and not ctx.corpus.facts_in(_line(passage, ln))
            ]
            if prose:
                sentence = prose[0].split(". ")[0].rstrip(".") + "."
                findings.append(
                    Finding(
                        claim=sentence,
                        evidence=[Evidence(source_id=passage.source_id, quote=sentence)],
                    )
                )
        unique_facts = {f.name: f for f in facts}
        return ResearchNotes(step_id=step.id, findings=findings, facts=list(unique_facts.values()))


def _line(passage, line: str):
    """A one-line passage view, so fact detection can be applied line by line."""
    return type(passage)(passage.source_id, passage.title, line, passage.index)
