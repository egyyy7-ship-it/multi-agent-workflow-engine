"""Planner: turns a question into a typed plan of research, compute and synthesis steps."""

from __future__ import annotations

from agentflow.agents.base import AgentContext, structured_call
from agentflow.models import Plan, Step

SYSTEM = """You are the planning agent of a multi-agent research workflow.
Break the user's question into 3-8 steps that other agents will execute:
- research steps: gather facts from the internal knowledge base; give each a focused search query
- compute steps: derive numbers from researched facts (the execution agent writes the formulas)
- exactly one final synthesis step that answers the question
Steps may only depend on earlier steps. Use ids S1, S2, ... in order. Add 1-3 concrete,
checkable acceptance criteria per step. Plan only what the knowledge base can support."""


class Planner:
    name = "planner"

    async def plan(self, question: str, ctx: AgentContext, playbook: Plan | None = None) -> Plan:
        if ctx.llm is not None:
            catalogue = "\n".join(
                f"- {doc.id}: {doc.title}" for doc in ctx.corpus.documents.values()
            )
            prompt = f"Knowledge base documents:\n{catalogue}\n\nQuestion: {question}"
            return await structured_call(ctx, self.name, SYSTEM, prompt, Plan, node="plan")
        if playbook is not None:
            ctx.tracer.emit(
                "plan_source", node="plan", source="playbook", steps=len(playbook.steps)
            )
            return playbook
        return self._offline_plan(question, ctx)

    def _offline_plan(self, question: str, ctx: AgentContext) -> Plan:
        """Without an LLM or playbook: one research step per relevant document, then synthesis."""
        hits = ctx.corpus.search(question, top_k=8)
        seen: list[str] = []
        for hit in hits:
            if hit.passage.source_id not in seen:
                seen.append(hit.passage.source_id)
        steps = [
            Step(
                id=f"S{i}",
                kind="research",
                title=ctx.corpus.title(source_id),
                query=f"{ctx.corpus.title(source_id)} {question}",
                acceptance=["at least one cited finding"],
            )
            for i, source_id in enumerate(seen[:5], start=1)
        ]
        steps.append(
            Step(
                id=f"S{len(steps) + 1}",
                kind="synthesis",
                title="Answer",
                instruction=question,
                depends_on=[s.id for s in steps],
            )
        )
        ctx.tracer.emit("plan_source", node="plan", source="generic", steps=len(steps))
        return Plan(objective=question, steps=steps)
