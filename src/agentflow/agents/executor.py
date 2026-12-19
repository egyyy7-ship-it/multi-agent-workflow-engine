"""Executor: carries out compute and synthesis steps.

The LLM may *propose* calculations (as expressions over fact names), but numbers are always produced
by the engine's safe calculator, never by the model. Synthesis turns verified results into an
answer.
"""

from __future__ import annotations

from agentflow.agents.base import AgentContext, structured_call
from agentflow.errors import CalculationError
from agentflow.models import Calculation, RunState, Step, StepResult
from agentflow.tools.calculator import evaluate, variables

COMPUTE_SYSTEM = """You are the execution agent of a multi-agent workflow.
For the compute step, write calculations as arithmetic expressions over the fact names listed (and
names of earlier calculations). Allowed: numbers, names, + - * / ( ) and **. Do not compute results
yourself - the engine evaluates every expression. Give each calculation a snake_case name and a
unit.
Write a one-paragraph summary that refers to calculations by name."""

SYNTHESIS_SYSTEM = """You are the execution agent writing the final answer of a research workflow.
Answer the question in 4-8 sentences using only the verified calculations and cited findings given.
State numbers exactly as given, mention important constraints and trade-offs, and end with a clear
recommendation. List the source ids you relied on in citations."""


class Executor:
    name = "executor"

    async def execute(self, step: Step, state: RunState, ctx: AgentContext) -> StepResult:
        if step.kind == "compute":
            return await self._compute(step, state, ctx)
        return await self._synthesize(step, state, ctx)

    # ---- compute ---------------------------------------------------------------------------------

    def _environment(self, state: RunState, before: str) -> tuple[dict[str, float], dict[str, str]]:
        """Fact values plus results of compute steps earlier in the plan, with their sources."""
        env: dict[str, float] = {}
        origin: dict[str, str] = {}
        for name, fact in state.facts().items():
            env[name] = fact.value
            origin[name] = fact.source_id
        assert state.plan is not None
        for step in state.plan.steps:
            if step.id == before:
                break
            result = state.results.get(step.id)
            for calc in result.calculations if result else []:
                if calc.result is not None:
                    env[calc.name] = calc.result
                    origin[calc.name] = f"calc:{step.id}"
        return env, origin

    async def _compute(self, step: Step, state: RunState, ctx: AgentContext) -> StepResult:
        env, origin = self._environment(state, step.id)
        proposed = list(step.calculations)
        summary = ""
        if not proposed and ctx.llm is not None:
            facts = "\n".join(
                f'- {name} = {f.value:g} {f.unit or ""} (source: {f.source_id}; "{f.quote}")'
                for name, f in state.facts().items()
            )
            earlier = "\n".join(f"- {k} = {v:g}" for k, v in env.items() if k not in state.facts())
            prompt = (
                f"Step {step.id}: {step.title}\n{step.instruction}\n\nFacts:\n{facts}\n\n"
                f"Earlier calculations:\n{earlier or '(none)'}\n\n"
                f"Return a result with step_id={step.id}."
            )
            draft = await structured_call(
                ctx, self.name, COMPUTE_SYSTEM, prompt, StepResult, node="execute", step_id=step.id
            )
            proposed, summary = draft.calculations, draft.summary

        calculations: list[Calculation] = []
        sources: set[str] = set()
        problems: list[str] = []
        for calc in proposed:
            try:
                value = evaluate(calc.expression, env)
            except CalculationError as exc:
                problems.append(f"{calc.name}: {exc}")
                calculations.append(calc.model_copy(update={"result": None}))
                continue
            env[calc.name] = value
            calculations.append(calc.model_copy(update={"result": round(value, 6)}))
            for name in variables(calc.expression):
                src = origin.get(name, "")
                if src and not src.startswith("calc:"):
                    sources.add(src)
            origin[calc.name] = f"calc:{step.id}"
            ctx.tracer.emit(
                "tool_call",
                node="execute",
                tool="calculator",
                step_id=step.id,
                name=calc.name,
                expression=calc.expression,
                result=round(value, 6),
            )
        if not summary:
            done = [
                f"{c.name} = {c.result:,.2f} {c.unit or ''}".strip()
                for c in calculations
                if c.result is not None
            ]
            summary = "Computed " + ("; ".join(done) if done else "no values") + "."
        if problems:
            summary += " Unresolved: " + "; ".join(problems) + "."
        return StepResult(
            step_id=step.id, summary=summary, calculations=calculations, citations=sorted(sources)
        )

    # ---- synthesis -------------------------------------------------------------------------------

    async def _synthesize(self, step: Step, state: RunState, ctx: AgentContext) -> StepResult:
        assert state.plan is not None
        deps = [state.plan.step(d) for d in step.depends_on] or state.plan.steps[:-1]
        figures: list[Calculation] = []
        findings: list[tuple[str, str]] = []
        citations: set[str] = set()
        for dep in deps:
            result = state.results.get(dep.id)
            if result:
                figures.extend(c for c in result.calculations if c.result is not None)
                citations.update(result.citations)
            notes = state.research.get(dep.id)
            if notes:
                for finding in notes.findings[:2]:
                    findings.append((finding.claim, finding.evidence[0].source_id))
                    citations.update(e.source_id for e in finding.evidence)
                for fact in notes.facts:
                    citations.add(fact.source_id)

        if ctx.llm is not None:
            lines = "\n".join(f"- {c.name} = {c.result:,.4g} {c.unit or ''}" for c in figures)
            evidence = "\n".join(f"- {claim} [{src}]" for claim, src in findings)
            prompt = (
                f"Question: {state.question}\nStep {step.id}: {step.title}\n\n"
                f"Verified calculations:\n{lines or '(none)'}\n\n"
                f"Findings:\n{evidence or '(none)'}\n\n"
                f"Return a result with step_id={step.id} and no calculations."
            )
            draft = await structured_call(
                ctx,
                self.name,
                SYNTHESIS_SYSTEM,
                prompt,
                StepResult,
                node="execute",
                step_id=step.id,
            )
            known = set(ctx.corpus.documents)
            return draft.model_copy(
                update={
                    "step_id": step.id,
                    "calculations": [],
                    "citations": [c for c in draft.citations if c in known] or sorted(citations),
                }
            )

        # Offline synthesis: a structured summary of verified results (no free-form reasoning).
        parts = []
        if figures:
            parts.append("Verified results:")
            parts += [
                f"- {_label(c.name)} {format_value(c.result, c.unit)}"
                for c in figures
                if c.result is not None
            ]
        if findings:
            parts.append("Context from the sources:")
            parts += [f"- {claim} [{src}]" for claim, src in findings[:4]]
        parts.append(
            "(Offline mode: results are verified but not interpreted. "
            "Run with Claude for a written recommendation.)"
        )
        return StepResult(step_id=step.id, summary="\n".join(parts), citations=sorted(citations))


def _label(name: str) -> str:
    words = name.replace("_usd", "").replace("_ms", "").replace("_", " ")
    return words[:1].upper() + words[1:] + ":"


def format_value(value: float | None, unit: str | None) -> str:
    """Human-readable number with its unit: $4,305 | 31% | 180 ms | 5.6 points."""
    if value is None:
        return "n/a"
    if unit == "USD":
        return f"${value:,.0f}" if abs(value) >= 100 else f"${value:,.2f}"
    number = f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}".rstrip("0").rstrip(".")
    if unit == "%":
        return f"{number}%"
    return f"{number} {unit}".strip() if unit else number
