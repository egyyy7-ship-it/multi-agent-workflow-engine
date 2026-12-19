"""Typed contracts between agents. Every agent output is validated against these models."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class Calculation(BaseModel):
    """A named arithmetic expression over fact names and earlier calculation names."""

    name: str = Field(description="snake_case result name")
    expression: str = Field(description="arithmetic over fact/calculation names, e.g. a - b")
    unit: str | None = None
    result: float | None = Field(default=None, description="filled in by the engine, not the LLM")

    @field_validator("name")
    @classmethod
    def _snake_case(cls, value: str) -> str:
        if not IDENTIFIER.match(value):
            raise ValueError("name must be snake_case (a-z, 0-9, _), starting with a letter")
        return value


class Step(BaseModel):
    id: str = Field(description="S1, S2, ...")
    title: str
    kind: Literal["research", "compute", "synthesis"]
    instruction: str = ""
    query: str | None = Field(default=None, description="search query (research steps)")
    calculations: list[Calculation] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    acceptance: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    objective: str
    steps: list[Step] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _consistent(self) -> Plan:
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"duplicate step id {step.id}")
            unknown = [d for d in step.depends_on if d not in seen]
            if unknown:
                raise ValueError(f"step {step.id} depends on unknown or later steps: {unknown}")
            if step.kind == "research" and not (step.query or step.title):
                raise ValueError(f"research step {step.id} needs a query")
            seen.add(step.id)
        return self

    def step(self, step_id: str) -> Step:
        return next(s for s in self.steps if s.id == step_id)


class Evidence(BaseModel):
    source_id: str
    quote: str = Field(description="verbatim text from the source")


class Fact(BaseModel):
    name: str
    label: str
    value: float
    unit: str | None = None
    source_id: str
    quote: str

    @field_validator("name")
    @classmethod
    def _snake_case(cls, value: str) -> str:
        if not IDENTIFIER.match(value):
            raise ValueError("fact name must be snake_case")
        return value


class Finding(BaseModel):
    claim: str
    evidence: list[Evidence] = Field(min_length=1)


class ResearchNotes(BaseModel):
    step_id: str
    findings: list[Finding] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)


class StepResult(BaseModel):
    step_id: str
    summary: str
    calculations: list[Calculation] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list, description="source ids")


class Issue(BaseModel):
    step_id: str | None = None
    severity: Literal["error", "warning"]
    code: str = "review"
    message: str
    missing: list[str] = Field(default_factory=list, description="fact names that were not found")


class Review(BaseModel):
    verdict: Literal["approve", "revise"]
    score: float = Field(ge=0, le=1)
    issues: list[Issue] = Field(default_factory=list)
    summary: str = ""


class ReportSection(BaseModel):
    step_id: str
    title: str
    body: str
    citations: list[str] = Field(default_factory=list)


class Report(BaseModel):
    title: str
    objective: str
    recommendation: str
    key_figures: list[Calculation] = Field(default_factory=list)
    sections: list[ReportSection] = Field(default_factory=list)
    sources: dict[str, str] = Field(default_factory=dict, description="source id -> title")
    review_history: list[str] = Field(default_factory=list)


class RunState(BaseModel):
    run_id: str
    question: str
    mode: Literal["offline", "anthropic"] = "offline"
    playbook: str | None = None
    plan: Plan | None = None
    research: dict[str, ResearchNotes] = Field(default_factory=dict)
    results: dict[str, StepResult] = Field(default_factory=dict)
    reviews: list[Review] = Field(default_factory=list)
    pending: list[str] = Field(default_factory=list, description="step ids to (re)run")
    followups: dict[str, list[str]] = Field(
        default_factory=dict, description="step id -> missing fact names to research"
    )
    revisions: int = 0
    report: Report | None = None
    status: Literal["running", "completed", "failed"] = "running"
    error: str | None = None

    def facts(self) -> dict[str, Fact]:
        """All researched facts by name (later research overrides earlier)."""
        merged: dict[str, Fact] = {}
        for notes in self.research.values():
            for fact in notes.facts:
                merged[fact.name] = fact
        return merged
