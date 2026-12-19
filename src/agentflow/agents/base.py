"""Shared agent plumbing: context, retried calls, and the structured-output repair loop."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agentflow.engine import RetryPolicy
from agentflow.errors import AgentError, TransientError
from agentflow.llm import Chaos, LLMClient
from agentflow.tools.corpus import Corpus
from agentflow.tracing import Tracer

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)


@dataclass
class AgentContext:
    corpus: Corpus
    tracer: Tracer
    llm: LLMClient | None = None
    chaos: Chaos = field(default_factory=Chaos)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    rng: random.Random = field(default_factory=random.Random)
    max_repairs: int = 2


async def with_retries(
    ctx: AgentContext,
    label: str,
    fn: Callable[[], Awaitable[T]],
    node: str | None = None,
    step_id: str | None = None,
) -> T:
    """Run one tool/LLM call, retrying transient failures with backoff. Retries are traced."""
    for attempt in range(1, ctx.retry.max_attempts + 1):
        try:
            ctx.chaos.maybe_fail(label)
            return await fn()
        except TransientError as exc:
            if attempt == ctx.retry.max_attempts:
                raise
            delay = ctx.retry.delay(attempt, ctx.rng)
            ctx.tracer.emit(
                "retry",
                node=node,
                call=label,
                step_id=step_id,
                attempt=attempt,
                error=str(exc),
                delay_ms=round(delay * 1000),
            )
            await ctx.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


async def structured_call(
    ctx: AgentContext,
    agent: str,
    system: str,
    prompt: str,
    schema: type[M],
    node: str | None = None,
    step_id: str | None = None,
) -> M:
    """Ask the LLM for a `schema` instance. If validation fails (e.g. a cross-field rule such as
    'steps may only depend on earlier steps'), the error is fed back and the call repeated."""
    if ctx.llm is None:
        raise AgentError(f"{agent}: no LLM configured")
    llm = ctx.llm
    feedback = ""
    for repair in range(ctx.max_repairs + 1):
        full_prompt = prompt + feedback
        started = time.perf_counter()
        try:
            result, usage = await with_retries(
                ctx,
                f"llm:{agent}",
                lambda p=full_prompt: llm.structured(system=system, prompt=p, schema=schema),
                node=node,
                step_id=step_id,
            )
        except ValidationError as exc:
            ctx.tracer.emit(
                "validation_error",
                node=node,
                agent=agent,
                step_id=step_id,
                repair=repair,
                error=_short(exc),
            )
            feedback = (
                "\n\nYour previous answer failed validation with these errors. "
                f"Return a corrected answer.\n{_short(exc)}"
            )
            continue
        ctx.tracer.emit(
            "llm_call",
            node=node,
            agent=agent,
            step_id=step_id,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return result
    raise AgentError(f"{agent}: output still invalid after {ctx.max_repairs} repair attempts")


def _short(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:6])
