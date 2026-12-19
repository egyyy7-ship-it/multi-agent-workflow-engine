"""LLM access for agents: structured (schema-validated) outputs from Claude.

`AnthropicLLM` uses the official SDK's ``messages.parse(..., output_format=Model)``, which
constrains
the response to the model's JSON schema and returns a validated instance. Opus 5.5 does not accept
forced ``tool_choice``, so structured outputs (not a forced tool) are the right mechanism here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import anthropic
from pydantic import BaseModel

from agentflow.errors import AgentError, TransientError

T = TypeVar("T", bound=BaseModel)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class LLMUsage:
    model: str
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    name: str
    model: str

    async def structured(
        self, *, system: str, prompt: str, schema: type[T]
    ) -> tuple[T, LLMUsage]: ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = 16000,
        use_fallbacks: bool = True,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        # The engine owns retries (they appear in the trace), so the SDK's are turned off.
        self._client = client or anthropic.AsyncAnthropic(max_retries=0, timeout=180.0)

    async def structured(self, *, system: str, prompt: str, schema: type[T]) -> tuple[T, LLMUsage]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
            "output_config": {"effort": self.effort},
        }
        try:
            if self.use_fallbacks:
                response = await self._client.beta.messages.parse(
                    betas=[FALLBACK_BETA], fallbacks="default", **params
                )
            else:
                response = await self._client.messages.parse(**params)
        except (anthropic.RateLimitError, anthropic.InternalServerError) as exc:
            raise TransientError(f"Claude API temporarily unavailable ({exc.status_code})") from exc
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            raise TransientError("could not reach the Claude API") from exc
        except anthropic.APIStatusError as exc:
            raise AgentError(f"Claude API error (HTTP {exc.status_code})") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            raise AgentError("the model declined this request")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise AgentError("the model returned no structured output")
        usage = getattr(response, "usage", None)
        return parsed, LLMUsage(
            model=getattr(response, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )


class Chaos:
    """Fault injection for demos and tests: raises TransientError with the given probability."""

    def __init__(self, rate: float = 0.0, seed: int | None = None) -> None:
        if not 0 <= rate <= 1:
            raise ValueError("chaos rate must be within [0, 1]")
        self.rate = rate
        self._rng = random.Random(seed)

    def maybe_fail(self, label: str) -> None:
        if self.rate and self._rng.random() < self.rate:
            raise TransientError(f"injected fault in {label}")
