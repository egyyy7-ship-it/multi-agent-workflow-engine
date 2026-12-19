from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentflow.agents import AgentContext
from agentflow.examples import load_playbook
from agentflow.llm import Chaos, LLMUsage
from agentflow.store import RunStore
from agentflow.tools.corpus import Corpus
from agentflow.tracing import Tracer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "support-search"


@pytest.fixture
def corpus() -> Corpus:
    return Corpus.from_directory(EXAMPLE / "corpus")


@pytest.fixture
def playbook():
    return load_playbook(EXAMPLE / "playbook.yaml")


@pytest.fixture
def store() -> RunStore:
    return RunStore(":memory:")


async def no_sleep(_: float) -> None:
    return None


@pytest.fixture
def ctx(corpus) -> AgentContext:
    return AgentContext(corpus=corpus, tracer=Tracer("run_test"), chaos=Chaos(0), sleep=no_sleep)


class FakeLLM:
    """Returns queued responses per schema name; records every prompt."""

    name = "fake"
    model = "fake-model"

    def __init__(self, responses: dict[str, list[Any]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def structured(self, *, system: str, prompt: str, schema):
        self.calls.append({"system": system, "prompt": prompt, "schema": schema.__name__})
        queue = self.responses[schema.__name__]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        value = item if isinstance(item, schema) else schema.model_validate(item)
        return value, LLMUsage(self.model, 100, 20)
