"""Runtime settings from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from agentflow.llm import AnthropicLLM, LLMClient


@dataclass(frozen=True)
class Settings:
    db_path: Path
    examples_dir: Path
    trace_dir: Path
    llm_mode: str  # auto | anthropic | offline
    anthropic_model: str
    anthropic_effort: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            db_path=Path(os.environ.get("AGENTFLOW_DB", "data/agentflow.sqlite")),
            examples_dir=Path(os.environ.get("AGENTFLOW_EXAMPLES", "examples")),
            trace_dir=Path(os.environ.get("AGENTFLOW_TRACE_DIR", "data/traces")),
            llm_mode=os.environ.get("AGENTFLOW_LLM", "auto"),
            anthropic_model=os.environ.get("AGENTFLOW_ANTHROPIC_MODEL", "claude-opus-5-5"),
            anthropic_effort=os.environ.get("AGENTFLOW_ANTHROPIC_EFFORT", "medium"),
        )

    def make_llm(self, mode: str | None = None) -> LLMClient | None:
        """`auto` uses Claude when credentials are in the environment; otherwise offline agents.
        (After `ant auth login`, choose `anthropic` explicitly - the SDK picks the profile up.)"""
        mode = mode or self.llm_mode
        if mode == "auto":
            has_key = bool(
                os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            )
            mode = "anthropic" if has_key else "offline"
        if mode == "anthropic":
            return AnthropicLLM(model=self.anthropic_model, effort=self.anthropic_effort)
        if mode == "offline":
            return None
        raise ValueError(f"unknown LLM mode: {mode}")
