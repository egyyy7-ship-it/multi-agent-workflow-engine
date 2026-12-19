"""HTTP API + trace viewer. Runs execute as background tasks; state is read from checkpoints, so the
viewer can watch a run progress node by node."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentflow import __version__
from agentflow.examples import load_examples, load_playbook
from agentflow.models import RunState
from agentflow.report import render_markdown
from agentflow.settings import Settings
from agentflow.store import RunStore
from agentflow.tools.corpus import Corpus
from agentflow.workflow import new_run_id, resume_workflow, run_workflow

WEB_DIR = Path(__file__).parent / "web"


class RunRequest(BaseModel):
    example: str = "support-search"
    question: str | None = Field(default=None, min_length=5, max_length=1000)
    mode: Literal["auto", "anthropic", "offline"] | None = None
    chaos: float = Field(default=0.0, ge=0.0, le=0.8)
    seed: int | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = RunStore(settings.db_path)
    examples = load_examples(settings.examples_dir)
    tasks: set[asyncio.Task] = set()
    app = FastAPI(
        title="agentflow",
        version=__version__,
        description="Multi-agent workflow engine with verified outputs and traces.",
    )
    app.state.store = store

    def workspace(name: str):
        example = examples.get(name)
        if example is None:
            raise HTTPException(404, f"unknown example {name!r}")
        playbook = load_playbook(example.playbook_path) if example.playbook_path else None
        return example, Corpus.from_directory(example.corpus_dir), playbook

    def spawn(coro) -> None:
        task = asyncio.create_task(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    @app.get("/api/health")
    def health() -> dict:
        default = "anthropic" if settings.make_llm() is not None else "offline"
        return {
            "status": "ok",
            "version": __version__,
            "default_mode": default,
            "examples": len(examples),
        }

    @app.get("/api/examples")
    def list_examples() -> list[dict]:
        return [
            {
                "name": e.name,
                "title": e.title,
                "question": e.question,
                "playbook": e.playbook_path is not None,
            }
            for e in examples.values()
        ]

    @app.post("/api/runs", status_code=202)
    async def start_run(body: RunRequest) -> dict:
        example, corpus, playbook = workspace(body.example)
        try:
            llm = settings.make_llm(body.mode)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        run_id = new_run_id()
        question = body.question or example.question
        # Register the run before scheduling it, so it is visible immediately.
        store.create_run(
            RunState(
                run_id=run_id,
                question=question,
                playbook=example.name,
                mode="anthropic" if llm else "offline",
            )
        )
        spawn(
            run_workflow(
                question,
                corpus,
                store,
                playbook=playbook,
                playbook_name=example.name,
                llm=llm,
                chaos=body.chaos,
                seed=body.seed,
                run_id=run_id,
                jsonl_dir=settings.trace_dir,
            )
        )
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs")
    def list_runs(limit: int = 50) -> list[dict]:
        return store.list_runs(min(max(limit, 1), 200))

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        checkpoint = store.latest_checkpoint(run_id)
        state = checkpoint[1] if checkpoint else None
        markdown = render_markdown(state.report) if state and state.report else None
        return {"run": run, "state": state.model_dump() if state else None, "markdown": markdown}

    @app.get("/api/runs/{run_id}/events")
    def get_events(run_id: str) -> list[dict]:
        if store.get_run(run_id) is None:
            raise HTTPException(404, f"run {run_id} not found")
        return store.events(run_id)

    @app.post("/api/runs/{run_id}/resume", status_code=202)
    async def resume(run_id: str) -> dict:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        if run["status"] == "running":
            raise HTTPException(409, "run is still running")
        _, corpus, playbook = workspace(run["playbook"] or "support-search")
        llm = settings.make_llm("anthropic" if run["mode"] == "anthropic" else "offline")
        spawn(
            resume_workflow(
                run_id, corpus, store, playbook=playbook, llm=llm, jsonl_dir=settings.trace_dir
            )
        )
        return {"run_id": run_id, "status": "resuming"}

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
