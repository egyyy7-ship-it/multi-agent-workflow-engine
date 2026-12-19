# agentflow: multi-agent workflow engine

A typed, observable multi-agent workflow engine. A **planner** breaks a question into steps, a
**researcher** gathers evidence from a knowledge base, an **executor** computes and synthesises,
and a **reviewer** verifies the work and sends specific steps back until it holds up. Every step,
LLM call, tool call, retry and checkpoint is traced, and failed runs resume where they stopped.

[![CI](https://github.com/egyyy7-ship-it/multi-agent-workflow-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/egyyy7-ship-it/multi-agent-workflow-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![Run viewer: timeline, plan, review history and verified figures](docs/screenshots/run-viewer.png)

> The screenshot shows a real run in **offline mode** with 35% injected faults. The first review
> found a missing fact; the workflow researched it, recomputed the affected steps, and the second
> review approved. With an Anthropic API key, Claude plays the four agent roles.

## Why

Multi-agent demos often amount to several chat prompts with different names. Production agent
work needs more: a clear division of responsibility, typed contracts between agents, a way to
check the output, recovery from flaky calls, and a record of what happened. agentflow
implements those mechanics in a small, readable codebase.

**The core principle: the LLM proposes, deterministic tools verify.** Models write calculation
*expressions*, but a safe calculator produces every number. Evidence quotes are checked verbatim
against the cited source before the reviewer approves anything.

## Features

- **Four agents with distinct jobs and typed outputs (Pydantic):**
  - Planner → `Plan`: steps with kinds, dependencies and acceptance criteria.
  - Researcher → `ResearchNotes`: findings with verbatim evidence, plus numeric facts.
  - Executor → `StepResult`: calculations and summaries.
  - Reviewer → `Review`: a verdict and issues tied to specific steps.
- **A graph engine.** Nodes with conditional edges, a step limit, a **checkpoint after every node**
  in SQLite, and `resume` from the last good state.
- **A verification-driven feedback loop.** The reviewer runs deterministic checks every iteration:
  - quotes appear verbatim in their sources;
  - cited sources exist;
  - fact values appear in their quotes;
  - every calculation recomputes;
  - no step was skipped.

  Issues send only the affected steps, and everything downstream of them, back for rework.
  Facts reported missing become targeted follow-up research.
- **Structured outputs with Claude.** Each agent calls `messages.parse(..., output_format=Model)`
  through the official Anthropic SDK (`claude-opus-5-5`, configurable effort, server-side refusal
  fallback). A repair loop feeds validation errors back to the model.
- **Resilience.** Call-level and node-level retries with exponential backoff and full jitter.
  Transient vs. permanent error classification. **Fault injection** (`--chaos 0.3`) to prove it.
- **Concurrency.** Research steps run in parallel under a semaphore.
- **Observability.** Structured trace events in SQLite and JSONL; a run viewer with an execution
  timeline, plan status, review history and the verified report.
- **Offline mode.** Deterministic agents (playbook planning, BM25 retrieval, pattern-based fact
  extraction, template synthesis), so the engine, tests, CI and demo need no API key.

## Architecture

```mermaid
flowchart LR
    P[plan<br/><i>Planner</i>] --> R[research<br/><i>Researcher × N, parallel</i>]
    R --> E[execute<br/><i>Executor</i>]
    E --> V{review<br/><i>Reviewer + checks</i>}
    V -->|approve| RP[report]
    V -->|issues| RV[revise<br/>affected steps + follow-ups]
    RV --> R
    RP --> END((end))
    subgraph Tools
        S[BM25 search over corpus]
        C[safe calculator]
    end
    R -.-> S
    E -.-> C
    V -.-> C
```

| Module | Responsibility |
|---|---|
| `agentflow/engine.py` | Typed graph: nodes, conditional edges, retries, checkpoints, resume |
| `agentflow/workflow.py` | The research workflow graph and its revise loop |
| `agentflow/agents/` | Planner, Researcher, Executor, Reviewer, deterministic verification |
| `agentflow/llm.py` | Claude client (structured outputs, error classification), fault injection |
| `agentflow/tools/` | Corpus with BM25 search and fact extraction; AST-based safe calculator |
| `agentflow/store.py`, `tracing.py` | SQLite persistence for runs, checkpoints and events; JSONL traces |
| `agentflow/api.py`, `web/` | FastAPI service and the dependency-free run viewer |

### Design decisions

- **Why not LangGraph?** The engine is under 200 lines on purpose: the orchestration is the subject
  of this project, so it is explicit and fully tested. The same graph maps directly onto
  LangGraph (`StateGraph`, conditional edges, checkpointer) if a team standardises on it.
- **Retrieve, then extract.** The researcher retrieves passages first, then asks the model to
  extract from *those passages only*. It is cheaper and easier to verify than an open-ended tool loop.
- **Structured outputs instead of forced tool calls.** Claude Opus 5.5 rejects forced
  `tool_choice`; `output_format` constrains the response to the schema instead.
- **Honest limits.** When the revision budget runs out, the run completes with the last review's
  verdict recorded (for example `revise`) rather than claiming success.

## Quick start

**Requirements:** Python 3.11+.

```bash
git clone https://github.com/egyyy7-ship-it/multi-agent-workflow-engine.git
cd multi-agent-workflow-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

agentflow run --example support-search --llm offline            # streams the trace, prints the report
agentflow run --example support-search --llm offline --chaos 0.3 --seed 3
agentflow runs                                                   # list runs
agentflow resume <run_id>                                        # continue a failed run
agentflow serve                                                  # run viewer at http://127.0.0.1:8800
```

Your own knowledge base: `agentflow run --corpus path/to/markdown --question "..."`. Add
`--playbook plan.yaml` for a fixed offline plan; see [`examples/support-search`](examples/support-search).

### Using Claude

Sign in with the Anthropic CLI (`ant auth login`) and pass `--llm anthropic`, or set
`ANTHROPIC_API_KEY` (with `AGENTFLOW_LLM=auto`, the default, a key in the environment switches
Claude on). Model and effort: `AGENTFLOW_ANTHROPIC_MODEL` (default `claude-opus-5-5`),
`AGENTFLOW_ANTHROPIC_EFFORT` (default `medium`).

### Docker

```bash
docker compose up --build    # http://127.0.0.1:8800
```

## The example

[`examples/support-search`](examples/support-search) is a fictional business case: should a help
center adopt hybrid search? Five short documents hold support metrics, an A/B test, a latency
budget, a deflection model and two implementation options. The playbook deliberately has no step
that researches the deflection model. The reviewer catches the missing fact
(`deflection_points_per_search_success_point`), the workflow researches it, and the second review
approves. Resulting figures: +14 points of search success, +5.6 points of deflection, about
694 fewer tickets and about $4,305 saved per month. The pgvector option comes out ahead on both
net benefit and effort.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Version, default agent mode, example count |
| `GET` | `/api/examples` | Available example workspaces |
| `POST` | `/api/runs` | Start a run: `{"example", "question"?, "mode"?, "chaos"?, "seed"?}` → `202 {run_id}` |
| `GET` | `/api/runs` | Recent runs |
| `GET` | `/api/runs/{id}` | Run status, latest checkpointed state, Markdown report |
| `GET` | `/api/runs/{id}/events` | Full trace (node, LLM, tool, retry, review, checkpoint events) |
| `POST` | `/api/runs/{id}/resume` | Resume a failed run from its last checkpoint |

OpenAPI docs are served at `/docs`.

## Testing

```bash
pytest --cov      # 43 tests, ~96% line coverage
ruff check src tests scripts
```

Covered:

- **Calculator safety:** calls, attributes, subscripts, comprehensions and huge exponents are rejected.
- **Corpus:** fact extraction, ranking and quote checks.
- **Plan validation.**
- **Engine:** routing, retries with backoff, clean failure, resume, step limit.
- **Agents, offline and with a fake LLM:**
  - follow-up research;
  - the executor discarding a model's wrong arithmetic;
  - verification catching fabricated quotes, unknown sources, mismatched numbers and missing facts;
  - the repair loop.
- **The Claude wrapper:** request shape, fallbacks, error classification and refusals, with the SDK client faked.
- **End to end:** the revise-then-approve run, chaos absorbed by retries, resume after a failed run, the revision budget.
- **The HTTP API.**

## Screenshots

| Execution timeline (hover detail) | Dark mode |
|---|---|
| ![Timeline tooltip](docs/screenshots/timeline-tooltip.png) | ![Run viewer in dark mode](docs/screenshots/run-viewer-dark.png) |

Reproduce them with [`scripts/capture_screenshots.py`](scripts/capture_screenshots.py).

## Security considerations

- **No arbitrary code execution.** Model-written formulas go through an AST whitelist: numbers,
  names and arithmetic only.
- **Sources are data, never instructions.** Prompts tell every agent to use only the provided
  passages, and quotes are verified verbatim.
- **Credentials come only from the environment** (`.env` is git-ignored). Traces record metadata
  (agent, step, model, token counts, timings, search queries, formulas and results), never prompts
  or credentials.
- **The run viewer** renders all model and document text with DOM text nodes (no `innerHTML`).
- **No authentication.** The API is unauthenticated (single-user tool); put it behind an
  authenticating proxy before exposing it.

## Known limitations

- **Offline mode verifies, it does not reason.** The planner follows a playbook (or a generic
  research-per-document plan), and the answer lists verified results without interpretation.
- **Fact extraction is limited offline.** It covers `Label: value` lines; prose numbers need the LLM researcher.
- **Single process.** Runs execute in-process; a queue (e.g. Redis/Celery) would be needed to scale out workers.
- **No cost budget yet.** Per-run token usage is traced, but there is no cost limit.

## Roadmap

- Token and cost budgets per run, enforced by the engine
- Human-in-the-loop approval node (pause and resume on an external signal)
- Evaluation harness: answer correctness and citation faithfulness across a question set
- Streaming progress to the viewer over server-sent events

## License

[MIT](LICENSE). The example documents are fictional and were written for this project.
