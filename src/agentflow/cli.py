"""Command line: run / resume workflows, list runs, serve the API and trace viewer."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from agentflow.examples import load_examples, load_playbook
from agentflow.report import render_markdown
from agentflow.settings import Settings
from agentflow.store import RunStore
from agentflow.tools.corpus import Corpus
from agentflow.workflow import WorkflowOptions, resume_workflow, run_workflow


def _workspace(args: argparse.Namespace, settings: Settings):
    if args.corpus:
        corpus = Corpus.from_directory(Path(args.corpus))
        playbook = load_playbook(Path(args.playbook)) if args.playbook else None
        return corpus, playbook, args.playbook, args.question
    examples = load_examples(settings.examples_dir)
    if args.example not in examples:
        raise SystemExit(
            f"unknown example {args.example!r}; available: {', '.join(examples) or 'none'}"
        )
    ex = examples[args.example]
    playbook = load_playbook(ex.playbook_path) if ex.playbook_path else None
    return Corpus.from_directory(ex.corpus_dir), playbook, ex.name, args.question or ex.question


def _print_result(state) -> int:
    print()
    if state.report is not None:
        print(render_markdown(state.report))
    print(f"run {state.run_id}: {state.status}" + (f" ({state.error})" if state.error else ""))
    return 0 if state.status == "completed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentflow", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--llm", choices=["auto", "anthropic", "offline"], default=None)
        p.add_argument("--chaos", type=float, default=0.0, help="fault-injection rate (0-1)")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--max-revisions", type=int, default=2)
        p.add_argument("--quiet", action="store_true", help="do not stream trace events")

    run = sub.add_parser("run", help="run a workflow")
    run.add_argument("--example", default="support-search")
    run.add_argument("--question")
    run.add_argument("--corpus", help="directory of Markdown documents (instead of --example)")
    run.add_argument("--playbook", help="optional YAML playbook for offline planning")
    common(run)

    resume = sub.add_parser("resume", help="resume a failed or interrupted run")
    resume.add_argument("run_id")
    resume.add_argument("--example", default="support-search")
    resume.add_argument("--corpus")
    resume.add_argument("--playbook")
    resume.add_argument("--question")
    common(resume)

    sub.add_parser("runs", help="list recent runs")
    serve = sub.add_parser("serve", help="start the API and trace viewer")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8800)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    store = RunStore(settings.db_path)

    if args.command == "runs":
        for r in store.list_runs():
            print(f"{r['id']}  {r['status']:<9}  {r['mode']:<9}  {r['question'][:70]}")
        return 0
    if args.command == "serve":
        import uvicorn

        from agentflow.api import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port)
        return 0

    corpus, playbook, playbook_name, question = _workspace(args, settings)
    llm = settings.make_llm(args.llm)
    options = WorkflowOptions(max_revisions=args.max_revisions)
    kwargs = dict(
        playbook=playbook,
        llm=llm,
        chaos=args.chaos,
        seed=args.seed,
        options=options,
        jsonl_dir=settings.trace_dir,
        echo=not args.quiet,
    )
    print(
        f"agentflow {args.command} | mode={'anthropic' if llm else 'offline'} | chaos={args.chaos}"
    )
    if args.command == "run":
        state = asyncio.run(
            run_workflow(question, corpus, store, playbook_name=playbook_name, **kwargs)
        )
    else:
        state = asyncio.run(resume_workflow(args.run_id, corpus, store, **kwargs))
    return _print_result(state)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
