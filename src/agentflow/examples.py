"""Example workspaces: a corpus directory, a question and (optionally) a declarative playbook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from agentflow.models import Plan


@dataclass(frozen=True)
class Example:
    name: str
    title: str
    question: str
    corpus_dir: Path
    playbook_path: Path | None


def load_playbook(path: Path) -> Plan:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Plan.model_validate({"objective": data["objective"], "steps": data["steps"]})


def load_examples(root: Path) -> dict[str, Example]:
    examples: dict[str, Example] = {}
    if not root.is_dir():
        return examples
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        meta_file = folder / "example.yaml"
        if not meta_file.exists() or not (folder / "corpus").is_dir():
            continue
        meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        playbook = folder / meta["playbook"] if meta.get("playbook") else None
        examples[folder.name] = Example(
            name=folder.name,
            title=meta["title"],
            question=meta["question"],
            corpus_dir=folder / "corpus",
            playbook_path=playbook,
        )
    return examples
