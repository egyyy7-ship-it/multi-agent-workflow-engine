"""Local knowledge base: Markdown documents, BM25 passage search and numeric fact extraction."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from agentflow.models import Fact

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was "
    "were what when where which who why will with should our we do does".split()
)
# "Label: 12,400", "Label: $6.20", "Label: 31%", "Label: 180 ms", "Label: 1.5 engineer-weeks"
_FACT_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?P<label>[A-Za-z][A-Za-z0-9 ()/'-]{2,80}?):\s*"
    r"(?P<currency>\$)?(?P<value>-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|ms|s|USD|engineer-weeks|weeks|hours|tickets|sessions)?\s*\.?\s*$"
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def fact_name(label: str) -> str:
    """'Hybrid search latency p95' -> 'hybrid_search_latency_p95'."""
    name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    if not name or not name[0].isalpha():
        name = f"f_{name}"
    return name[:64]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Passage:
    source_id: str
    title: str
    text: str
    index: int


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float


class Corpus:
    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("corpus is empty")
        self.documents = {d.id: d for d in documents}
        self.passages: list[Passage] = []
        for doc in documents:
            blocks = [b.strip() for b in re.split(r"\n\s*\n", doc.text) if b.strip()]
            for i, block in enumerate(blocks):
                if not block.startswith("#"):
                    self.passages.append(Passage(doc.id, doc.title, block, i))
        self._tokens = [tokenize(p.text) for p in self.passages]
        self._title_tokens = [set(tokenize(p.title)) for p in self.passages]
        self._df: Counter[str] = Counter()
        for toks in self._tokens:
            self._df.update(set(toks))
        self._avgdl = sum(len(t) for t in self._tokens) / max(1, len(self._tokens))

    @classmethod
    def from_directory(cls, path: Path) -> Corpus:
        docs = []
        for file in sorted(path.glob("*.md")):
            text = file.read_text(encoding="utf-8")
            first = next((ln for ln in text.splitlines() if ln.strip()), file.stem)
            docs.append(Document(file.stem, first.lstrip("# ").strip(), text))
        return cls(docs)

    def title(self, source_id: str) -> str:
        doc = self.documents.get(source_id)
        return doc.title if doc else source_id

    def contains_quote(self, source_id: str, quote: str) -> bool:
        """Verbatim check (whitespace-insensitive) used to catch fabricated evidence."""
        doc = self.documents.get(source_id)
        if doc is None or not quote.strip():
            return False
        normalize = lambda s: " ".join(s.split()).lower()  # noqa: E731
        return normalize(quote) in normalize(doc.text)

    def search(
        self, query: str, top_k: int = 3, k1: float = 1.4, b: float = 0.75
    ) -> list[SearchHit]:
        terms = set(tokenize(query))
        n = len(self.passages)
        scores: dict[int, float] = defaultdict(float)
        for i, toks in enumerate(self._tokens):
            tf = Counter(toks)
            for term in terms & tf.keys():
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denom = tf[term] + k1 * (1 - b + b * len(toks) / self._avgdl)
                scores[i] += idf * tf[term] * (k1 + 1) / denom
        for i in scores:  # small tie-breaking bonus for passages whose document title matches
            scores[i] += 0.2 * len(terms & self._title_tokens[i])
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [SearchHit(self.passages[i], round(s, 4)) for i, s in ranked]

    def facts_in(self, passage: Passage) -> list[Fact]:
        facts = []
        for line in passage.text.splitlines():
            match = _FACT_LINE.match(line)
            if not match:
                continue
            label = match.group("label").strip()
            unit = "USD" if match.group("currency") else match.group("unit")
            facts.append(
                Fact(
                    name=fact_name(label),
                    label=label,
                    value=float(match.group("value").replace(",", "")),
                    unit=unit,
                    source_id=passage.source_id,
                    quote=line.strip().lstrip("-* ").strip(),
                )
            )
        return facts
