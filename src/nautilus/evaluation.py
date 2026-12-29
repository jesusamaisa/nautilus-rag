"""Question set and retrieval metrics."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nautilus.chunking import Span
from nautilus.config import QUESTIONS
from nautilus.parsing import Document

TYPES = ("direct", "multi_document", "comparison", "unanswerable")
METRICS = ("recall@1", "recall@5", "recall@8", "recall@10", "mrr", "ndcg@10", "paper_recall@5")


@dataclass(frozen=True)
class Evidence:
    """One fact the answer needs, with every place that is known to state it."""

    places: tuple[tuple[str, str], ...]  # (paper id, exact quote)


@dataclass(frozen=True)
class Question:
    """A question in both languages with its gold evidence and a short reference answer."""

    id: str
    type: str
    split: str
    en: str
    tr: str
    answer: str = ""
    evidence: tuple[Evidence, ...] = field(default=())

    def text(self, language: str) -> str:
        """The question in one language."""
        return self.en if language == "en" else self.tr


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    """Read ``evaluation/questions.jsonl``."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        evidence = tuple(
            Evidence(tuple((p["paper"], p["quote"]) for p in item)) for item in row["evidence"]
        )
        out.append(Question(**{**row, "evidence": evidence}))
    return out


def find_quote(document: Document, quote: str) -> Span | None:
    """Position of a quote; line breaks and repeated spaces do not matter."""
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    match = re.search(pattern, document.text)
    return match.span() if match else None


@dataclass(frozen=True)
class Target:
    """Gold evidence of one question as text positions."""

    facts: tuple[tuple[tuple[str, int, int], ...], ...]

    @property
    def papers(self) -> list[set[str]]:
        """Papers that can supply each fact."""
        return [{paper for paper, _, _ in fact} for fact in self.facts]


def locate(question: Question, documents: dict[str, Document]) -> Target:
    """Resolve the quotes of a question; a quote that is not in the paper is an error."""
    facts = []
    for evidence in question.evidence:
        places = []
        for paper, quote in evidence.places:
            span = find_quote(documents[paper], quote)
            if span is None:
                raise ValueError(f"{question.id}: quote not found in {paper}: {quote[:60]}")
            places.append((paper, *span))
        facts.append(tuple(places))
    return Target(tuple(facts))


def supports(chunk: tuple[str, int, int], place: tuple[str, int, int]) -> bool:
    """Whether a passage contains at least half of a gold quote."""
    if chunk[0] != place[0]:
        return False
    shared = min(chunk[2], place[2]) - max(chunk[1], place[1])
    return shared >= 0.5 * (place[2] - place[1])


def fact_ranks(ranked: Sequence[tuple[str, int, int]], target: Target) -> list[float]:
    """Position (from 1) at which each needed fact first appears; infinity when it never does."""
    ranks = []
    for fact in target.facts:
        hits = (
            i for i, chunk in enumerate(ranked, 1) if any(supports(chunk, place) for place in fact)
        )
        ranks.append(next(hits, np.inf))
    return ranks


def score(ranked: Sequence[tuple[str, int, int]], target: Target) -> dict[str, float]:
    """Retrieval metrics of one question."""
    ranks = np.array(fact_ranks(ranked, target))
    papers = [chunk[0] for chunk in ranked]
    ideal = sum(1 / np.log2(i + 1) for i in range(1, min(len(ranks), 10) + 1))
    # Facts found in the same passage share a rank; give them successive places for nDCG.
    gains = sum(
        1 / np.log2(max(rank, place) + 1)
        for place, rank in enumerate(np.sort(ranks), 1)
        if rank <= 10
    )
    return {
        "recall@1": float((ranks <= 1).mean()),
        "recall@5": float((ranks <= 5).mean()),
        "recall@8": float((ranks <= 8).mean()),
        "recall@10": float((ranks <= 10).mean()),
        "mrr": float(1 / ranks.min()) if np.isfinite(ranks.min()) else 0.0,
        "ndcg@10": float(gains / ideal),
        "paper_recall@5": float(np.mean([bool(p & set(papers[:5])) for p in target.papers])),
    }


def recall_within(
    ranked: Sequence[tuple[str, int, int]], tokens: Sequence[int], target: Target, budget: int
) -> float:
    """Share of facts found when the passages must fit into a fixed number of tokens.

    Recall at five favours long passages, because five of them hold more text. The language model
    has a fixed context, so chunk sizes are compared at an equal number of tokens.
    """
    used, kept = 0, []
    for chunk, n in zip(ranked, tokens, strict=True):
        if used + n > budget:
            break
        used += n
        kept.append(chunk)
    return float(np.isfinite(fact_ranks(kept, target)).mean())


def bootstrap(
    values: np.ndarray, statistic: Callable[..., np.ndarray] = np.mean, rounds: int = 10_000
) -> list[float]:
    """95% interval over questions."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(values), size=(rounds, len(values)))
    low, high = np.percentile(statistic(values[picks], axis=1), [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]
