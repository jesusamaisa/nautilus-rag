"""Retrieval experiments.

Everything is chosen on the development questions; the test questions are only used for the final
comparison of the pipeline stages.
"""

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nautilus import evaluation
from nautilus.bm25 import BM25
from nautilus.chunking import METHODS, Chunk
from nautilus.config import REPORTS, settings
from nautilus.corpus import load_manifest
from nautilus.evaluation import METRICS, Question, Target
from nautilus.fusion import reciprocal_rank_fusion, top
from nautilus.models import RERANKER, Reranker
from nautilus.pipeline import (
    cached_vectors,
    cut_corpus,
    embedder,
    load_documents,
    passage_text,
)

DEPTH = 50  # passages every search returns
RERANKED = 30  # of these, how many the cross-encoder reads
BUDGET = 2048  # tokens of passages, for comparing passage sizes
LANGUAGES = ("en", "tr")
Rankings = dict[str, list[int]]  # question id -> passage numbers, best first


@dataclass
class Index:
    """One way of cutting the papers, with the vectors of one model."""

    chunks: list[Chunk]
    texts: list[str]
    vectors: np.ndarray
    bm25: BM25
    model: str

    @property
    def spans(self) -> list[tuple[str, int, int]]:
        """Passages as text positions."""
        return [(c.doc, c.start, c.end) for c in self.chunks]

    def token_counts(self) -> list[int]:
        """Length of every passage."""
        tokenizer = embedder(self.model).tokenizer
        encoded = tokenizer([c.text for c in self.chunks], add_special_tokens=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]


def build(method: str, size: int, overlap: int, model: str, titles: bool = True) -> Index:
    """Cut and embed the corpus."""
    papers = {p.id: p for p in load_manifest()}
    chunks = cut_corpus(method, size, overlap)
    texts = [passage_text(papers[c.doc], c) if titles else c.text for c in chunks]
    vectors = cached_vectors(model, texts, lambda t: embedder(model).passages(t))
    return Index(chunks, texts, vectors, BM25(texts), model)


def dense(index: Index, questions: Sequence[Question], language: str) -> Rankings:
    """Search by meaning."""
    texts = [q.text(language) for q in questions]
    scores = embedder(index.model).queries(texts) @ index.vectors.T
    return {q.id: top(row, DEPTH) for q, row in zip(questions, scores, strict=True)}


def keyword(index: Index, questions: Sequence[Question], language: str) -> Rankings:
    """Search by words."""
    return {q.id: top(index.bm25.scores(q.text(language)), DEPTH, 0.0) for q in questions}


def fuse(*runs: Rankings, weights: Sequence[float] | None = None) -> Rankings:
    """Merge searches by rank."""
    return {
        key: reciprocal_rank_fusion([r[key] for r in runs], weights=weights)[:DEPTH]
        for key in runs[0]
    }


class CachedReranker:
    """Cross-encoder whose scores survive between runs."""

    def __init__(self) -> None:
        """Open the cache; the model itself loads on first use."""
        self.path = settings.cache_dir / "reranker.json"
        self.scores: dict[str, float] = {}
        if self.path.exists():
            self.scores = json.loads(self.path.read_text())
        self.model: Reranker | None = None

    @staticmethod
    def _key(question: str, passage: str) -> str:
        return hashlib.sha256(f"{RERANKER[1]}\0{question}\0{passage}".encode()).hexdigest()[:24]

    def score(self, question: str, passages: Sequence[str]) -> np.ndarray:
        """Relevance of every passage."""
        keys = [self._key(question, p) for p in passages]
        todo = [i for i, key in enumerate(keys) if key not in self.scores]
        if todo:
            self.model = self.model or Reranker()
            for i, value in zip(
                todo, self.model.scores(question, [passages[i] for i in todo]), strict=True
            ):
                self.scores[keys[i]] = float(value)
        return np.array([self.scores[key] for key in keys])

    def save(self) -> None:
        """Write the cache."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.scores))


def rerank(
    index: Index,
    questions: Sequence[Question],
    language: str,
    run: Rankings,
    model: CachedReranker,
    depth: int = RERANKED,
) -> Rankings:
    """Reorder the first passages of a ranking with the cross-encoder."""
    out = {}
    for q in questions:
        rows = run[q.id][:depth]
        scores = model.score(q.text(language), [index.texts[r] for r in rows])
        out[q.id] = [rows[i] for i in top(scores, len(rows))] + run[q.id][depth:]
    model.save()
    return out


def per_question(
    index: Index, targets: dict[str, Target], run: Rankings
) -> dict[str, dict[str, float]]:
    """All metrics of every question that has an answer in the papers."""
    spans = index.spans
    return {key: evaluation.score([spans[r] for r in run[key]], t) for key, t in targets.items()}


def within_budget(index: Index, targets: dict[str, Target], run: Rankings) -> float:
    """Mean share of facts inside the token budget."""
    spans, tokens = index.spans, index.token_counts()
    return float(
        np.mean(
            [
                evaluation.recall_within(
                    [spans[r] for r in run[key]], [tokens[r] for r in run[key]], target, BUDGET
                )
                for key, target in targets.items()
            ]
        )
    )


def means(rows: dict[str, dict[str, float]]) -> dict[str, float]:
    """Average over questions."""
    return {m: round(float(np.mean([r[m] for r in rows.values()])), 4) for m in METRICS}


def select(split: str) -> tuple[list[Question], dict[str, Target]]:
    """Answerable questions of one split with their gold passages."""
    documents = load_documents()
    questions = [q for q in evaluation.load_questions() if q.split == split and q.evidence]
    return questions, {q.id: evaluation.locate(q, documents) for q in questions}


def save(name: str, data: Any) -> Path:
    """Write a report."""
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def chunking_report(model: str = "bge-m3") -> list[dict[str, Any]]:
    """Compare cutting methods and passage sizes on the development questions."""
    questions, targets = select("dev")
    setups = [(m, 512, 0 if m == "semantic" else 64) for m in METHODS]
    setups += [("recursive", s, s // 8) for s in (128, 256, 768, 1024)]
    rows = []
    for method, size, overlap in setups:
        index = build(method, size, overlap, model)
        row: dict[str, Any] = {
            "method": method,
            "size": size,
            "overlap": overlap,
            "passages": len(index.chunks),
            "mean_tokens": round(float(np.mean(index.token_counts()))),
        }
        for language in LANGUAGES:
            run = dense(index, questions, language)
            row[language] = means(per_question(index, targets, run))
            row[language]["recall_in_budget"] = round(within_budget(index, targets, run), 4)
        rows.append(row)
    save("chunking", {"split": "dev", "questions": len(questions), "budget": BUDGET, "rows": rows})
    return rows


def search_report(setup: tuple[str, int, int], models: Sequence[str], best: str) -> dict[str, Any]:
    """Compare every search method in both languages, on both splits."""
    reranker = CachedReranker()
    report: dict[str, Any] = {"setup": setup, "embedding": best}
    for split in ("dev", "test"):
        questions, targets = select(split)
        block: dict[str, Any] = {"questions": len(questions)}
        for language in LANGUAGES:
            runs: dict[str, dict[str, dict[str, float]]] = {}
            for model in models:
                index = build(*setup, model)
                found = dense(index, questions, language)
                runs[f"dense {model}"] = per_question(index, targets, found)
                if model == best:
                    main, meaning = index, found
            words = keyword(main, questions, language)
            both = fuse(words, meaning)
            runs["bm25"] = per_question(main, targets, words)
            runs["hybrid"] = per_question(main, targets, both)
            for name, run in (("dense", meaning), ("hybrid", both)):
                ordered = rerank(main, questions, language, run, reranker)
                runs[f"{name} + rerank"] = per_question(main, targets, ordered)
            block[language] = summarise(runs, f"dense {best}")
        report[split] = block
    save("search", report)
    return report


def summarise(runs: dict[str, dict[str, dict[str, float]]], baseline: str) -> dict[str, Any]:
    """Means, intervals, and the paired difference of each run from the baseline."""
    out = {}
    for name, rows in runs.items():
        entry: dict[str, Any] = {"mean": means(rows), "interval": {}, "minus_baseline": {}}
        for metric in ("recall@5", "mrr"):
            values = np.array([rows[key][metric] for key in rows])
            other = np.array([runs[baseline][key][metric] for key in rows])
            entry["interval"][metric] = evaluation.bootstrap(values)
            entry["minus_baseline"][metric] = [
                round(float((values - other).mean()), 4),
                *evaluation.bootstrap(values - other),
            ]
        out[name] = entry
    return out


def timed(function: Any, *arguments: Any, repeat: int = 1) -> float:
    """Median duration in milliseconds."""
    durations = []
    for _ in range(repeat):
        start = time.perf_counter()
        function(*arguments)
        durations.append(time.perf_counter() - start)
    return round(float(np.median(durations)) * 1000, 1)
