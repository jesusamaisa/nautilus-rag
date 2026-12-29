"""Retrieval experiments.

Everything is chosen on the development questions; the test questions are only used for the final
comparison of the pipeline stages.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nautilus import evaluation
from nautilus.answer import TRANSLATE, first_line
from nautilus.bm25 import BM25
from nautilus.chunking import METHODS, Chunk
from nautilus.config import REPORTS, settings
from nautilus.corpus import load_manifest
from nautilus.evaluation import METRICS, Question, Target
from nautilus.fusion import reciprocal_rank_fusion, top
from nautilus.llm import Ollama
from nautilus.models import RERANKER, Reranker
from nautilus.pipeline import (
    cached_vectors,
    cut_corpus,
    embedder,
    load_documents,
    passage_text,
    tokenizer,
)
from nautilus.service import Library

DEPTH = 50  # passages every search returns
RERANKED = 30  # of these, how many the cross-encoder reads
BUDGET = 2048  # tokens of passages, for comparing passage sizes
LANGUAGES = ("en", "tr")
SHORTLIST = (  # also compared behind the complete search
    ("recursive", 512, 64),
    ("recursive", 256, 32),
    ("recursive", 128, 16),
    ("heading", 256, 32),
)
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
        encoded = tokenizer()(
            [c.text for c in self.chunks], add_special_tokens=False, verbose=False
        )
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
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def chunking_report(model: str = "bge-m3") -> list[dict[str, Any]]:
    """Compare cutting methods and passage sizes on the development questions.

    Uses BGE-M3, because the E5 models read at most 512 tokens and would cut the long passages off.
    """
    questions, targets = select("dev")
    setups = [(m, 512, 0 if m == "semantic" else 64) for m in METHODS]
    setups += [("recursive", s, s // 8) for s in (128, 256, 768, 1024)]
    setups.append(("heading", 256, 32))
    asked = conditions(questions)
    reranker = CachedReranker()
    rows = []
    for setup in setups:
        method, size, overlap = setup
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
        if setup in SHORTLIST:
            for name in ("en", "tr_translated"):
                wording, language = asked[name]
                both = fuse(dense(index, wording, language), keyword(index, wording, language))
                run = rerank(index, wording, language, both, reranker)
                row[f"{name}, hybrid + rerank"] = means(per_question(index, targets, run)) | {
                    "recall_in_budget": round(within_budget(index, targets, run), 4)
                }
        rows.append(row)
    save("chunking", {"split": "dev", "questions": len(questions), "budget": BUDGET, "rows": rows})
    return rows


def translated(questions: Sequence[Question]) -> list[Question]:
    """Copies whose Turkish text is replaced by the English translation of the local model."""
    path = settings.cache_dir / "translations.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    model = Ollama()
    for q in questions:
        key = f"{model.model}|{q.tr}"
        if key not in known:
            messages = [
                {"role": "system", "content": TRANSLATE},
                {"role": "user", "content": q.tr},
            ]
            known[key] = first_line(model.chat(messages, limit=120)[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
    return [replace(q, tr=known[f"{model.model}|{q.tr}"]) for q in questions]


def limit_per_paper(index: Index, run: Rankings, limit: int) -> Rankings:
    """Move passages behind the others once their paper already has ``limit`` places."""
    out = {}
    for key, rows in run.items():
        seen: Counter[str] = Counter()
        first, later = [], []
        for r in rows:
            seen[index.chunks[r].doc] += 1
            (first if seen[index.chunks[r].doc] <= limit else later).append(r)
        out[key] = first + later
    return out


def conditions(questions: Sequence[Question]) -> dict[str, tuple[list[Question], str]]:
    """English, Turkish, and Turkish translated to English before the search."""
    return {
        "en": (list(questions), "en"),
        "tr": (list(questions), "tr"),
        "tr_translated": (translated(questions), "tr"),
    }


def options_report(setup: tuple[str, int, int], model: str) -> dict[str, Any]:
    """Smaller choices, on the development questions: title prefix, rerank depth, paper limit."""
    questions, targets = select("dev")
    reranker = CachedReranker()
    index, bare = build(*setup, model), build(*setup, model, titles=False)
    report: dict[str, Any] = {"split": "dev", "questions": len(questions)}
    for name, (asked, language) in conditions(questions).items():
        rows: dict[str, dict[str, float]] = {}

        def add(label: str, source: Index, run: Rankings, rows: dict = rows) -> None:
            rows[label] = means(per_question(source, targets, run))

        for label, source in (("with title", index), ("without title", bare)):
            add(f"dense, {label}", source, dense(source, asked, language))
            add(f"bm25, {label}", source, keyword(source, asked, language))
        words, meaning = keyword(index, asked, language), dense(index, asked, language)
        for weight in (0.25, 0.5, 1.0, 2.0):
            merged = fuse(meaning, words, weights=[1.0, weight])
            add(f"hybrid, keyword weight {weight}", index, merged)
        both = fuse(meaning, words)
        for depth in (10, 20, 30, 50):
            ordered = rerank(index, asked, language, both, reranker, depth)
            add(f"hybrid, rerank {depth}", index, ordered)
            if depth == RERANKED:
                for limit in (1, 2, 3):
                    capped = limit_per_paper(index, ordered, limit)
                    add(f"rerank {depth}, at most {limit} per paper", index, capped)
        report[name] = rows
    save("options", report)
    return report


def search_report(setup: tuple[str, int, int], models: Sequence[str], best: str) -> dict[str, Any]:
    """Compare every search method in both languages, on both splits."""
    reranker = CachedReranker()
    report: dict[str, Any] = {"setup": setup, "embedding": best}
    main = build(*setup, best)
    for split in ("dev", "test"):
        questions, targets = select(split)
        kinds = {q.id: q.type for q in questions}
        block: dict[str, Any] = {"questions": len(questions)}
        final = {}
        for name, (asked, language) in conditions(questions).items():
            runs = {}
            for model in models:
                index = build(*setup, model)
                runs[f"dense {model}"] = per_question(index, targets, dense(index, asked, language))
            words, meaning = keyword(main, asked, language), dense(main, asked, language)
            both = fuse(meaning, words)
            runs["bm25"] = per_question(main, targets, words)
            runs["hybrid"] = per_question(main, targets, both)
            for label, run in (("dense", meaning), ("hybrid", both)):
                ordered = rerank(main, asked, language, run, reranker)
                runs[f"{label} + rerank"] = per_question(main, targets, ordered)
            block[name] = summarise(runs, f"dense {best}")
            final[name] = np.array([r["recall@5"] for r in runs["hybrid + rerank"].values()])
            block[name]["hybrid + rerank"]["by_type"] = {
                kind: means({k: r for k, r in runs["hybrid + rerank"].items() if kinds[k] == kind})
                for kind in dict.fromkeys(kinds.values())
            }
        gain = final["tr_translated"] - final["tr"]
        block["recall@5 gained by translating"] = [
            round(float(gain.mean()), 4),
            *evaluation.bootstrap(gain),
        ]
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


def latency_report(library: Library) -> dict[str, Any]:
    """Milliseconds per search step on this machine, one question at a time."""
    device = library.embedder.device
    count = 40 if device.type == "cuda" else 10
    questions = [q.en for q in evaluation.load_questions()][: count + 2]
    rows = [library.search(q)[1] for q in questions][2:]  # the first calls warm the models up
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "passages": len(library.rows),
        "questions": count,
        "reranked": settings.reranked,
    }
    for step in rows[0]:
        values = np.array([r[step] for r in rows]) * 1000
        report[step] = {
            "median_ms": round(float(np.median(values)), 1),
            "p95_ms": round(float(np.percentile(values, 95)), 1),
        }
    save(f"latency_{device.type}", report)
    return report
