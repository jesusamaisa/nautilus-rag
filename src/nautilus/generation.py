"""Ask the running system every question and measure its answers."""

import csv
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from nautilus import evaluation
from nautilus.answer import Sentence
from nautilus.config import REPORTS, settings
from nautilus.evaluation import Question
from nautilus.pipeline import load_documents
from nautilus.service import Assistant

ANSWERS = REPORTS / "answers.jsonl"
GRADES = evaluation.QUESTIONS.parent / "grades.jsonl"
VERDICTS = ("correct", "partial", "wrong", "refused")
SUPPORTED = 0.5  # entailment probability from which a sentence counts as supported


def collect(assistant: Assistant, questions: Sequence[Question]) -> Iterator[dict[str, Any]]:
    """Answer every question in both languages."""
    for question in questions:
        for language in ("en", "tr"):
            answer = assistant.ask(question.text(language), language=language)
            yield {
                "id": question.id,
                "language": language,
                "type": question.type,
                "split": question.split,
                "question": question.text(language),
                "answered": answer.answered,
                "sentences": [asdict(s) for s in answer.sentences] if answer.answered else [],
                "passages": [p.chunk_id for p in answer.passages],
                "relevance": round(answer.passages[0].relevance, 4),
                "seconds": answer.seconds,
                "tokens": asdict(answer.usage),
            }


def run(assistant: Assistant, path: Path = ANSWERS, split: str = "") -> None:
    """Write all answers; an interrupted run continues where it stopped."""
    done = set()
    if path.exists():
        done = {(r["id"], r["language"]) for r in read(path)}
    path.parent.mkdir(exist_ok=True)
    questions = [q for q in evaluation.load_questions() if split in ("", q.split)]
    todo = [q for q in questions if any((q.id, lang) not in done for lang in ("en", "tr"))]
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for row in collect(assistant, todo):
            if (row["id"], row["language"]) not in done:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()


def read(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON lines file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def export_sample(path: Path, count: int = 30) -> None:
    """Table with random test answers, their sources and an empty column for a person's verdict."""
    from nautilus import store

    questions = {q.id: q for q in evaluation.load_questions()}
    rows = [r for r in read(ANSWERS) if r["split"] == "test"]
    picks = np.random.default_rng(0).choice(len(rows), size=min(count, len(rows)), replace=False)
    with store.connect() as connection:
        texts = {
            r["id"]: f"{r['paper_id']}, page {r['page']}: {r['text']}"
            for r in connection.execute("SELECT id, paper_id, page, text FROM chunks").fetchall()
        }
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        table = csv.writer(file, delimiter=";")
        table.writerow(
            [
                "id",
                "language",
                "question",
                "expected",
                "answer",
                "cited passages",
                "verdict",
                "note",
            ]
        )
        for i in sorted(picks):
            row = rows[i]
            used = dict.fromkeys(n for s in row["sentences"] for n in s["sources"])
            sources = "\n\n".join(f"[{n}] {texts[row['passages'][n - 1]]}" for n in used)
            answer = " ".join(f"{s['text']} {list(s['sources'])}" for s in row["sentences"])
            expected = questions[row["id"]].answer or "(not in the papers)"
            table.writerow(
                [
                    row["id"],
                    row["language"],
                    row["question"],
                    expected,
                    answer or "(refused)",
                    sources,
                    "",
                    "",
                ]
            )


def agreement(path: Path, grades: Path = GRADES) -> dict[str, Any]:
    """Compare the verdicts a person filled into the exported table with the stored grades.

    Kappa is the agreement beyond what two graders with these habits would reach by chance:
    0 is chance, 1 is perfect.
    """
    stored = {(g["id"], g["language"]): g["grade"] for g in read(grades)}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file, delimiter=";") if r["verdict"].strip()]
    pairs = [(r["verdict"].strip().lower(), stored[r["id"], r["language"]]) for r in rows]
    if unknown := {person for person, _ in pairs} - set(VERDICTS):
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}, not {sorted(unknown)}")
    if not pairs:
        raise ValueError(f"no verdicts in {path}")
    observed = sum(a == b for a, b in pairs) / len(pairs)
    person, grader = (Counter(side) for side in zip(*pairs, strict=True))
    chance = sum(person[v] * grader[v] for v in VERDICTS) / len(pairs) ** 2
    return {
        "n": len(pairs),
        "agreement": round(observed, 4),
        "kappa": round((observed - chance) / (1 - chance), 4) if chance < 1 else None,
        "different": [
            f"{r['id']} {r['language']}: person {a}, grader {b}"
            for r, (a, b) in zip(rows, pairs, strict=True)
            if a != b
        ],
    }


def share(values: Sequence[bool | float]) -> dict[str, Any]:
    """A rate with its interval and the number of cases behind it."""
    data = np.array(values, dtype=float)
    if not len(data):
        return {"value": None, "n": 0}
    return {
        "value": round(float(data.mean()), 4),
        "interval": evaluation.bootstrap(data),
        "n": len(data),
    }


def summarise(rows: Sequence[dict[str, Any]], chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Refusals, citations, speed and tokens for one group of answers.

    ``chunks`` are the stored passages, by id, with paper, position and text.
    """
    from nautilus.faithfulness import SupportChecker

    checker = SupportChecker()
    documents = load_documents()
    questions = {q.id: q for q in evaluation.load_questions()}
    has_answer = [r for r in rows if r["type"] != "unanswerable"]
    no_answer = [r for r in rows if r["type"] == "unanswerable"]
    cited, supported, gold = [], [], []
    for row in has_answer:
        if not row["answered"]:
            continue
        passages = [chunks[i] for i in row["passages"]]
        parts = [Sentence(s["text"], tuple(s["sources"])) for s in row["sentences"]]
        support = checker.check(parts, [p["text"] for p in passages])
        row["support"] = [round(float(v), 3) for v in support]
        cited += [bool(s.sources) for s in parts]
        supported += [v >= SUPPORTED for v in support]
        used = {n for s in parts for n in s.sources}
        spans = [
            (p["paper_id"], p["char_start"], p["char_end"])
            for i, p in enumerate(passages, 1)
            if i in used
        ]
        target = evaluation.locate(questions[row["id"]], documents)
        gold.append(float(np.isfinite(evaluation.fact_ranks(spans, target)).mean()))
    total = [r["seconds"]["total"] for r in rows if r["answered"]]
    return {
        "answered_when_possible": share([r["answered"] for r in has_answer]),
        "refused_when_impossible": share([not r["answered"] for r in no_answer]),
        "sentences_with_source": share(cited),
        "sentences_supported_by_source": share(supported),
        "facts_cited_from_gold_passage": share(gold),
        "seconds_median": round(float(np.median(total)), 2),
        "seconds_p95": round(float(np.percentile(total, 95)), 2),
        "prompt_tokens_mean": round(
            float(np.mean([r["tokens"]["prompt_tokens"] for r in rows if r["answered"]]))
        ),
        "answer_tokens_mean": round(
            float(np.mean([r["tokens"]["answer_tokens"] for r in rows if r["answered"]]))
        ),
    }


def report() -> dict[str, Any]:
    """Summaries per split and language, plus the manual grades when they exist."""
    from nautilus import store
    from nautilus.experiments import save

    with store.connect() as connection:
        chunks = connection.execute(
            "SELECT id, paper_id, char_start, char_end, text FROM chunks ORDER BY id"
        ).fetchall()
    rows = read(ANSWERS)
    for row in rows:  # the service refuses these without asking the language model
        if row["relevance"] < settings.min_relevance:
            row.update(answered=False, sentences=[])
    out: dict[str, Any] = {"model": settings.llm, "min_relevance": settings.min_relevance}
    for split in ("dev", "test"):
        out[split] = {
            language: summarise(
                [r for r in rows if r["split"] == split and r["language"] == language], chunks
            )
            for language in ("en", "tr")
        }
    if GRADES.exists():
        # Verdicts from reading: correct, partial, wrong or refused. For a question without an
        # answer in the papers, "correct" means that the reply invents nothing.
        verdict = {(g["id"], g["language"]): g["grade"] for g in read(GRADES)}
        for split in ("dev", "test"):
            for language in ("en", "tr"):
                group = [r for r in rows if r["split"] == split and r["language"] == language]
                counts = {
                    possible: Counter(
                        verdict[r["id"], language]
                        for r in group
                        if (r["type"] != "unanswerable") == possible
                    )
                    for possible in (True, False)
                }
                out[split][language]["read_by_grader"] = {
                    "answerable": dict(counts[True]),
                    "correct": share(
                        [
                            verdict[r["id"], language] == "correct"
                            for r in group
                            if r["type"] != "unanswerable"
                        ]
                    ),
                    "unanswerable": dict(counts[False]),
                }
    save("answers", out)
    ANSWERS.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    return out
