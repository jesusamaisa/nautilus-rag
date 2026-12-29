"""The question set itself. Quotes are only checked when the papers have been downloaded."""

from collections import Counter

import pytest

from nautilus import evaluation
from nautilus.corpus import load_manifest
from nautilus.parsing import parse


def test_question_set_is_complete():
    questions = evaluation.load_questions()
    assert len({q.id for q in questions}) == len(questions) >= 100
    kinds = Counter(q.type for q in questions)
    assert min(kinds[t] for t in evaluation.TYPES) >= 15
    papers = {p.id for p in load_manifest()}
    for q in questions:
        assert q.en and q.tr and q.en != q.tr
        assert bool(q.evidence) == (q.type != "unanswerable")
        assert {paper for fact in q.evidence for paper, _ in fact.places} <= papers


@pytest.mark.papers
def test_every_quote_is_in_its_paper():
    paths = {p.id: p.path for p in load_manifest()}
    if not all(path.exists() for path in paths.values()):
        pytest.skip("run `nautilus download` first")
    documents = {key: parse(key, path) for key, path in paths.items()}
    for q in evaluation.load_questions():
        evaluation.locate(q, documents)  # raises when a quote is missing
