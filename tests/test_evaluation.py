import math

import numpy as np
import pytest

from nautilus import evaluation as ev
from nautilus.parsing import Document


@pytest.fixture
def target():
    return ev.Target(((("a", 100, 200),), (("b", 0, 50), ("c", 10, 60))))


def test_quote_is_found_across_line_breaks():
    doc = Document("a", "Light is\nabsorbed  by water.", [0], [], [])
    start, end = ev.find_quote(doc, "is absorbed by")
    assert doc.text[start:end].split() == ["is", "absorbed", "by"]
    assert ev.find_quote(doc, "is reflected") is None


def test_half_of_the_quote_is_enough():
    assert ev.supports(("a", 150, 400), ("a", 100, 200))
    assert not ev.supports(("a", 151, 400), ("a", 100, 200))
    assert not ev.supports(("b", 100, 200), ("a", 100, 200))


def test_scores_with_one_of_two_facts(target):
    ranked = [("x", 0, 9), ("a", 90, 210), *[("x", 0, 9)] * 20]
    result = ev.score(ranked, target)
    assert result["recall@1"] == 0
    assert result["recall@5"] == 0.5
    assert result["mrr"] == 0.5
    assert math.isclose(result["ndcg@10"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert result["paper_recall@5"] == 0.5


def test_any_known_place_of_a_fact_counts(target):
    perfect = [("a", 0, 300), ("c", 0, 100)]
    assert all(v == 1 for k, v in ev.score(perfect, target).items() if k != "recall@1")


def test_nothing_found(target):
    assert set(ev.score([("x", 0, 5)], target).values()) == {0.0}


def test_budget_stops_before_the_passage_that_does_not_fit(target):
    ranked = [("x", 0, 9), ("a", 100, 200), ("b", 0, 50)]
    assert ev.recall_within(ranked, [500, 500, 500], target, 1000) == 0.5
    assert ev.recall_within(ranked, [500, 500, 500], target, 1500) == 1.0


def test_interval_contains_the_mean():
    low, high = ev.bootstrap(np.array([0.0, 1.0] * 30))
    assert low < 0.5 < high
