import numpy as np
import pytest

from nautilus.chunking import Chunk
from nautilus.experiments import Index, fuse, limit_per_paper, summarise
from nautilus.generation import share


def test_limit_per_paper_keeps_every_passage():
    chunks = [Chunk(d, 0, 1, "t", 1, "") for d in "aaabb"]
    index = Index(chunks, [], np.empty((0, 0)), None, "fake")
    assert limit_per_paper(index, {"q": [0, 1, 2, 3, 4]}, 1) == {"q": [0, 3, 1, 2, 4]}
    assert limit_per_paper(index, {"q": [0, 1, 2, 3, 4]}, 3) == {"q": [0, 1, 2, 3, 4]}


def test_fuse_prefers_passages_found_by_both_searches():
    assert fuse({"q": [1, 2]}, {"q": [3, 2]})["q"][0] == 2


def test_summary_pairs_questions_with_the_baseline():
    metrics = ("recall@1", "recall@5", "recall@8", "recall@10", "mrr", "ndcg@10", "paper_recall@5")
    low, high = dict.fromkeys(metrics, 0.0), dict.fromkeys(metrics, 1.0)
    runs = {"base": {"a": low, "b": high}, "new": {"a": high, "b": high}}
    out = summarise(runs, "base")
    assert out["new"]["mean"]["recall@5"] == 1.0
    assert out["new"]["minus_baseline"]["recall@5"][0] == 0.5
    assert out["base"]["minus_baseline"]["mrr"] == [0.0, 0.0, 0.0]


def test_share_reports_its_cases():
    assert share([])["n"] == 0
    assert share([True, False])["value"] == pytest.approx(0.5)
