import math

import numpy as np

from nautilus.bm25 import BM25, tokenize
from nautilus.fusion import reciprocal_rank_fusion, top


def test_bm25_matches_the_formula():
    texts = ["sonar sonar image", "whale song", "sonar whale map route"]
    index = BM25(texts, k1=1.2, b=0.75)
    mean = (3 + 2 + 4) / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / mean))
    assert math.isclose(index.scores("sonar")[0], expected)
    assert index.scores("sonar")[1] == 0


def test_tokens_keep_terms_and_their_parts():
    assert set(tokenize("The YOLO-v5 detectors")) == {"yolo-v5", "yolo", "v5", "detector"}
    assert tokenize("İnsansız araç nedir") == ["insansız", "araç"]


def test_top_drops_scores_at_the_minimum():
    assert top(np.array([0.0, 3.0, 1.0]), 5, 0.0) == [1, 2]


def test_fusion_prefers_what_both_searches_found():
    assert reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_fusion_weights():
    assert reciprocal_rank_fusion([[1], [2]], weights=[0.5, 1.0]) == [2, 1]
