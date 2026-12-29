"""Ranking helpers shared by the experiments and the service."""

from collections.abc import Sequence

import numpy as np


def top(scores: np.ndarray, k: int, minimum: float = -np.inf) -> list[int]:
    """Rows with the highest scores, best first."""
    order = np.argsort(-scores, kind="stable")[:k]
    return [int(i) for i in order if scores[i] > minimum]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60, weights: Sequence[float] | None = None
) -> list[int]:
    """Merge rankings by position, which needs no common score scale."""
    weights = weights or [1.0] * len(rankings)
    total: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, row in enumerate(ranking, 1):
            total[row] = total.get(row, 0.0) + weight / (k + position)
    return sorted(total, key=lambda row: (-total[row], row))
