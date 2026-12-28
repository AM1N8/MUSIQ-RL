"""Recommendation quality metrics on padded ``(B, T)`` arrays."""

from __future__ import annotations

import numpy as np


def session_diversity(tracks: np.ndarray, valid: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine distance within each session; NaN for sessions of one track."""
    vectors = embeddings[np.where(valid, tracks, 0)] * valid[..., None]
    count = valid.sum(1)
    total = (vectors.sum(1) ** 2).sum(-1)  # sum over all ordered pairs, incl. self pairs
    pairs = count * (count - 1)
    similarity = np.divide(total - count, pairs, out=np.full(len(tracks), np.nan), where=pairs > 0)
    return 1 - similarity


def ndcg(scores: np.ndarray, relevance: np.ndarray, k: int = 10) -> np.ndarray:
    """NDCG@k of ranking ``(B, K)`` candidates by ``scores`` given graded relevance >= 0."""
    k = min(k, scores.shape[1])
    discount = 1 / np.log2(np.arange(2, k + 2))
    ranked = np.take_along_axis(relevance, np.argsort(-scores, axis=1)[:, :k], 1)
    ideal = -np.sort(-relevance, axis=1)[:, :k]
    return (ranked @ discount) / np.maximum(ideal @ discount, 1e-9)


def coverage(tracks: np.ndarray, catalog_size: int) -> float:
    """Share of the catalog that was recommended at least once."""
    return len(np.unique(tracks)) / catalog_size


def bootstrap_interval(
    values: np.ndarray, samples: int = 1000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)
