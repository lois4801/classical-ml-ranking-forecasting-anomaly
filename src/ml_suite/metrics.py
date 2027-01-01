"""Exact information-retrieval and forecasting metrics."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def _as_float(values: NDArray[np.floating] | NDArray[np.integer] | list[float]) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


def dcg_at_k(relevances: NDArray[np.floating] | NDArray[np.integer] | list[float], k: int) -> float:
    """Discounted cumulative gain with gain ``2**rel - 1`` and log2 discount."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _as_float(relevances)[:k]
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    gains = np.power(2.0, rel) - 1.0
    return float(np.sum(gains / discounts))


def ndcg_at_k(
    relevances: NDArray[np.floating] | NDArray[np.integer] | list[float],
    k: int,
) -> float:
    """Normalized DCG at k. Returns 0 when the ideal DCG is 0."""
    rel = _as_float(relevances)
    actual = dcg_at_k(rel, k)
    ideal = dcg_at_k(np.sort(rel)[::-1], k)
    if ideal <= 0.0:
        return 0.0
    return float(actual / ideal)


def mrr(
    relevances: NDArray[np.floating] | NDArray[np.integer] | list[float],
    relevant_threshold: float = 1.0,
) -> float:
    """Reciprocal rank of the first item with relevance >= threshold."""
    rel = _as_float(relevances)
    hits = np.flatnonzero(rel >= relevant_threshold)
    if hits.size == 0:
        return 0.0
    return float(1.0 / (int(hits[0]) + 1))


def precision_at_k(
    relevances: NDArray[np.floating] | NDArray[np.integer] | list[float],
    k: int,
    relevant_threshold: float = 1.0,
) -> float:
    """Fraction of the top-k ranked items that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _as_float(relevances)[:k]
    if rel.size == 0:
        return 0.0
    return float(np.mean(rel >= relevant_threshold))


def average_precision_at_k(
    relevances: NDArray[np.floating] | NDArray[np.integer] | list[float],
    k: int,
    relevant_threshold: float = 1.0,
) -> float:
    """Average precision truncated at k.

    AP@k = sum_{i=1..k} Precision@i * rel_i / min(k, R),
    where R is the number of relevant items in the full ranked list.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _as_float(relevances)
    binary = (rel >= relevant_threshold).astype(np.float64)
    total_relevant = float(np.sum(binary))
    if total_relevant <= 0.0:
        return 0.0
    limit = min(k, binary.size)
    hits = 0.0
    score = 0.0
    for i in range(limit):
        if binary[i] > 0.0:
            hits += 1.0
            score += hits / float(i + 1)
    denom = min(float(k), total_relevant)
    return float(score / denom)


def mae(y_true: NDArray[np.floating] | list[float], y_pred: NDArray[np.floating] | list[float]) -> float:
    yt = _as_float(y_true)
    yp = _as_float(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: NDArray[np.floating] | list[float], y_pred: NDArray[np.floating] | list[float]) -> float:
    yt = _as_float(y_true)
    yp = _as_float(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    return float(math.sqrt(float(np.mean(np.square(yt - yp)))))


def mape(
    y_true: NDArray[np.floating] | list[float],
    y_pred: NDArray[np.floating] | list[float],
    epsilon: float = 1e-8,
) -> float:
    """Mean absolute percentage error, in percent. Near-zero targets are skipped."""
    yt = _as_float(y_true)
    yp = _as_float(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    mask = np.abs(yt) > epsilon
    if not np.any(mask):
        raise ValueError("MAPE is undefined when all targets are zero")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def smape(
    y_true: NDArray[np.floating] | list[float],
    y_pred: NDArray[np.floating] | list[float],
    epsilon: float = 1e-8,
) -> float:
    """Symmetric MAPE in percent: mean of 2*|e| / (|y| + |yhat|)."""
    yt = _as_float(y_true)
    yp = _as_float(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    denom = np.abs(yt) + np.abs(yp)
    mask = denom > epsilon
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(yt[mask] - yp[mask]) / denom[mask]) * 100.0)
