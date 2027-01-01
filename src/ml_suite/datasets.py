"""Deterministic synthetic datasets for ranking, forecasting, and anomaly detection.

All generators are seeded and contain no private or proprietary data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

RANKING_FEATURES: tuple[str, ...] = (
    "bm25",
    "semantic_similarity",
    "title_overlap",
    "freshness",
    "popularity",
    "category_match",
    "price_affinity",
    "engagement_rate",
)

ANOMALY_FEATURES: tuple[str, ...] = (
    "latency_ms",
    "error_rate",
    "cpu_utilization",
    "queue_depth",
    "payload_kb",
    "retry_count",
)


@dataclass(frozen=True)
class RankingDataset:
    """Grouped learning-to-rank table.

    Rows are documents. ``query_ids`` identifies the query group for each row.
    ``relevance`` is a graded label in ``{0, 1, 2, 3}``.
    """

    features: NDArray[np.float64]
    relevance: NDArray[np.int64]
    query_ids: NDArray[np.int64]
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class ForecastDataset:
    """Univariate daily demand series with a calendar index."""

    values: NDArray[np.float64]
    day_index: NDArray[np.int64]


@dataclass(frozen=True)
class AnomalyDataset:
    """Multivariate operational metrics with binary anomaly labels."""

    features: NDArray[np.float64]
    labels: NDArray[np.int64]
    feature_names: tuple[str, ...]


def make_ranking_dataset(
    n_queries: int = 220,
    min_docs: int = 12,
    max_docs: int = 24,
    seed: int = 42,
) -> RankingDataset:
    """Build a deterministic enterprise search / recommendation ranking set.

    Relevance is a graded function of retrieval, semantic, freshness, and
    commercial signals, with query-specific intent so a single lexical score
    is a weak ranker. Labels are assigned from within-query utility quantiles
    so every query has a usable graded ranking.
    """
    if n_queries < 4:
        raise ValueError("n_queries must be at least 4")
    if min_docs < 4 or max_docs < min_docs:
        raise ValueError("document counts must satisfy 4 <= min_docs <= max_docs")

    rng = np.random.default_rng(seed)
    rows: list[NDArray[np.float64]] = []
    labels: list[NDArray[np.int64]] = []
    qids: list[NDArray[np.int64]] = []

    for query_id in range(n_queries):
        n_docs = int(rng.integers(min_docs, max_docs + 1))
        bm25 = rng.beta(2.0, 2.4, size=n_docs)
        semantic = rng.beta(2.2, 2.0, size=n_docs)
        title = rng.beta(1.8, 2.2, size=n_docs)
        freshness = rng.beta(2.0, 1.8, size=n_docs)
        popularity = rng.beta(1.6, 2.6, size=n_docs)
        category = rng.beta(2.4, 1.7, size=n_docs)
        price = rng.beta(2.0, 2.0, size=n_docs)
        engagement = rng.beta(1.7, 2.3, size=n_docs)

        intent = rng.normal(0.0, 1.0, size=4)
        utility = (
            (0.55 + 0.15 * intent[0]) * bm25
            + (1.15 + 0.25 * intent[1]) * semantic
            + 0.85 * title
            + (0.70 + 0.20 * intent[2]) * freshness
            + 0.45 * popularity
            + (0.95 + 0.20 * intent[3]) * category
            + 0.55 * price
            + 0.40 * engagement
            + 0.65 * semantic * category
            + 0.35 * title * freshness
            - 0.25 * bm25 * (1.0 - category)
            + rng.normal(0.0, 0.18, size=n_docs)
        )
        order = np.argsort(utility, kind="mergesort")
        ranks = np.empty(n_docs, dtype=np.int64)
        ranks[order] = np.arange(n_docs)
        quantile = ranks / max(n_docs - 1, 1)
        grade = np.zeros(n_docs, dtype=np.int64)
        grade[quantile >= 0.55] = 1
        grade[quantile >= 0.75] = 2
        grade[quantile >= 0.90] = 3

        block = np.column_stack(
            [bm25, semantic, title, freshness, popularity, category, price, engagement]
        )
        rows.append(block.astype(np.float64))
        labels.append(grade)
        qids.append(np.full(n_docs, query_id, dtype=np.int64))

    return RankingDataset(
        features=np.vstack(rows),
        relevance=np.concatenate(labels),
        query_ids=np.concatenate(qids),
        feature_names=RANKING_FEATURES,
    )


def make_forecast_dataset(n_days: int = 840, seed: int = 7) -> ForecastDataset:
    """Build a deterministic daily demand series with trend, seasonality, and shocks."""
    if n_days < 120:
        raise ValueError("n_days must be at least 120")
    rng = np.random.default_rng(seed)
    t = np.arange(n_days, dtype=np.float64)
    dow = t % 7.0
    weekly = 18.0 * np.sin(2.0 * np.pi * dow / 7.0) + 9.0 * np.cos(2.0 * np.pi * dow / 7.0)
    annual = 14.0 * np.sin(2.0 * np.pi * t / 365.25) + 6.0 * np.cos(4.0 * np.pi * t / 365.25)
    trend = 0.035 * t
    weekend = np.where((dow == 5) | (dow == 6), -11.0, 0.0)
    promo = np.zeros(n_days, dtype=np.float64)
    promo_days = rng.choice(n_days, size=max(8, n_days // 45), replace=False)
    promo[promo_days] = rng.uniform(16.0, 28.0, size=promo_days.size)
    noise = rng.normal(0.0, 3.2, size=n_days)
    values = 120.0 + trend + weekly + annual + weekend + promo + noise
    values = np.maximum(values, 8.0)
    return ForecastDataset(values=values.astype(np.float64), day_index=t.astype(np.int64))


def make_anomaly_dataset(
    n_normal: int = 1600,
    n_anomaly: int = 90,
    seed: int = 11,
) -> AnomalyDataset:
    """Build correlated operational metrics with injected multivariate anomalies."""
    if n_normal < 50 or n_anomaly < 5:
        raise ValueError("need at least 50 normal rows and 5 anomalies")
    rng = np.random.default_rng(seed)
    mean = np.array([42.0, 0.018, 0.46, 18.0, 24.0, 0.7], dtype=np.float64)
    loadings = np.array(
        [
            [6.5, 1.2, 0.4, 0.2, 0.0, 0.1],
            [0.004, 0.006, 0.001, 0.0, 0.0, 0.001],
            [0.04, 0.03, 0.05, 0.01, 0.0, 0.0],
            [2.4, 1.1, 0.8, 2.2, 0.2, 0.3],
            [1.5, 0.4, 0.2, 0.3, 3.4, 0.2],
            [0.15, 0.05, 0.02, 0.04, 0.02, 0.35],
        ],
        dtype=np.float64,
    )
    cov = loadings @ loadings.T
    normal = rng.multivariate_normal(mean, cov, size=n_normal)

    anomalies = rng.multivariate_normal(mean, cov, size=n_anomaly)
    kind = rng.integers(0, 3, size=n_anomaly)
    for i, k in enumerate(kind):
        if k == 0:
            anomalies[i, 0] += rng.uniform(28.0, 48.0)
            anomalies[i, 3] += rng.uniform(12.0, 26.0)
        elif k == 1:
            anomalies[i, 1] += rng.uniform(0.05, 0.11)
            anomalies[i, 5] += rng.uniform(2.0, 4.5)
        else:
            anomalies[i, 2] += rng.uniform(0.28, 0.42)
            anomalies[i, 4] += rng.uniform(18.0, 36.0)
            anomalies[i, 0] += rng.uniform(8.0, 16.0)

    features = np.vstack([normal, anomalies]).astype(np.float64)
    labels = np.concatenate(
        [np.zeros(n_normal, dtype=np.int64), np.ones(n_anomaly, dtype=np.int64)]
    )
    order = rng.permutation(features.shape[0])
    return AnomalyDataset(
        features=features[order],
        labels=labels[order],
        feature_names=ANOMALY_FEATURES,
    )


def make_drift_pair(
    n_reference: int = 1200,
    n_current: int = 1200,
    shift: str = "none",
    seed: int = 19,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[str, ...]]:
    """Return reference and current feature matrices for drift evaluation.

    ``shift`` is ``none`` (stable), ``moderate``, or ``severe``.
    """
    if shift not in {"none", "moderate", "severe"}:
        raise ValueError("shift must be one of: none, moderate, severe")
    rng = np.random.default_rng(seed)
    names = ("latency_ms", "error_rate", "cpu_utilization", "queue_depth")
    ref = np.column_stack(
        [
            rng.normal(42.0, 6.0, n_reference),
            rng.beta(2.0, 80.0, n_reference),
            rng.normal(0.46, 0.07, n_reference),
            rng.gamma(4.0, 4.5, n_reference),
        ]
    )
    cur = np.column_stack(
        [
            rng.normal(42.0, 6.0, n_current),
            rng.beta(2.0, 80.0, n_current),
            rng.normal(0.46, 0.07, n_current),
            rng.gamma(4.0, 4.5, n_current),
        ]
    )
    if shift == "moderate":
        cur[:, 0] += 3.4
        cur[:, 2] += 0.035
    elif shift == "severe":
        cur[:, 0] += 14.0
        cur[:, 1] = cur[:, 1] * 2.8 + 0.01
        cur[:, 2] += 0.16
        cur[:, 3] *= 1.7
    return ref.astype(np.float64), cur.astype(np.float64), names
