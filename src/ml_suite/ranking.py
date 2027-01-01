"""Learning-to-rank engine: query-group normalization, pointwise and pairwise GBDT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ml_suite.datasets import RankingDataset, make_ranking_dataset
from ml_suite.metrics import average_precision_at_k, mrr, ndcg_at_k, precision_at_k

RankerName = Literal["baseline_bm25", "pointwise_gbdt", "pairwise_gbdt"]


def query_group_normalize(
    features: NDArray[np.float64],
    query_ids: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Z-score each feature within its query group.

    Constant groups become zeros. This makes scores comparable across queries
    whose absolute feature scales differ, which is the usual LTR normalization.
    """
    x = np.asarray(features, dtype=np.float64)
    q = np.asarray(query_ids)
    if x.ndim != 2:
        raise ValueError("features must be a 2D array")
    if q.shape[0] != x.shape[0]:
        raise ValueError("query_ids must align with feature rows")
    out = np.zeros_like(x)
    for query_id in np.unique(q):
        mask = q == query_id
        block = x[mask]
        mean = block.mean(axis=0)
        std = block.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        out[mask] = (block - mean) / std
    return out


def _group_slices(query_ids: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    groups: list[NDArray[np.int64]] = []
    for query_id in np.unique(query_ids):
        groups.append(np.flatnonzero(query_ids == query_id))
    return groups


def _order_by_score(scores: NDArray[np.float64], tie_break: NDArray[np.int64]) -> NDArray[np.int64]:
    """Descending score order with a deterministic document-index tie break."""
    return np.asarray(np.lexsort((tie_break, -scores)), dtype=np.int64)


def evaluate_ranking(
    relevance: NDArray[np.int64],
    scores: NDArray[np.float64],
    query_ids: NDArray[np.int64],
    k: int = 10,
) -> dict[str, float]:
    """Mean NDCG@k, MRR, MAP@k, and Precision@k across query groups."""
    if k <= 0:
        raise ValueError("k must be positive")
    ndcgs: list[float] = []
    mrrs: list[float] = []
    maps: list[float] = []
    precs: list[float] = []
    for idx in _group_slices(query_ids):
        order = _order_by_score(scores[idx], idx)
        ranked = relevance[idx][order].astype(np.float64)
        ndcgs.append(ndcg_at_k(ranked, k))
        mrrs.append(mrr(ranked))
        maps.append(average_precision_at_k(ranked, k))
        precs.append(precision_at_k(ranked, k))
    return {
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "mrr": float(np.mean(mrrs)),
        f"map@{k}": float(np.mean(maps)),
        f"precision@{k}": float(np.mean(precs)),
        "n_queries": float(len(ndcgs)),
    }


def split_queries(
    query_ids: NDArray[np.int64],
    test_fraction: float = 0.30,
    seed: int = 42,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Split by query id so documents from one query never leak across splits."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    unique = np.unique(query_ids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_test = max(1, int(round(unique.size * test_fraction)))
    n_test = min(n_test, unique.size - 1)
    test_ids = set(int(v) for v in shuffled[:n_test])
    test_mask = np.array([int(q) in test_ids for q in query_ids], dtype=bool)
    return ~test_mask, test_mask


def _pairwise_training_rows(
    features: NDArray[np.float64],
    relevance: NDArray[np.int64],
    query_ids: NDArray[np.int64],
    max_pairs_per_query: int = 80,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Build symmetric pairwise difference examples within each query."""
    rng = np.random.default_rng(seed)
    diffs: list[NDArray[np.float64]] = []
    labels: list[int] = []
    for idx in _group_slices(query_ids):
        pairs: list[tuple[int, int]] = []
        for a in range(idx.size):
            for b in range(a + 1, idx.size):
                if relevance[idx[a]] == relevance[idx[b]]:
                    continue
                pairs.append((a, b))
        if not pairs:
            continue
        if len(pairs) > max_pairs_per_query:
            chosen = rng.choice(len(pairs), size=max_pairs_per_query, replace=False)
            pairs = [pairs[int(i)] for i in chosen]
        for a, b in pairs:
            xa = features[idx[a]]
            xb = features[idx[b]]
            pref = 1 if relevance[idx[a]] > relevance[idx[b]] else 0
            diffs.append(xa - xb)
            labels.append(pref)
            diffs.append(xb - xa)
            labels.append(1 - pref)
    if not diffs:
        raise ValueError("no pairwise preferences could be formed")
    return np.vstack(diffs), np.asarray(labels, dtype=np.int64)


def pairwise_scores(
    model: HistGradientBoostingClassifier,
    features: NDArray[np.float64],
    query_ids: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Score each document by its mean probability of beating the other documents."""
    scores = np.zeros(features.shape[0], dtype=np.float64)
    for idx in _group_slices(query_ids):
        block = features[idx]
        n = block.shape[0]
        if n == 1:
            scores[idx[0]] = 0.5
            continue
        local = np.zeros(n, dtype=np.float64)
        for i in range(n):
            diffs = block[i] - block
            proba = model.predict_proba(diffs)[:, 1]
            # Exclude the self-comparison, which is an all-zero difference.
            local[i] = float((np.sum(proba) - proba[i]) / (n - 1))
        scores[idx] = local
    return scores


@dataclass
class RankingEngine:
    """Fitted pointwise and pairwise gradient-boosted rankers."""

    pointwise: HistGradientBoostingRegressor
    pairwise: HistGradientBoostingClassifier
    feature_names: tuple[str, ...]
    bm25_index: int = 0

    def score(
        self,
        features: NDArray[np.float64],
        query_ids: NDArray[np.int64],
        method: RankerName = "pairwise_gbdt",
    ) -> NDArray[np.float64]:
        x = np.asarray(features, dtype=np.float64)
        q = np.asarray(query_ids, dtype=np.int64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("feature matrix does not match the trained schema")
        normalized = query_group_normalize(x, q)
        if method == "baseline_bm25":
            return x[:, self.bm25_index].astype(np.float64)
        if method == "pointwise_gbdt":
            return np.asarray(self.pointwise.predict(normalized), dtype=np.float64)
        if method == "pairwise_gbdt":
            return pairwise_scores(self.pairwise, normalized, q)
        raise ValueError(f"unknown ranking method: {method}")


def fit_ranking_engine(
    dataset: RankingDataset,
    seed: int = 42,
) -> RankingEngine:
    """Fit pointwise regression and pairwise classification rankers."""
    normalized = query_group_normalize(dataset.features, dataset.query_ids)
    pointwise = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.08,
        max_iter=180,
        l2_regularization=0.05,
        random_state=seed,
    )
    pointwise.fit(normalized, dataset.relevance.astype(np.float64))

    pair_x, pair_y = _pairwise_training_rows(
        normalized,
        dataset.relevance,
        dataset.query_ids,
        seed=seed,
    )
    pairwise = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.08,
        max_iter=160,
        l2_regularization=0.05,
        random_state=seed,
    )
    pairwise.fit(pair_x, pair_y)
    bm25_index = dataset.feature_names.index("bm25")
    return RankingEngine(
        pointwise=pointwise,
        pairwise=pairwise,
        feature_names=dataset.feature_names,
        bm25_index=bm25_index,
    )


def run_ranking_benchmark(k: int = 10, seed: int = 42) -> dict[str, object]:
    """Train on a query-disjoint split and compare baseline, pointwise, and pairwise rankers."""
    dataset = make_ranking_dataset(seed=seed)
    train_mask, test_mask = split_queries(dataset.query_ids, test_fraction=0.30, seed=seed)
    train = RankingDataset(
        features=dataset.features[train_mask],
        relevance=dataset.relevance[train_mask],
        query_ids=dataset.query_ids[train_mask],
        feature_names=dataset.feature_names,
    )
    engine = fit_ranking_engine(train, seed=seed)
    test_features = dataset.features[test_mask]
    test_rel = dataset.relevance[test_mask]
    test_q = dataset.query_ids[test_mask]

    methods: tuple[RankerName, ...] = ("baseline_bm25", "pointwise_gbdt", "pairwise_gbdt")
    results: dict[str, dict[str, float]] = {}
    for method in methods:
        scores = engine.score(test_features, test_q, method=method)
        results[method] = evaluate_ranking(test_rel, scores, test_q, k=k)

    best_name = max(methods, key=lambda name: results[name][f"ndcg@{k}"])
    baseline = results["baseline_bm25"][f"ndcg@{k}"]
    best = results[best_name][f"ndcg@{k}"]
    return {
        "k": k,
        "seed": seed,
        "n_train_queries": int(np.unique(train.query_ids).size),
        "n_test_queries": int(np.unique(test_q).size),
        "n_train_rows": int(train.features.shape[0]),
        "n_test_rows": int(test_features.shape[0]),
        "feature_names": list(dataset.feature_names),
        "methods": results,
        "best_method": best_name,
        "ndcg_lift_vs_bm25": float(best - baseline),
        "quality_gate_passed": bool(best > baseline + 0.02),
    }
