"""Learning-to-rank engine tests."""

from __future__ import annotations

import numpy as np
import pytest

from ml_suite.datasets import make_ranking_dataset
from ml_suite.ranking import (
    evaluate_ranking,
    fit_ranking_engine,
    query_group_normalize,
    run_ranking_benchmark,
    split_queries,
)


def test_dataset_is_deterministic_and_grouped() -> None:
    a = make_ranking_dataset(n_queries=12, seed=3)
    b = make_ranking_dataset(n_queries=12, seed=3)
    assert np.array_equal(a.features, b.features)
    assert np.array_equal(a.relevance, b.relevance)
    assert set(np.unique(a.relevance)).issubset({0, 1, 2, 3})
    assert np.unique(a.query_ids).size == 12


def test_dataset_validation() -> None:
    with pytest.raises(ValueError):
        make_ranking_dataset(n_queries=2)
    with pytest.raises(ValueError):
        make_ranking_dataset(min_docs=2)


def test_query_group_normalize_centers_each_query() -> None:
    features = np.array([[1.0, 10.0], [3.0, 10.0], [10.0, 1.0], [14.0, 5.0]])
    qids = np.array([0, 0, 1, 1])
    normed = query_group_normalize(features, qids)
    assert normed[0:2, 0].mean() == pytest.approx(0.0)
    assert normed[0:2, 1] == pytest.approx([0.0, 0.0])
    with pytest.raises(ValueError):
        query_group_normalize(features[:2], qids)
    with pytest.raises(ValueError):
        query_group_normalize(features[0], qids)


def test_split_is_query_disjoint() -> None:
    data = make_ranking_dataset(n_queries=20, seed=4)
    train, test = split_queries(data.query_ids, test_fraction=0.25, seed=4)
    assert not np.any(train & test)
    assert set(data.query_ids[train]).isdisjoint(set(data.query_ids[test]))
    with pytest.raises(ValueError):
        split_queries(data.query_ids, test_fraction=1.5)


def test_perfect_ranking_scores_one() -> None:
    relevance = np.array([3, 2, 1, 0, 2, 0, 1])
    qids = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = relevance.astype(float)
    metrics = evaluate_ranking(relevance, scores, qids, k=3)
    assert metrics["ndcg@3"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)


def test_rankers_beat_bm25_baseline() -> None:
    report = run_ranking_benchmark(k=10, seed=42)
    methods = report["methods"]
    assert isinstance(methods, dict)
    baseline = methods["baseline_bm25"]["ndcg@10"]
    assert methods["pointwise_gbdt"]["ndcg@10"] > baseline
    assert methods["pairwise_gbdt"]["ndcg@10"] > baseline
    assert report["quality_gate_passed"] is True
    assert report["n_test_queries"] > 10


def test_score_rejects_wrong_width_and_unknown_method() -> None:
    data = make_ranking_dataset(n_queries=8, seed=1)
    engine = fit_ranking_engine(data, seed=1)
    with pytest.raises(ValueError):
        engine.score(data.features[:, :3], data.query_ids)
    with pytest.raises(ValueError):
        engine.score(data.features, data.query_ids, method="nope")  # type: ignore[arg-type]
    scores = engine.score(data.features, data.query_ids, method="pointwise_gbdt")
    assert scores.shape[0] == data.features.shape[0]
