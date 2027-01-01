"""Exact metric definitions."""

from __future__ import annotations

import math

import pytest

from ml_suite.metrics import (
    average_precision_at_k,
    dcg_at_k,
    mae,
    mape,
    mrr,
    ndcg_at_k,
    precision_at_k,
    rmse,
    smape,
)


def test_dcg_and_ndcg_known_values() -> None:
    ranked = [3, 2, 0, 1]
    expected = (7 / math.log2(2)) + (3 / math.log2(3)) + (0 / math.log2(4)) + (1 / math.log2(5))
    assert dcg_at_k(ranked, 4) == pytest.approx(expected)
    ideal = dcg_at_k([3, 2, 1, 0], 4)
    assert ndcg_at_k(ranked, 4) == pytest.approx(expected / ideal)
    assert ndcg_at_k([0, 0, 0], 3) == 0.0


def test_mrr_precision_and_map() -> None:
    ranked = [0, 2, 0, 1]
    assert mrr(ranked) == pytest.approx(0.5)
    assert mrr([0, 0]) == 0.0
    assert precision_at_k(ranked, 2) == pytest.approx(0.5)
    # relevant positions 2 and 4; AP@4 = (1/2 + 2/4) / 2
    assert average_precision_at_k(ranked, 4) == pytest.approx((0.5 + 0.5) / 2)


def test_metric_validation() -> None:
    with pytest.raises(ValueError):
        dcg_at_k([1], 0)
    with pytest.raises(ValueError):
        precision_at_k([1], 0)
    with pytest.raises(ValueError):
        average_precision_at_k([1], -1)
    with pytest.raises(ValueError):
        mae([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        mape([0.0, 0.0], [1.0, 1.0])


def test_forecast_errors() -> None:
    y = [10.0, 20.0, 30.0]
    p = [12.0, 18.0, 33.0]
    assert mae(y, p) == pytest.approx(7.0 / 3.0)
    assert rmse(y, p) == pytest.approx(math.sqrt((4 + 4 + 9) / 3))
    assert mape(y, p) == pytest.approx(((0.2) + (0.1) + (0.1)) / 3 * 100)
    assert smape([0.0], [0.0]) == 0.0
    assert smape([10.0], [10.0]) == 0.0
