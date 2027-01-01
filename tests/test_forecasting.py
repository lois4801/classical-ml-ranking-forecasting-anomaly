"""Forecasting feature, leakage, and interval tests."""

from __future__ import annotations

import numpy as np
import pytest

from ml_suite.datasets import make_forecast_dataset
from ml_suite.forecasting import (
    MIN_HISTORY,
    build_supervised,
    conformal_quantile,
    feature_row,
    run_forecast_benchmark,
    trailing_scale,
)


def test_forecast_dataset_deterministic_and_positive() -> None:
    a = make_forecast_dataset(n_days=180, seed=2)
    b = make_forecast_dataset(n_days=180, seed=2)
    assert np.array_equal(a.values, b.values)
    assert np.all(a.values > 0)
    with pytest.raises(ValueError):
        make_forecast_dataset(n_days=20)


def test_features_do_not_use_future_values() -> None:
    data = make_forecast_dataset(n_days=160, seed=5)
    t = 80
    base = feature_row(data.values[:t], int(data.day_index[t]))
    altered = data.values.copy()
    altered[t:] = altered[t:] + 500.0
    changed = feature_row(altered[:t], int(data.day_index[t]))
    assert np.allclose(base, changed)
    with pytest.raises(ValueError):
        feature_row(data.values[: MIN_HISTORY - 1], 10)


def test_supervised_rows_align() -> None:
    data = make_forecast_dataset(n_days=140, seed=6)
    x, y, diff = build_supervised(data.values, data.day_index)
    assert x.shape[0] == y.shape[0] == diff.shape[0] == data.values.size - MIN_HISTORY
    with pytest.raises(ValueError):
        build_supervised(data.values, data.day_index[:-1])


def test_conformal_quantile_and_scale() -> None:
    q = conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0, 100.0]), alpha=0.2)
    assert q >= 4.0
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0]), alpha=1.5)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), alpha=0.1)
    assert trailing_scale(np.ones(40)) == 1.0


def test_walk_forward_benchmark_beats_seasonal_naive() -> None:
    report, engine = run_forecast_benchmark(horizon=7, seed=7)
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["ensemble"]["mae"] < metrics["seasonal_naive"]["mae"]
    assert report["quality_gate_passed"] is True
    assert 0.0 <= float(report["residual_correction_weight"]) <= 1.0
    history = make_forecast_dataset(seed=7).values[:120]
    out = engine.forecast(history, start_day=120, horizon=5)
    assert len(out["point"]) == 5
    assert all(lo <= pt <= hi for lo, pt, hi in zip(out["lower"], out["point"], out["upper"], strict=True))
    with pytest.raises(ValueError):
        engine.forecast(history, start_day=120, horizon=0)
