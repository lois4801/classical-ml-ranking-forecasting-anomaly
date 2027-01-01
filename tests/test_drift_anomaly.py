"""Anomaly detection and statistical drift tests."""

from __future__ import annotations

import numpy as np
import pytest

from ml_suite.datasets import make_anomaly_dataset, make_drift_pair
from ml_suite.drift_anomaly import (
    DriftThresholds,
    evaluate_drift,
    fit_anomaly_ensemble,
    kl_divergence,
    population_stability_index,
    robust_mad_scores,
    run_anomaly_benchmark,
    run_drift_benchmark,
    wasserstein_distance,
)


def test_anomaly_dataset_and_detector() -> None:
    data = make_anomaly_dataset(seed=11)
    again = make_anomaly_dataset(seed=11)
    assert np.array_equal(data.features, again.features)
    assert int(data.labels.sum()) == 90
    with pytest.raises(ValueError):
        make_anomaly_dataset(n_normal=10)


def test_mad_scores_flag_extremes() -> None:
    ref = np.array([[0.0, 0.0], [1.0, 0.2], [-1.0, -0.1], [0.5, 0.1], [-0.4, 0.0]])
    scores = robust_mad_scores(np.array([[0.0, 0.0], [20.0, 0.0]]), ref)
    assert scores[1] > scores[0]
    with pytest.raises(ValueError):
        robust_mad_scores(np.array([1.0, 2.0]), ref)


def test_anomaly_benchmark_quality() -> None:
    report, model = run_anomaly_benchmark(seed=11)
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["pr_auc"] >= 0.80
    assert report["quality_gate_passed"] is True
    scored = model.score(model.reference[:5])
    assert scored.shape == (5,)
    with pytest.raises(ValueError):
        fit_anomaly_ensemble(model.reference, contamination=0.9)
    with pytest.raises(ValueError):
        model.score(np.ones((2, 2)))


def test_drift_statistics_are_near_zero_for_identical_samples() -> None:
    rng = np.random.default_rng(0)
    sample = rng.normal(size=400)
    assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-6)
    assert kl_divergence(sample, sample) == pytest.approx(0.0, abs=1e-6)
    assert wasserstein_distance(sample, sample) == pytest.approx(0.0)
    shifted = sample + 3.0
    assert population_stability_index(sample, shifted) > 0.25
    assert wasserstein_distance(sample, shifted) > 1.0


def test_drift_report_severity_and_validation() -> None:
    report = run_drift_benchmark(seed=19)
    scenarios = report["scenarios"]
    assert isinstance(scenarios, dict)
    assert scenarios["none"]["overall_severity"] == "OK"
    assert scenarios["severe"]["overall_severity"] == "CRITICAL"
    assert report["quality_gate_passed"] is True
    ref, cur, names = make_drift_pair(shift="none", seed=3)
    custom = evaluate_drift(ref, cur, feature_names=names, thresholds=DriftThresholds())
    assert custom["overall_severity"] == "OK"
    with pytest.raises(ValueError):
        make_drift_pair(shift="wild")
    with pytest.raises(ValueError):
        evaluate_drift(ref[:3], cur, feature_names=names)
    with pytest.raises(ValueError):
        evaluate_drift(ref, cur[:, :2], feature_names=names)
    with pytest.raises(ValueError):
        DriftThresholds(psi_warn=0.4, psi_critical=0.1).validate()
    with pytest.raises(ValueError):
        evaluate_drift(ref, cur, feature_names=("only_one",))
