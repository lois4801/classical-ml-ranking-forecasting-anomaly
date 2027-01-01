"""Multivariate anomaly detection and statistical data-drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from ml_suite.datasets import make_anomaly_dataset, make_drift_pair

Severity = Literal["OK", "WARN", "CRITICAL"]
_SEVERITY_RANK = {"OK": 0, "WARN": 1, "CRITICAL": 2}


def robust_mad_scores(features: NDArray[np.float64], reference: NDArray[np.float64]) -> NDArray[np.float64]:
    """Maximum absolute modified z-score using median and MAD of the reference."""
    x = np.asarray(features, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or ref.ndim != 2 or x.shape[1] != ref.shape[1]:
        raise ValueError("feature matrices must be 2D with the same number of columns")
    median = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - median), axis=0)
    mad = np.where(mad < 1e-12, 1e-12, mad)
    modified = 0.6745 * (x - median) / mad
    return np.asarray(np.max(np.abs(modified), axis=1), dtype=np.float64)


def _minmax_from_reference(
    scores: NDArray[np.float64],
    reference_scores: NDArray[np.float64],
) -> NDArray[np.float64]:
    lo = float(np.min(reference_scores))
    hi = float(np.max(reference_scores))
    if hi - lo < 1e-12:
        return np.asarray(np.zeros_like(scores), dtype=np.float64)
    scaled = (scores - lo) / (hi - lo)
    return np.asarray(np.clip(scaled, 0.0, 1.5), dtype=np.float64)


@dataclass
class AnomalyEnsemble:
    """Isolation Forest plus robust MAD / modified z-score ensemble."""

    forest: IsolationForest
    reference: NDArray[np.float64]
    iforest_reference_scores: NDArray[np.float64]
    mad_reference_scores: NDArray[np.float64]
    threshold: float
    contamination: float

    def score(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.reference.shape[1]:
            raise ValueError("feature matrix does not match the fitted schema")
        # IsolationForest score_samples is higher for inliers; invert so higher = more anomalous.
        iforest = -np.asarray(self.forest.score_samples(x), dtype=np.float64)
        mad = robust_mad_scores(x, self.reference)
        iforest_n = _minmax_from_reference(iforest, self.iforest_reference_scores)
        mad_n = _minmax_from_reference(mad, self.mad_reference_scores)
        return np.asarray(0.55 * iforest_n + 0.45 * mad_n, dtype=np.float64)

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.int64]:
        return (self.score(features) >= self.threshold).astype(np.int64)


def fit_anomaly_ensemble(
    reference: NDArray[np.float64],
    contamination: float = 0.05,
    seed: int = 11,
) -> AnomalyEnsemble:
    if not 0.0 < contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5")
    ref = np.asarray(reference, dtype=np.float64)
    forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=seed,
    )
    forest.fit(ref)
    iforest_ref = -np.asarray(forest.score_samples(ref), dtype=np.float64)
    mad_ref = robust_mad_scores(ref, ref)
    model = AnomalyEnsemble(
        forest=forest,
        reference=ref,
        iforest_reference_scores=iforest_ref,
        mad_reference_scores=mad_ref,
        threshold=0.0,
        contamination=contamination,
    )
    train_scores = model.score(ref)
    model.threshold = float(np.quantile(train_scores, 1.0 - contamination))
    return model


def evaluate_anomaly_scores(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    predictions: NDArray[np.int64],
) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
    pr_auc = float(average_precision_score(labels, scores))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": pr_auc,
    }


def run_anomaly_benchmark(seed: int = 11) -> tuple[dict[str, object], AnomalyEnsemble]:
    dataset = make_anomaly_dataset(seed=seed)
    # Chronological-style split is unnecessary for i.i.d. rows; use a seeded holdout.
    rng = np.random.default_rng(seed)
    order = rng.permutation(dataset.features.shape[0])
    cut = int(0.65 * order.size)
    train_idx = order[:cut]
    test_idx = order[cut:]
    # Fit the detector on training rows that are labeled normal, which is the
    # standard semi-supervised setup. Labels are not used at scoring time.
    normal_train = train_idx[dataset.labels[train_idx] == 0]
    model = fit_anomaly_ensemble(dataset.features[normal_train], contamination=0.05, seed=seed)
    scores = model.score(dataset.features[test_idx])
    preds = model.predict(dataset.features[test_idx])
    metrics = evaluate_anomaly_scores(dataset.labels[test_idx], scores, preds)
    report: dict[str, object] = {
        "seed": seed,
        "n_train_normal": int(normal_train.size),
        "n_test": int(test_idx.size),
        "n_test_anomalies": int(np.sum(dataset.labels[test_idx] == 1)),
        "threshold": float(model.threshold),
        "metrics": metrics,
        "quality_gate_passed": bool(metrics["pr_auc"] >= 0.80 and metrics["f1"] >= 0.60),
    }
    return report, model


def _quantile_edges(reference: NDArray[np.float64], bins: int) -> NDArray[np.float64]:
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size < 3:
        lo = float(np.min(reference))
        hi = float(np.max(reference))
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
    edges = edges.astype(np.float64)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return np.asarray(edges, dtype=np.float64)


def _bin_proportions(
    values: NDArray[np.float64],
    edges: NDArray[np.float64],
    epsilon: float,
) -> NDArray[np.float64]:
    counts, _ = np.histogram(values, bins=edges)
    proportions = counts.astype(np.float64) + epsilon
    proportions /= proportions.sum()
    return proportions


def population_stability_index(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """PSI using reference quantile bins and additive smoothing."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must be non-empty")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    edges = _quantile_edges(ref, bins)
    p = _bin_proportions(ref, edges, epsilon)
    q = _bin_proportions(cur, edges, epsilon)
    return float(np.sum((q - p) * np.log(q / p)))


def kl_divergence(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Smoothed KL(reference || current) on shared reference quantile bins."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must be non-empty")
    edges = _quantile_edges(ref, bins)
    p = _bin_proportions(ref, edges, epsilon)
    q = _bin_proportions(cur, edges, epsilon)
    return float(np.sum(p * np.log(p / q)))


def ks_statistic_and_pvalue(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
) -> tuple[float, float]:
    result = stats.ks_2samp(
        np.asarray(reference, dtype=np.float64),
        np.asarray(current, dtype=np.float64),
        alternative="two-sided",
        method="asymp",
    )
    return float(result.statistic), float(result.pvalue)


def wasserstein_distance(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
) -> float:
    return float(stats.wasserstein_distance(reference, current))


@dataclass(frozen=True)
class DriftThresholds:
    """Severity cut-points. Wasserstein thresholds apply to the scale-normalized distance."""

    psi_warn: float = 0.10
    psi_critical: float = 0.25
    ks_warn: float = 0.10
    ks_critical: float = 0.20
    kl_warn: float = 0.05
    kl_critical: float = 0.20
    wasserstein_warn: float = 0.25
    wasserstein_critical: float = 0.60

    def validate(self) -> None:
        pairs = (
            (self.psi_warn, self.psi_critical, "psi"),
            (self.ks_warn, self.ks_critical, "ks"),
            (self.kl_warn, self.kl_critical, "kl"),
            (self.wasserstein_warn, self.wasserstein_critical, "wasserstein"),
        )
        for warn, critical, name in pairs:
            if warn < 0 or critical < warn:
                raise ValueError(f"{name} thresholds must satisfy 0 <= warn <= critical")


def _severity(value: float, warn: float, critical: float) -> Severity:
    if value >= critical:
        return "CRITICAL"
    if value >= warn:
        return "WARN"
    return "OK"


def _max_severity(levels: list[Severity]) -> Severity:
    return max(levels, key=lambda level: _SEVERITY_RANK[level])


def evaluate_drift(
    reference: NDArray[np.float64],
    current: NDArray[np.float64],
    feature_names: tuple[str, ...] | list[str] | None = None,
    thresholds: DriftThresholds | None = None,
    bins: int = 10,
) -> dict[str, object]:
    """Compare reference and current matrices and return a structured drift report."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.ndim != 2 or cur.ndim != 2:
        raise ValueError("reference and current must be 2D")
    if ref.shape[1] != cur.shape[1]:
        raise ValueError("reference and current must have the same number of features")
    if ref.shape[0] < 8 or cur.shape[0] < 8:
        raise ValueError("each sample must contain at least 8 rows")
    limits = thresholds or DriftThresholds()
    limits.validate()
    if feature_names is None:
        names = [f"feature_{i}" for i in range(ref.shape[1])]
    else:
        names = list(feature_names)
    if len(names) != ref.shape[1]:
        raise ValueError("feature_names length must match the number of columns")

    features: list[dict[str, object]] = []
    overall_levels: list[Severity] = []
    for i, name in enumerate(names):
        ref_col = ref[:, i]
        cur_col = cur[:, i]
        psi = population_stability_index(ref_col, cur_col, bins=bins)
        ks_stat, ks_p = ks_statistic_and_pvalue(ref_col, cur_col)
        kl = kl_divergence(ref_col, cur_col, bins=bins)
        w1 = wasserstein_distance(ref_col, cur_col)
        scale = float(np.std(ref_col))
        if scale < 1e-12:
            scale = 1.0
        w1_norm = w1 / scale
        metric_severity: dict[str, Severity] = {
            "psi": _severity(psi, limits.psi_warn, limits.psi_critical),
            "ks": _severity(ks_stat, limits.ks_warn, limits.ks_critical),
            "kl": _severity(kl, limits.kl_warn, limits.kl_critical),
            "wasserstein": _severity(
                w1_norm,
                limits.wasserstein_warn,
                limits.wasserstein_critical,
            ),
        }
        feature_severity = _max_severity(list(metric_severity.values()))
        overall_levels.append(feature_severity)
        features.append(
            {
                "feature": name,
                "psi": psi,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_p,
                "kl_divergence": kl,
                "wasserstein": w1,
                "wasserstein_normalized": w1_norm,
                "metric_severity": metric_severity,
                "severity": feature_severity,
            }
        )

    overall = _max_severity(overall_levels) if overall_levels else "OK"
    counts = {
        "OK": sum(1 for item in features if item["severity"] == "OK"),
        "WARN": sum(1 for item in features if item["severity"] == "WARN"),
        "CRITICAL": sum(1 for item in features if item["severity"] == "CRITICAL"),
    }
    return {
        "overall_severity": overall,
        "n_reference": int(ref.shape[0]),
        "n_current": int(cur.shape[0]),
        "bins": bins,
        "severity_counts": counts,
        "thresholds": {
            "psi_warn": limits.psi_warn,
            "psi_critical": limits.psi_critical,
            "ks_warn": limits.ks_warn,
            "ks_critical": limits.ks_critical,
            "kl_warn": limits.kl_warn,
            "kl_critical": limits.kl_critical,
            "wasserstein_warn": limits.wasserstein_warn,
            "wasserstein_critical": limits.wasserstein_critical,
        },
        "features": features,
    }


def run_drift_benchmark(seed: int = 19) -> dict[str, object]:
    scenarios: dict[str, object] = {}
    for shift in ("none", "moderate", "severe"):
        ref, cur, names = make_drift_pair(shift=shift, seed=seed)
        scenarios[shift] = evaluate_drift(ref, cur, feature_names=names)
    stable = scenarios["none"]
    moderate = scenarios["moderate"]
    severe = scenarios["severe"]
    assert isinstance(stable, dict)
    assert isinstance(moderate, dict)
    assert isinstance(severe, dict)
    passed = (
        stable["overall_severity"] == "OK"
        and moderate["overall_severity"] in {"WARN", "CRITICAL"}
        and severe["overall_severity"] == "CRITICAL"
    )
    return {
        "seed": seed,
        "scenarios": scenarios,
        "quality_gate_passed": bool(passed),
    }
