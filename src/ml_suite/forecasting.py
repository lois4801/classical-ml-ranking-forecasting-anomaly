"""Demand forecasting with leakage-safe features and rolling-origin validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_suite.datasets import make_forecast_dataset
from ml_suite.metrics import mae, mape, rmse, smape

LAGS: tuple[int, ...] = (1, 7, 14, 28)
MIN_HISTORY = 35
SEASON = 7


def _calendar_features(day_index: int) -> list[float]:
    dow = float(day_index % 7)
    doy = float(day_index % 365)
    month = float((day_index % 365) // 30)
    weekend = 1.0 if dow >= 5 else 0.0
    feats = [dow, month, weekend]
    for harmonic in (1.0, 2.0):
        feats.append(float(np.sin(2.0 * np.pi * harmonic * dow / 7.0)))
        feats.append(float(np.cos(2.0 * np.pi * harmonic * dow / 7.0)))
        feats.append(float(np.sin(2.0 * np.pi * harmonic * doy / 365.25)))
        feats.append(float(np.cos(2.0 * np.pi * harmonic * doy / 365.25)))
    return feats


def feature_row(history: NDArray[np.float64], day_index: int) -> NDArray[np.float64]:
    """Features for the next point, using only observations already in ``history``.

    ``history`` ends at the day immediately before ``day_index``.
    """
    hist = np.asarray(history, dtype=np.float64)
    if hist.size < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} historical observations")
    values = _calendar_features(day_index)
    for lag in LAGS:
        values.append(float(hist[-lag]))
    past7 = hist[-7:]
    past28 = hist[-28:]
    values.append(float(np.mean(past7)))
    values.append(float(np.std(past7)))
    values.append(float(np.mean(past28)))
    values.append(float(np.std(past28)))
    values.append(float(hist[-1] - hist[-8]))
    return np.asarray(values, dtype=np.float64)


def build_supervised(
    values: NDArray[np.float64],
    day_index: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build one-step supervised rows.

    Returns features, level targets, and seasonal-difference targets
    ``y[t] - y[t-7]``. Each row only sees strictly earlier targets.
    """
    y = np.asarray(values, dtype=np.float64)
    days = np.asarray(day_index, dtype=np.int64)
    if y.size != days.size:
        raise ValueError("values and day_index must have the same length")
    rows: list[NDArray[np.float64]] = []
    targets: list[float] = []
    diffs: list[float] = []
    for t in range(MIN_HISTORY, y.size):
        rows.append(feature_row(y[:t], int(days[t])))
        targets.append(float(y[t]))
        diffs.append(float(y[t] - y[t - SEASON]))
    return (
        np.vstack(rows),
        np.asarray(targets, dtype=np.float64),
        np.asarray(diffs, dtype=np.float64),
    )


def _fit_models(
    x: NDArray[np.float64],
    y_level: NDArray[np.float64],
    y_diff: NDArray[np.float64],
    seed: int,
) -> tuple[HistGradientBoostingRegressor, Pipeline, HistGradientBoostingRegressor]:
    """Fit a seasonal-difference GBDT, a level Ridge model, and a residual GBDT.

    The residual booster learns the nonlinear remainder left by Ridge. The
    ensemble is Ridge plus a calibration-selected fraction of that remainder.
    """
    gbdt = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=180,
        l2_regularization=0.15,
        random_state=seed,
    )
    gbdt.fit(x, y_diff)
    ridge = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.5)),
        ]
    )
    ridge.fit(x, y_level)
    residual = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=140,
        l2_regularization=0.2,
        random_state=seed,
    )
    residual.fit(x, y_level - np.asarray(ridge.predict(x), dtype=np.float64))
    return gbdt, ridge, residual


def _recursive_components(
    history: NDArray[np.float64],
    start_day: int,
    horizon: int,
    gbdt: HistGradientBoostingRegressor,
    ridge: Pipeline,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recursive multi-step paths for the difference-GBDT and the Ridge model."""
    hist_g = list(np.asarray(history, dtype=np.float64))
    hist_r = list(np.asarray(history, dtype=np.float64))
    gbdt_path: list[float] = []
    ridge_path: list[float] = []
    for step in range(horizon):
        day = start_day + step
        row_g = feature_row(np.asarray(hist_g, dtype=np.float64), day).reshape(1, -1)
        row_r = feature_row(np.asarray(hist_r, dtype=np.float64), day).reshape(1, -1)
        seasonal_base = float(hist_g[-SEASON])
        pg = seasonal_base + float(gbdt.predict(row_g)[0])
        pr = float(ridge.predict(row_r)[0])
        gbdt_path.append(pg)
        ridge_path.append(pr)
        hist_g.append(pg)
        hist_r.append(pr)
    return (
        np.asarray(gbdt_path, dtype=np.float64),
        np.asarray(ridge_path, dtype=np.float64),
    )


def _recursive_corrected(
    history: NDArray[np.float64],
    start_day: int,
    horizon: int,
    ridge: Pipeline,
    residual: HistGradientBoostingRegressor,
) -> NDArray[np.float64]:
    """Recursive Ridge forecast plus a gradient-boosted residual correction."""
    hist = list(np.asarray(history, dtype=np.float64))
    path: list[float] = []
    for step in range(horizon):
        row = feature_row(np.asarray(hist, dtype=np.float64), start_day + step).reshape(1, -1)
        pred = float(ridge.predict(row)[0]) + float(residual.predict(row)[0])
        path.append(pred)
        hist.append(pred)
    return np.asarray(path, dtype=np.float64)


def _seasonal_naive(history: NDArray[np.float64], horizon: int, season: int = SEASON) -> NDArray[np.float64]:
    hist = np.asarray(history, dtype=np.float64)
    out = np.empty(horizon, dtype=np.float64)
    for step in range(horizon):
        out[step] = hist[-season + (step % season)]
    return out


def conformal_quantile(abs_residuals: NDArray[np.float64], alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile of absolute residuals."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    residuals = np.sort(np.asarray(abs_residuals, dtype=np.float64))
    n = residuals.size
    if n == 0:
        raise ValueError("need at least one calibration residual")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(residuals[rank - 1])


def trailing_scale(history: NDArray[np.float64], window: int = 28) -> float:
    hist = np.asarray(history, dtype=np.float64)
    scale = float(np.std(hist[-window:]))
    return scale if scale > 1e-6 else 1.0


@dataclass
class ForecastEngine:
    """Ridge forecaster corrected by a gradient-boosted residual model."""

    gbdt: HistGradientBoostingRegressor
    ridge: Pipeline
    residual: HistGradientBoostingRegressor
    correction_weight: float
    normalized_radius: float
    alpha: float

    def forecast(self, history: NDArray[np.float64], start_day: int, horizon: int) -> dict[str, list[float]]:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        hist = np.asarray(history, dtype=np.float64)
        _, ridge_path = _recursive_components(hist, start_day, horizon, self.gbdt, self.ridge)
        corrected = _recursive_corrected(hist, start_day, horizon, self.ridge, self.residual)
        point = (1.0 - self.correction_weight) * ridge_path + self.correction_weight * corrected
        radius = self.normalized_radius * trailing_scale(hist)
        lower = point - radius
        upper = point + radius
        return {
            "point": [float(v) for v in point],
            "lower": [float(v) for v in lower],
            "upper": [float(v) for v in upper],
            "interval_radius": [float(radius)] * horizon,
        }


def _choose_weight(
    actual: NDArray[np.float64],
    corrected: NDArray[np.float64],
    ridge_pred: NDArray[np.float64],
) -> float:
    best_weight = 0.0
    best_mae = float("inf")
    for weight in np.linspace(0.0, 1.0, 21):
        blended = (1.0 - weight) * ridge_pred + weight * corrected
        score = mae(actual, blended)
        if score < best_mae - 1e-12:
            best_mae = score
            best_weight = float(weight)
    return best_weight


def run_forecast_benchmark(
    horizon: int = 7,
    seed: int = 7,
    alpha: float = 0.10,
) -> tuple[dict[str, object], ForecastEngine]:
    """Rolling-origin evaluation with a chronological calibration / evaluation split.

    Models are refit at each origin using only data available at that origin.
    The residual-correction weight is chosen on earlier origins. Prediction
    intervals use scale-normalized conformal residuals and are updated after
    each evaluation origin is observed, which is valid walk-forward adaptive
    conformal calibration.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    dataset = make_forecast_dataset(seed=seed)
    values = dataset.values
    days = dataset.day_index
    n = values.size

    initial_train = 420
    origins = list(range(initial_train, n - horizon + 1, horizon))
    if len(origins) < 8:
        raise RuntimeError("not enough rolling origins")

    records: list[dict[str, object]] = []
    for origin in origins:
        history = values[:origin]
        future = values[origin : origin + horizon]
        x_train, y_level, y_diff = build_supervised(history, days[:origin])
        gbdt, ridge, residual = _fit_models(x_train, y_level, y_diff, seed=seed)
        gbdt_path, ridge_path = _recursive_components(
            history,
            int(days[origin]),
            horizon,
            gbdt,
            ridge,
        )
        corrected = _recursive_corrected(history, int(days[origin]), horizon, ridge, residual)
        records.append(
            {
                "actual": future.astype(np.float64),
                "gbdt": gbdt_path,
                "ridge": ridge_path,
                "corrected": corrected,
                "naive": _seasonal_naive(history, horizon),
                "scale": trailing_scale(history),
            }
        )

    split = max(3, len(records) // 2)
    calibration = records[:split]
    evaluation = records[split:]

    def concat(rows: list[dict[str, object]], key: str) -> NDArray[np.float64]:
        return np.concatenate([np.asarray(row[key], dtype=np.float64) for row in rows])

    def blend(row: dict[str, object], weight: float) -> NDArray[np.float64]:
        ridge_pred = np.asarray(row["ridge"], dtype=np.float64)
        corrected = np.asarray(row["corrected"], dtype=np.float64)
        blended = (1.0 - weight) * ridge_pred + weight * corrected
        return np.asarray(blended, dtype=np.float64)

    cal_actual = concat(calibration, "actual")
    cal_corrected = concat(calibration, "corrected")
    cal_ridge = concat(calibration, "ridge")
    weight = _choose_weight(cal_actual, cal_corrected, cal_ridge)

    window: list[float] = []
    for row in calibration:
        actual = np.asarray(row["actual"], dtype=np.float64)
        scale = float(np.asarray(row["scale"]).reshape(-1)[0])
        window.extend((np.abs(actual - blend(row, weight)) / scale).tolist())

    eval_actual = concat(evaluation, "actual")
    eval_gbdt = concat(evaluation, "gbdt")
    eval_ridge = concat(evaluation, "ridge")
    eval_naive = concat(evaluation, "naive")
    eval_ensemble = np.concatenate([blend(row, weight) for row in evaluation])

    covered_flags: list[bool] = []
    radii: list[float] = []
    for row in evaluation:
        radius_norm = conformal_quantile(np.asarray(window[-210:], dtype=np.float64), alpha=alpha)
        actual = np.asarray(row["actual"], dtype=np.float64)
        predicted = blend(row, weight)
        scale = float(np.asarray(row["scale"]).reshape(-1)[0])
        radius = radius_norm * scale
        radii.append(radius)
        covered_flags.extend((np.abs(actual - predicted) <= radius).tolist())
        # Reveal this origin only after its interval has been scored.
        window.extend((np.abs(actual - predicted) / scale).tolist())
    covered = float(np.mean(covered_flags))
    final_radius_norm = conformal_quantile(np.asarray(window[-210:], dtype=np.float64), alpha=alpha)

    def pack(pred: NDArray[np.float64]) -> dict[str, float]:
        return {
            "mae": mae(eval_actual, pred),
            "rmse": rmse(eval_actual, pred),
            "mape": mape(eval_actual, pred),
            "smape": smape(eval_actual, pred),
        }

    metrics = {
        "seasonal_naive": pack(eval_naive),
        "gbdt": pack(eval_gbdt),
        "ridge": pack(eval_ridge),
        "ensemble": pack(eval_ensemble),
    }
    ensemble_mae = metrics["ensemble"]["mae"]
    naive_mae = metrics["seasonal_naive"]["mae"]

    x_all, y_all, d_all = build_supervised(values, days)
    gbdt_all, ridge_all, residual_all = _fit_models(x_all, y_all, d_all, seed=seed)
    engine = ForecastEngine(
        gbdt=gbdt_all,
        ridge=ridge_all,
        residual=residual_all,
        correction_weight=weight,
        normalized_radius=final_radius_norm,
        alpha=alpha,
    )
    report: dict[str, object] = {
        "horizon": horizon,
        "seed": seed,
        "n_days": int(n),
        "n_origins": len(origins),
        "n_calibration_origins": len(calibration),
        "n_evaluation_origins": len(evaluation),
        "residual_correction_weight": float(weight),
        "ridge_weight": float(1.0 - weight),
        "conformal_alpha": alpha,
        "conformal_method": "walk_forward_adaptive_normalized_conformal",
        "conformal_normalized_radius": float(final_radius_norm),
        "mean_evaluation_interval_radius": float(np.mean(radii)),
        "interval_coverage": covered,
        "nominal_coverage": float(1.0 - alpha),
        "metrics": metrics,
        "mae_lift_vs_seasonal_naive": float(naive_mae - ensemble_mae),
        "quality_gate_passed": bool(ensemble_mae < naive_mae and covered >= (1.0 - alpha) - 0.08),
    }
    return report, engine
