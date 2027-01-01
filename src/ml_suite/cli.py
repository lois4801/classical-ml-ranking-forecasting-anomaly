"""Reproducible benchmark CLI for the classical ML suite."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from ml_suite import __version__
from ml_suite.drift_anomaly import run_anomaly_benchmark, run_drift_benchmark
from ml_suite.forecasting import run_forecast_benchmark
from ml_suite.ranking import run_ranking_benchmark


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    return value


def run_benchmark(output: Path) -> dict[str, Any]:
    ranking = run_ranking_benchmark()
    forecasting, _ = run_forecast_benchmark()
    anomaly, _ = run_anomaly_benchmark()
    drift = run_drift_benchmark()
    gates = {
        "ranking": bool(ranking["quality_gate_passed"]),
        "forecasting": bool(forecasting["quality_gate_passed"]),
        "anomaly": bool(anomaly["quality_gate_passed"]),
        "drift": bool(drift["quality_gate_passed"]),
    }
    payload: dict[str, Any] = {
        "suite": "classical-ml-ranking-forecasting-anomaly",
        "version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "ranking": ranking,
        "forecasting": forecasting,
        "anomaly": anomaly,
        "drift": drift,
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml_suite", description="Classical ML benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="Run ranking, forecasting, anomaly, and drift benchmarks")
    bench.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/latest_results.json"),
        help="Path for the measured JSON report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        payload = run_benchmark(args.output)
        summary = {
            "output": str(args.output),
            "all_quality_gates_passed": payload["all_quality_gates_passed"],
        }
        print(json.dumps(summary))
        return 0 if payload["all_quality_gates_passed"] else 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
