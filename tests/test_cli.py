"""Benchmark CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

from ml_suite.cli import main


def test_benchmark_cli_writes_measured_results(tmp_path: Path) -> None:
    output = tmp_path / "latest_results.json"
    code = main(["benchmark", "--output", str(output)])
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["all_quality_gates_passed"] is True
    assert "ranking" in payload
    assert "forecasting" in payload
    assert "anomaly" in payload
    assert "drift" in payload
    assert payload["ranking"]["methods"]["pairwise_gbdt"]["ndcg@10"] > 0.5
