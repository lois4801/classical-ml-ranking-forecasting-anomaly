"""FastAPI contract tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ml_suite.api import create_app
from ml_suite.datasets import make_drift_pair, make_forecast_dataset


def _candidate(doc_id: str, scale: float) -> dict[str, object]:
    return {
        "document_id": doc_id,
        "bm25": 0.2 * scale,
        "semantic_similarity": 0.3 * scale,
        "title_overlap": 0.25 * scale,
        "freshness": 0.4 * scale,
        "popularity": 0.2 * scale,
        "category_match": 0.35 * scale,
        "price_affinity": 0.3 * scale,
        "engagement_rate": 0.2 * scale,
    }


def test_service_endpoints() -> None:
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["models_ready"] is True

        ranked = client.post(
            "/v1/rank",
            json={
                "query_id": "q-1",
                "method": "pairwise_gbdt",
                "candidates": [_candidate("low", 0.4), _candidate("high", 1.6), _candidate("mid", 1.0)],
            },
        )
        assert ranked.status_code == 200
        body = ranked.json()
        assert body["results"][0]["rank"] == 1
        assert len(body["results"]) == 3
        scores = [item["score"] for item in body["results"]]
        assert scores == sorted(scores, reverse=True)

        history = make_forecast_dataset(seed=7).values[:90].tolist()
        forecast = client.post("/v1/forecast", json={"history": history, "horizon": 4})
        assert forecast.status_code == 200
        payload = forecast.json()
        assert len(payload["point"]) == 4
        assert payload["lower"][0] <= payload["point"][0] <= payload["upper"][0]

        anomaly = client.post(
            "/v1/anomaly/score",
            json={"rows": [[42.0, 0.02, 0.45, 18.0, 24.0, 0.7], [120.0, 0.2, 0.95, 60.0, 80.0, 6.0]]},
        )
        assert anomaly.status_code == 200
        scores = anomaly.json()["scores"]
        assert scores[1]["score"] > scores[0]["score"]

        ref, cur, names = make_drift_pair(shift="severe", seed=19)
        drift = client.post(
            "/v1/drift/evaluate",
            json={
                "reference": ref[:200].tolist(),
                "current": cur[:200].tolist(),
                "feature_names": list(names),
            },
        )
        assert drift.status_code == 200
        assert drift.json()["overall_severity"] == "CRITICAL"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "ml_suite_requests_total" in metrics.text
        assert "ml_suite_request_latency_seconds_sum" in metrics.text


def test_validation_errors() -> None:
    with TestClient(create_app()) as client:
        bad_rank = client.post("/v1/rank", json={"query_id": "q", "candidates": []})
        assert bad_rank.status_code == 422

        short = client.post("/v1/forecast", json={"history": [1.0, 2.0], "horizon": 3})
        assert short.status_code == 422

        bad_width = client.post("/v1/anomaly/score", json={"rows": [[1.0, 2.0]]})
        assert bad_width.status_code == 422

        bad_drift = client.post(
            "/v1/drift/evaluate",
            json={"reference": [[1.0], [2.0]], "current": [[1.0], [2.0]]},
        )
        assert bad_drift.status_code == 422
