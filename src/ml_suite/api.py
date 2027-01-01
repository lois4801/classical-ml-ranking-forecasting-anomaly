"""FastAPI inference and drift service for the classical ML suite."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from ml_suite.datasets import RANKING_FEATURES, make_anomaly_dataset, make_ranking_dataset
from ml_suite.drift_anomaly import AnomalyEnsemble, DriftThresholds, evaluate_drift, fit_anomaly_ensemble
from ml_suite.forecasting import MIN_HISTORY, ForecastEngine, run_forecast_benchmark
from ml_suite.ranking import RankingEngine, fit_ranking_engine, split_queries


class MetricsRegistry:
    """In-process Prometheus counters and latency sums."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self.latency_sum: dict[tuple[str, str], float] = defaultdict(float)
        self.latency_count: dict[tuple[str, str], int] = defaultdict(int)

    def observe(self, method: str, endpoint: str, status: int, latency: float) -> None:
        with self._lock:
            self.requests[(method, endpoint, str(status))] += 1
            self.latency_sum[(method, endpoint)] += latency
            self.latency_count[(method, endpoint)] += 1

    def render(self) -> str:
        lines = [
            "# HELP ml_suite_requests_total Total HTTP requests.",
            "# TYPE ml_suite_requests_total counter",
        ]
        with self._lock:
            for (method, endpoint, status), count in sorted(self.requests.items()):
                lines.append(
                    
                        f'ml_suite_requests_total{{method="{method}",endpoint="{endpoint}",'
                        f'status="{status}"}} {count}'
                    
                )
            lines.append("# HELP ml_suite_request_latency_seconds Request latency in seconds.")
            lines.append("# TYPE ml_suite_request_latency_seconds summary")
            for (method, endpoint), total in sorted(self.latency_sum.items()):
                count = self.latency_count[(method, endpoint)]
                lines.append(
                    
                        f'ml_suite_request_latency_seconds_sum{{method="{method}",'
                        f'endpoint="{endpoint}"}} {total:.9f}'
                    
                )
                lines.append(
                    
                        f'ml_suite_request_latency_seconds_count{{method="{method}",'
                        f'endpoint="{endpoint}"}} {count}'
                    
                )
        return "\n".join(lines) + "\n"


class CandidateFeatures(BaseModel):
    document_id: str = Field(min_length=1, max_length=128)
    bm25: float
    semantic_similarity: float
    title_overlap: float
    freshness: float
    popularity: float
    category_match: float
    price_affinity: float
    engagement_rate: float


class RankRequest(BaseModel):
    query_id: str = Field(min_length=1, max_length=128)
    method: Literal["baseline_bm25", "pointwise_gbdt", "pairwise_gbdt"] = "pairwise_gbdt"
    candidates: list[CandidateFeatures] = Field(min_length=1, max_length=200)


class RankedDocument(BaseModel):
    document_id: str
    score: float
    rank: int


class RankResponse(BaseModel):
    query_id: str
    method: str
    results: list[RankedDocument]


class ForecastRequest(BaseModel):
    history: list[float] = Field(min_length=MIN_HISTORY, max_length=5000)
    horizon: int = Field(default=7, ge=1, le=28)
    start_day: int | None = Field(default=None, ge=0)

    @field_validator("history")
    @classmethod
    def finite_history(cls, values: list[float]) -> list[float]:
        if not all(np.isfinite(values)):
            raise ValueError("history must contain only finite numbers")
        return values


class ForecastResponse(BaseModel):
    horizon: int
    point: list[float]
    lower: list[float]
    upper: list[float]
    interval_radius: float
    residual_correction_weight: float
    ridge_weight: float


class AnomalyRequest(BaseModel):
    rows: list[list[float]] = Field(min_length=1, max_length=2000)

    @field_validator("rows")
    @classmethod
    def rectangular(cls, rows: list[list[float]]) -> list[list[float]]:
        width = len(rows[0])
        if width == 0:
            raise ValueError("rows must contain features")
        for row in rows:
            if len(row) != width:
                raise ValueError("all rows must have the same number of features")
            if not all(np.isfinite(row)):
                raise ValueError("rows must contain only finite numbers")
        return rows


class AnomalyScore(BaseModel):
    index: int
    score: float
    is_anomaly: bool


class AnomalyResponse(BaseModel):
    threshold: float
    scores: list[AnomalyScore]


class DriftRequest(BaseModel):
    reference: list[list[float]] = Field(min_length=8, max_length=20000)
    current: list[list[float]] = Field(min_length=8, max_length=20000)
    feature_names: list[str] | None = None
    psi_warn: float = Field(default=0.10, ge=0.0)
    psi_critical: float = Field(default=0.25, ge=0.0)
    ks_warn: float = Field(default=0.10, ge=0.0)
    ks_critical: float = Field(default=0.20, ge=0.0)
    kl_warn: float = Field(default=0.05, ge=0.0)
    kl_critical: float = Field(default=0.20, ge=0.0)
    wasserstein_warn: float = Field(default=0.25, ge=0.0)
    wasserstein_critical: float = Field(default=0.60, ge=0.0)


class HealthResponse(BaseModel):
    status: str
    models_ready: bool
    service: str


class ServiceState:
    def __init__(self) -> None:
        self.ranker: RankingEngine | None = None
        self.forecaster: ForecastEngine | None = None
        self.anomaly: AnomalyEnsemble | None = None
        self.anomaly_width: int = 0
        self.metrics = MetricsRegistry()

    @property
    def ready(self) -> bool:
        return self.ranker is not None and self.forecaster is not None and self.anomaly is not None


def _train_state(state: ServiceState) -> None:
    ranking = make_ranking_dataset(seed=42)
    train_mask, _ = split_queries(ranking.query_ids, test_fraction=0.30, seed=42)
    train = type(ranking)(
        features=ranking.features[train_mask],
        relevance=ranking.relevance[train_mask],
        query_ids=ranking.query_ids[train_mask],
        feature_names=ranking.feature_names,
    )
    state.ranker = fit_ranking_engine(train, seed=42)
    _, forecaster = run_forecast_benchmark(seed=7)
    state.forecaster = forecaster
    anomalies = make_anomaly_dataset(seed=11)
    normal = anomalies.features[anomalies.labels == 0]
    state.anomaly = fit_anomaly_ensemble(normal, contamination=0.05, seed=11)
    state.anomaly_width = int(normal.shape[1])


def create_app() -> FastAPI:
    state = ServiceState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _train_state(state)
        yield

    app = FastAPI(
        title="Classical ML Ranking, Forecasting, and Drift Service",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = state

    @app.middleware("http")
    async def record_metrics(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        route = request.url.path
        state.metrics.observe(request.method, route, response.status_code, elapsed)
        return response

    def require_ready() -> ServiceState:
        if not state.ready:
            raise HTTPException(status_code=503, detail="models are not ready")
        return state

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if state.ready else "starting",
            models_ready=state.ready,
            service="classical-ml-ranking-forecasting-anomaly",
        )

    @app.post("/v1/rank", response_model=RankResponse)
    def rank(payload: RankRequest) -> RankResponse:
        service = require_ready()
        assert service.ranker is not None
        matrix = np.array(
            [
                [
                    item.bm25,
                    item.semantic_similarity,
                    item.title_overlap,
                    item.freshness,
                    item.popularity,
                    item.category_match,
                    item.price_affinity,
                    item.engagement_rate,
                ]
                for item in payload.candidates
            ],
            dtype=np.float64,
        )
        query_ids = np.zeros(matrix.shape[0], dtype=np.int64)
        scores = service.ranker.score(matrix, query_ids, method=payload.method)
        order = np.lexsort((np.arange(scores.size), -scores))
        results = [
            RankedDocument(
                document_id=payload.candidates[int(idx)].document_id,
                score=float(scores[int(idx)]),
                rank=rank_pos + 1,
            )
            for rank_pos, idx in enumerate(order)
        ]
        return RankResponse(query_id=payload.query_id, method=payload.method, results=results)

    @app.post("/v1/forecast", response_model=ForecastResponse)
    def forecast(payload: ForecastRequest) -> ForecastResponse:
        service = require_ready()
        assert service.forecaster is not None
        history = np.asarray(payload.history, dtype=np.float64)
        start_day = payload.start_day if payload.start_day is not None else int(history.size)
        try:
            output = service.forecaster.forecast(history, start_day, payload.horizon)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        radius = float(output["interval_radius"][0])
        return ForecastResponse(
            horizon=payload.horizon,
            point=output["point"],
            lower=output["lower"],
            upper=output["upper"],
            interval_radius=radius,
            residual_correction_weight=float(service.forecaster.correction_weight),
            ridge_weight=float(1.0 - service.forecaster.correction_weight),
        )

    @app.post("/v1/anomaly/score", response_model=AnomalyResponse)
    def anomaly_score(payload: AnomalyRequest) -> AnomalyResponse:
        service = require_ready()
        assert service.anomaly is not None
        matrix = np.asarray(payload.rows, dtype=np.float64)
        if matrix.shape[1] != service.anomaly_width:
            raise HTTPException(
                status_code=422,
                detail=f"expected {service.anomaly_width} features per row",
            )
        scores = service.anomaly.score(matrix)
        preds = service.anomaly.predict(matrix)
        return AnomalyResponse(
            threshold=float(service.anomaly.threshold),
            scores=[
                AnomalyScore(index=i, score=float(scores[i]), is_anomaly=bool(preds[i]))
                for i in range(scores.size)
            ],
        )

    @app.post("/v1/drift/evaluate")
    def drift_evaluate(payload: DriftRequest) -> dict[str, object]:
        reference = np.asarray(payload.reference, dtype=np.float64)
        current = np.asarray(payload.current, dtype=np.float64)
        if reference.ndim != 2 or current.ndim != 2:
            raise HTTPException(status_code=422, detail="reference and current must be 2D")
        thresholds = DriftThresholds(
            psi_warn=payload.psi_warn,
            psi_critical=payload.psi_critical,
            ks_warn=payload.ks_warn,
            ks_critical=payload.ks_critical,
            kl_warn=payload.kl_warn,
            kl_critical=payload.kl_critical,
            wasserstein_warn=payload.wasserstein_warn,
            wasserstein_critical=payload.wasserstein_critical,
        )
        try:
            return evaluate_drift(
                reference,
                current,
                feature_names=payload.feature_names,
                thresholds=thresholds,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(state.metrics.render(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()

# Re-export feature schema for clients and tests.
RANKING_FEATURE_ORDER = RANKING_FEATURES
