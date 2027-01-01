<div align="center">

<img src="docs/banner.svg" alt="Classical ML ranking, forecasting, anomaly detection, and statistical drift monitor" width="1000">

<br/>

[![CI](https://github.com/lois4801/classical-ml-ranking-forecasting-anomaly/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/classical-ml-ranking-forecasting-anomaly/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-10B981?style=flat-square)
![Focus](https://img.shields.io/badge/focus-ranking%20%7C%20forecasting%20%7C%20drift-F59E0B?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p>A deterministic classical machine-learning suite for <strong>learning-to-rank</strong>, <strong>walk-forward demand forecasting</strong>, <strong>multivariate anomaly detection</strong>, and <strong>statistical data-drift monitoring</strong>, served through a typed FastAPI API.</p>

</div>

## Animated architecture

<div align="center">
  <img src="docs/architecture.gif" alt="Animated architecture from ingestion through ranking and forecasting, drift and anomaly detection, and the FastAPI metrics service" width="1000">
</div>

The animation follows four stages: seeded ingestion, ranking and forecasting, drift and anomaly scoring, and the FastAPI / Prometheus surface. Gold pulses travel the connectors, the active stage eases into an emerald-gold highlight, and the lower arc returns to ingestion so the loop is continuous.

```mermaid
flowchart LR
    A[Seeded ingestion] --> B[Learning to rank]
    A --> C[Walk-forward forecasting]
    B --> D[Drift and anomaly monitor]
    C --> D
    D --> E[FastAPI and Prometheus]
    E --> A

    classDef canvas fill:#090D12,stroke:#10B981,color:#F8FAFC,stroke-width:2px
    classDef gold fill:#1A1408,stroke:#F59E0B,color:#FDE68A,stroke-width:2px
    classDef emerald fill:#06281F,stroke:#10B981,color:#D1FAE5,stroke-width:2px
    class A canvas
    class B,C emerald
    class D,E gold
```

## What this repository proves

| Capability | Implementation |
| --- | --- |
| Learning to rank | Query-group z-score normalization, pointwise `HistGradientBoostingRegressor`, and pairwise `HistGradientBoostingClassifier` on within-query feature differences. Compared with a BM25 baseline. |
| Ranking metrics | Exact `NDCG@k`, `MRR`, `MAP@k`, and `Precision@k`, averaged across held-out query groups. |
| Forecasting | Calendar, Fourier, lag, and rolling features. Seasonal-difference gradient boosting plus Ridge, combined by a residual-correction ensemble. |
| Temporal validation | Rolling-origin walk-forward cross-validation. Features for time `t` use only observations before `t`. Ensemble weights are chosen on earlier origins. |
| Prediction intervals | Scale-normalized split-conformal residual quantiles, updated walk-forward after each evaluation origin is scored. |
| Anomaly detection | `IsolationForest` plus robust MAD modified z-scores, evaluated with precision, recall, F1, and PR-AUC. |
| Drift monitoring | PSI, two-sample KS statistic and p-value, smoothed KL divergence, and Wasserstein-1 distance, with `OK` / `WARN` / `CRITICAL` severity. |
| Service | `GET /health`, `POST /v1/rank`, `POST /v1/forecast`, `POST /v1/anomaly/score`, `POST /v1/drift/evaluate`, `GET /metrics`. |

All datasets are synthetic and seeded. The repository contains no private application code and no credentials.

## Measured benchmark results

Numbers below are copied from `benchmarks/latest_results.json`, produced by `python -m ml_suite.cli benchmark` on Python 3.12.16, NumPy 2.6.0, and scikit-learn 1.10.0. All four quality gates passed.

### Learning to rank

Held-out evaluation: 66 queries, 1,211 documents, query-disjoint split, `k = 10`.

| Method | NDCG@10 | MRR | MAP@10 | Precision@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 baseline | 0.5006041808795794 | 0.7606060606060606 | 0.4120793751002084 | 0.5121212121212121 |
| Pointwise GBDT | 0.9252130781146617 | 1.0 | 0.8851703209342098 | 0.7560606060606061 |
| Pairwise GBDT | 0.941512127154133 | 1.0 | 0.9064665050924972 | 0.7681818181818182 |

Best method: **pairwise GBDT**. NDCG@10 lift versus BM25: **0.44090794627455365**.

### Forecasting

840 daily observations, horizon 7, 60 rolling origins, 30 calibration origins and 30 evaluation origins. Ensemble = 0.8 × Ridge + 0.2 × residual-corrected Ridge.

| Method | MAE | RMSE | MAPE | sMAPE |
| --- | ---: | ---: | ---: | ---: |
| Seasonal naive | 5.338654028744013 | 8.028090409623294 | 3.7951225743071735 | 3.8233442290145137 |
| Seasonal-difference GBDT | 4.877225298043163 | 7.393213681950379 | 3.4358611005108286 | 3.455844253648622 |
| Ridge | 3.734252378735532 | 5.711451930927238 | 2.6398413948728376 | 2.6707848616273493 |
| Residual ensemble | 3.7226897967736736 | 5.706181672356168 | 2.630140360460482 | 2.6612627834486315 |

Interval coverage on the evaluation origins: **0.8714285714285714** against a nominal **0.9**. Mean evaluation interval radius: **6.668915789648912**.

### Anomaly detection

Holdout: 592 rows, 28 labeled anomalies. Threshold: 0.5901983756766637.

| Precision | Recall | F1 | PR-AUC |
| ---: | ---: | ---: | ---: |
| 0.56 | 1.0 | 0.717948717948718 | 0.9907304930519216 |

### Drift scenarios

| Scenario | Overall severity | OK | WARN | CRITICAL |
| --- | --- | ---: | ---: | ---: |
| Stable | OK | 4 | 0 | 0 |
| Moderate shift | CRITICAL | 2 | 1 | 1 |
| Severe shift | CRITICAL | 0 | 0 | 4 |

## Quick start

```bash
python -m pip install -e ".[dev]"
ruff check .
mypy src
pytest --cov=ml_suite --cov-report=term-missing --cov-fail-under=85
python -m ml_suite.cli benchmark
uvicorn ml_suite.api:app --host 0.0.0.0 --port 8080
```

## API examples

```bash
curl -s http://127.0.0.1:8080/health

curl -s http://127.0.0.1:8080/v1/rank \
  -H 'content-type: application/json' \
  -d '{"query_id":"q-1","method":"pairwise_gbdt","candidates":[{"document_id":"a","bm25":0.2,"semantic_similarity":0.3,"title_overlap":0.2,"freshness":0.4,"popularity":0.2,"category_match":0.3,"price_affinity":0.3,"engagement_rate":0.2},{"document_id":"b","bm25":0.8,"semantic_similarity":0.9,"title_overlap":0.7,"freshness":0.8,"popularity":0.6,"category_match":0.9,"price_affinity":0.7,"engagement_rate":0.6}]}'

curl -s http://127.0.0.1:8080/metrics
```

`POST /v1/forecast` expects at least 35 finite history values and a horizon from 1 to 28. `POST /v1/anomaly/score` expects rows with 6 operational features. `POST /v1/drift/evaluate` expects reference and current matrices with at least 8 rows and matching column counts. Drift thresholds are optional request fields.

## Design trade-offs

- **Query-group normalization** makes ranking features relative within a query. It assumes the candidate set for a query is available together, which is true for offline reranking and for the request-scoped `/v1/rank` endpoint.
- **Pairwise scoring** compares each document with the other documents in its query. That is quadratic in the candidate count, which is acceptable for reranking lists of tens of documents and is not a first-stage retrieval index.
- **Gradient-boosted trees do not extrapolate a linear trend.** The standalone forecaster therefore models the seasonal difference `y[t] - y[t-7]`. The served ensemble keeps Ridge as the level model and adds a shrunken gradient-boosted residual correction, with the correction weight selected only on calibration origins.
- **Recursive multi-step forecasts** feed predictions back as lags. Errors can accumulate across the horizon; the benchmark scores the full 7-day path rather than one-step fits.
- **Conformal coverage** is not guaranteed when later residuals are heavier than calibration residuals. The reported interval uses normalized residuals and refreshes the calibration window after each evaluated origin, so later intervals can widen without using future outcomes.
- **Wasserstein distance is scale-dependent.** Severity uses the distance divided by the reference standard deviation, while the raw distance is still reported.
- **Anomaly thresholds** are set from the training-score quantile implied by contamination. Precision on the holdout is therefore threshold-dependent; PR-AUC measures ranking quality independently of that cutoff.

## Container

The Dockerfile is multi-stage and runs as non-root user `appuser`.

```bash
docker build -t classical-ml-suite .
docker run --rm -p 8080:8080 classical-ml-suite
```

## License

MIT © 2026 Jay Lois
