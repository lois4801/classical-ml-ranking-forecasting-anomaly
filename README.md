<div align="center">

<img src="assets/hero-banner.svg" alt="classical-ml-ranking-forecasting-anomaly — Warm Parchment & Prussian Indigo" width="1000">

<br/>

[![CI](https://github.com/lois4801/classical-ml-ranking-forecasting-anomaly/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/classical-ml-ranking-forecasting-anomaly/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-F7F3EA?style=flat-square&labelColor=243B6B)
![Dependencies](https://img.shields.io/badge/dependencies-NumPy%20%2B%20SciPy%20%2B%20Sklearn-1E293B?style=flat-square)
![Tests](https://img.shields.io/badge/tests-24%20passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p><strong>Classical ML: Ranking, Forecasting & Anomaly</strong> — End-to-end tabular ranking, time-series forecasting, drift & anomaly detection, evaluation metrics, FastAPI serving, and benchmark CLI.</p>

</div>

---

## 1. Architecture & Workflow Visuals

### Visual 1: Architecture

<div align="center">
  <img src="docs/architecture.gif" alt="classical-ml-ranking-forecasting-anomaly — Architecture" width="940">
</div>

**What this visual shows and why it matters:** Depicts tabular and time-series features flowing into parallel Ranking, Forecasting, and Drift/Anomaly engines, evaluated against offline metrics and exposed via FastAPI and CLI benchmarks.

---

## 2. Why This Matters

Most high-ROI enterprise ML systems rely on disciplined classical ML—ranking, demand forecasting, and operational anomaly detection—paired with rigorous offline metrics and drift monitors. This suite packages all three workloads behind one typed Python library, CLI benchmark runner, and FastAPI service.

---

## 3. Module & Capability Matrix

| Module | Core Primitives | Guarantees & Failure Modes Handled |
| --- | --- | --- |
| `datasets.py / metrics.py` | Synthetic generators & ranking/forecast metrics | Reproducible datasets with NDCG, MRR, MAE, RMSE, and calibration metrics |
| `forecasting.py` | Time-series forecasters | Walk-forward backtesting with seasonal and trend baselines |
| `drift_anomaly.py` | Drift & anomaly detectors | Distribution shift tests and statistical outlier detection |
| `api.py / cli.py` | FastAPI service & ml-suite-benchmark CLI | Production serving endpoints and repeatable CLI benchmarking |

---

## 4. Quickstart & Runnable Walkthrough

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ml-suite-benchmark --help
```

---

## 5. Verification & Quality Summary

| Check | Status | Details |
| --- | --- | --- |
| Automated Test Suite | Passing (`24` tests) | Covers core paths, boundary conditions, failure/recovery, adversarial inputs, and CLI smoke tests |
| Visual Identity | Bespoke Luxury Theme | `Warm Parchment & Prussian Indigo` animated SVG hero (`assets/hero-banner.svg`) + animated workflow visual(s) |
| Runtime Footprint | `NumPy + SciPy + Sklearn` | Deterministic, local-first execution with reproducible seeds |
| Security & IP Hygiene | Verified (`0` leaks) | Zero secrets, zero private URLs, zero external credentials — see [`SECURITY.md`](SECURITY.md) |

---

## 6. Security & Scope Boundary

This repository is strictly a **standalone, synthetic open-source reference kit** designed for reproducible engineering verification, architecture evaluation, and CI testing. It contains **no production credentials, no private endpoints, and no proprietary application internals**. See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines and [`LICENSE`](LICENSE) for MIT licensing terms.
---

## Multi-Language Proof Suite

This repository is part of a **37-repository polyglot open-source engineering suite** spanning 7 production languages and infrastructure stacks. Explore the full [AI Engineering Proof Hub](https://github.com/lois4801/ai-engineering-proof-hub) or jump directly to native flagship repositories:

| Language / Stack | Flagship Repository | Focus Area |
| :--- | :--- | :--- |
| **Python** | [ai-systems-engineering-capstone-kit](https://github.com/lois4801/ai-systems-engineering-capstone-kit) | Unified 6-role AI, ML, Gen AI, Agentic, SWE & FDE primitives |
| **TypeScript** | [ts-agentic-streaming-sdk-kit](https://github.com/lois4801/ts-agentic-streaming-sdk-kit) | SSE/NDJSON streaming, incremental PII redaction & HITL tool sandbox |
| **Go** | [go-ai-gateway-rate-limiter](https://github.com/lois4801/go-ai-gateway-rate-limiter) | Race-free sharded rate limiter, failover router & idempotency middleware |
| **Java 21** | [java-enterprise-ai-workflow-engine](https://github.com/lois4801/java-enterprise-ai-workflow-engine) | Immutable DAG Saga orchestrator, tenant RBAC & SHA-256 audit ledger |
| **C# / .NET 8** | [dotnet-ai-adapter-kit](https://github.com/lois4801/dotnet-ai-adapter-kit) | Enterprise .NET AI provider adapter, circuit breaker & escalation hooks |
| **SQL / dbt** | [sql-dbt-data-quality-kit](https://github.com/lois4801/sql-dbt-data-quality-kit) | ELT runner, data quality gates & dbt staging/mart schema tests |
| **Terraform HCL** | [multicloud-ai-terraform-iac](https://github.com/lois4801/multicloud-ai-terraform-iac) | Multi-cloud AI infrastructure, budget guardrails & policy-as-code |
