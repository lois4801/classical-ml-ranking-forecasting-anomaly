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

## Multi-Language Implementations (TypeScript, Go, Java, C, C# / .NET 8 & SQLite SQL)

Alongside the primary Python package in `src/`, this repository includes native, zero-dependency domain implementations of **Ranking, Anomaly Detection & Calibration Scoring Engine** under `implementations/` so engineering teams can adopt or benchmark the same core logic across polyglot stacks:

| Language / Runtime | Directory | Run / Verification Command |
| :--- | :--- | :--- |
| **TypeScript (Node 24)** | `implementations/typescript/` | `node --test implementations/typescript/index.test.ts` |
| **Go (1.21+)** | `implementations/go/` | `cd implementations/go && go test -v ./...` |
| **Java (21 LTS)** | `implementations/java/` | `cd implementations/java && javac CoreEngine.java CoreEngineTest.java && java CoreEngineTest` |
| **C (C11 / GCC)** | `implementations/c/` | `gcc -std=c11 -Wall -Wextra -Werror implementations/c/core.c implementations/c/test_core.c -lm -o /tmp/test_core && /tmp/test_core` |
| **C# / .NET 8 (xUnit)** | `implementations/csharp/` | `dotnet test implementations/csharp/CoreEngine.csproj` |
| **SQLite SQL** | `implementations/sql/` | `python3 -c "import sqlite3; c=sqlite3.connect(':memory:'); c.executescript(open('implementations/sql/schema.sql').read()); print('SQLite schema & seed OK')"` |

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
