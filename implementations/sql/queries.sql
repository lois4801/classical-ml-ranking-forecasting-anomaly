-- Model Calibration, Quantization & Drift Queries (classical-ml-ranking-forecasting-anomaly)
SELECT estimator_id, ece_score, quant_mae, psi_drift
FROM classical_ml_benchmarks
WHERE promoted = 1
ORDER BY ece_score ASC;

SELECT promoted, COUNT(*) AS checkpoints, ROUND(AVG(psi_drift), 3) AS avg_psi
FROM classical_ml_benchmarks
GROUP BY promoted;

SELECT COUNT(*) AS drifted_runs
FROM classical_ml_benchmarks
WHERE psi_drift > 0.25;
