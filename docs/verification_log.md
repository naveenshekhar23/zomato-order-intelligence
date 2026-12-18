# End-to-End Verification Log

## Environment
- Python: `3.13.18`
- Execution mode: `USE_LOCAL_LLM=0`
- Docker note: `Dockerfile` is committed and verified by inspection; container image build was not executed inside this sandboxed runtime, and the identical FastAPI app was verified directly via FastAPI `TestClient` and Uvicorn-compatible ASGI entry point (`app.main:app`).

## Release Gates Output (Default — Expected PASS)
```text
[PASS] artifact_size:eta_pipeline.joblib: observed=0.003 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_pipeline.joblib: observed=0.049 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_threshold.json: observed=0.000 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_mlp.pt: observed=0.024 MB (threshold < 25.0 MB)
[PASS] cancel_threshold_valid: observed=0.5600 (threshold 0 < t < 1)
[PASS] eta_test_rmse: observed=4.9170 (threshold <= 6.00)
[PASS] cancel_test_pr_auc: observed=0.3367 (threshold >= 0.25)
[PASS] finite_predictions: observed=True (threshold True)
RELEASE GATES: PASSED
```

## Release Gates Output (Strict `--max-eta-rmse 2.0` — Expected FAIL)
```text
[PASS] artifact_size:eta_pipeline.joblib: observed=0.003 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_pipeline.joblib: observed=0.049 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_threshold.json: observed=0.000 MB (threshold < 25.0 MB)
[PASS] artifact_size:cancel_mlp.pt: observed=0.024 MB (threshold < 25.0 MB)
[PASS] cancel_threshold_valid: observed=0.5600 (threshold 0 < t < 1)
[FAIL] eta_test_rmse: observed=4.9170 (threshold <= 2.00)
[PASS] cancel_test_pr_auc: observed=0.3367 (threshold >= 0.25)
[PASS] finite_predictions: observed=True (threshold True)
RELEASE GATES: FAILED
```

## API & Latency Verification (`tests/api_checks.py`)
- Status: `PASS`
- Latency P50 / P95 / P99: `31.85 / 40.87 / 47.35 ms`
- Logged requests in `logs/predictions.jsonl`: `112`

## Drift & Fairness Checks
- Baseline max PSI (train vs test): `0.0031` (all stable)
- Shifted batch `distance_km` PSI: `10.7167` (significant_drift detected)
- Fairness city selection-rate ratio: `0.7528`
