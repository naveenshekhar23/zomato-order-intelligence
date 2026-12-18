# Part E — Serving, MLOps, Drift & Responsible AI Report

## 1. API Verification & Latency Benchmark (`n = 50` requests)
- **Status**: `PASS` (all health, prediction, schema-422, guardrail, RAG, and metrics checks passed)
- **Latency (ms)**: P50 = `31.85`, P95 = `40.87`, P99 = `47.35`
- **Sample ETA**: `61.88 min` | **Sample Cancel Prob**: `0.2663` (threshold `0.56`)

## 2. Release Gates
- **Default release gate**: exit code `0` (PASS)
- **Strict stress-test gate (`--max-eta-rmse 2.0`)**: exit code `1` (FAIL as expected)

## 3. Data Drift Monitoring (PSI)

| Feature | Type | Baseline PSI (Train vs Test) | Baseline Status | Shifted PSI | Shifted Status |
| --- | --- | ---: | --- | ---: | --- |
| distance_km | numeric | 0.0031 | stable | 10.7167 | significant_drift |
| prep_time_min | numeric | 0.0030 | stable | 3.8965 | significant_drift |
| order_value_inr | numeric | 0.0017 | stable | 0.0017 | stable |
| rider_load | numeric | 0.0009 | stable | 0.0009 | stable |
| city | categorical | 0.0023 | stable | 0.0023 | stable |
| weather | categorical | 0.0007 | stable | 1.7027 | significant_drift |
| payment_mode | categorical | 0.0012 | stable | 0.0012 | stable |

## 4. Subgroup Fairness & Performance Audit
- **City selection-rate ratio (min/max)**: `0.7528` (four-fifths rule reference: `0.80`)
- **City TPR gap**: `0.1442` | **City ETA RMSE gap**: `0.848 min`

### By City
| City | n | ETA RMSE | ETA MAE | Actual Cancel Rate | Flagged Rate | TPR | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 4.619 | 3.467 | 0.0637 | 0.1969 | 0.5455 | 0.1732 |
| Delhi | 450 | 4.737 | 3.366 | 0.0556 | 0.1778 | 0.5600 | 0.1553 |
| Hyderabad | 426 | 4.927 | 3.414 | 0.0681 | 0.1878 | 0.6897 | 0.1511 |
| Mumbai | 525 | 4.821 | 3.552 | 0.0552 | 0.2362 | 0.6552 | 0.2117 |
| Pune | 473 | 5.467 | 3.836 | 0.0867 | 0.1903 | 0.6098 | 0.1505 |

### By Payment Mode
| Payment Mode | n | Actual Cancel Rate | Flagged Rate | TPR |
| --- | ---: | ---: | ---: | ---: |
| card | 466 | 0.0494 | 0.1609 | 0.5652 |
| cod | 482 | 0.1307 | 0.4544 | 0.7937 |
| upi | 1227 | 0.0505 | 0.1288 | 0.4677 |
| wallet | 217 | 0.0415 | 0.1106 | 0.4444 |

### Mitigation & Governance Recommendations
- Monitor city-level selection ratio weekly; if any city falls below `0.80` without a matching base-rate difference, calibrate city-specific intervention thresholds or review weather/rider-load covariates.
- Keep cancellation flags as soft operational nudges (proactive rider dispatch or customer check-in) rather than punitive account restrictions.
