# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

- **Business objective**: Show customers an accurate delivery-time estimate at checkout so expectations match arrival times.
- **ML formulation**: Supervised tabular regression predicting `delivery_time_min` (continuous minutes) evaluated by **RMSE** (minutes).
- **Baseline model**: Constant predictor returning the training-set mean (`53.92` min). Reporting test RMSE: **14.7496 min**.
- **Success criterion**: Reduce test RMSE by at least **30%** relative to baseline (`<= 10.3247 min`).
- **Final outcome**: Selected `Lasso` achieved test RMSE = **4.9170 min** (MAE = 3.5303 min, R-squared = 0.8889), a **66.66%** reduction vs. baseline — **criterion met**.

## 2. Feature Engineering, Pipeline Design, and Leakage Register

- `src/features.py:build_features(df, freq_counts)` joins `restaurants.csv`, extracts `hour` and `is_peak` (19–21), creates cyclical `hour_sin` and `hour_cos`, maps `restaurant_id` to training-set order counts (`restaurant_order_freq`), builds `dist_x_rain`, and bins `distance_km` into `distance_band`.
- `freq_counts` uses no target information and travels inside `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` as step 1 of every saved pipeline.
- Linear-family design matrix with intercept: **rank = 32**, **columns = 32** (full column rank confirmed).
- Baseline categories dropped by `drop='first'`: `city` = `Bengaluru`, `weather` = `clear`, `payment_mode` = `card`, `cuisine` = `Biryani`, `distance_band` = `long`.

### Leakage Register

| Column (`orders.csv`) | Decision | Reason |
| :--- | :--- | :--- |
| `order_id`, `customer_id` | Excluded | Arbitrary identifiers with no generalisable signal |
| `restaurant_id` | Excluded (replaced by `restaurant_order_freq` + restaurant metadata) | Replaced by training-set frequency and restaurant attributes |
| `delivery_time_min` | Excluded | Regression target |
| `cancelled` | Excluded | Post-order outcome unknown at checkout |
| `refund_issued` | Excluded | Post-order outcome recorded only after delivery or cancellation |
| `is_value_outlier` | Excluded | Derived audit flag kept for Part C anomaly evaluation |
| `prep_time_min` | **Kept** | Modeled as live estimated kitchen prep time available at checkout; carried into Part E serving schema |
| `rider_load` | **Kept** | Modeled as live nearby rider queue load from dispatch at checkout; carried into Part E serving schema |

## 3. Linear Regression and KNN Results

- Linear Regression 5-fold CV RMSE: **4.7934 +/- 0.1468 min** (ETA val RMSE: 4.7872 min).

### Top 3 Linear Regression Coefficients (by Absolute Value)

| Feature | Coefficient (min) | Interpretation |
| :--- | ---: | :--- |
| `cat__weather_heavy_rain` | +14.0817 | Difference in minutes for `weather = heavy_rain` relative to baseline category `clear`. |
| `num__distance_km` | +10.9922 | Change in predicted delivery time (minutes) per +1 SD increase, holding others constant. |
| `cat__weather_rain` | +6.0134 | Difference in minutes for `weather = rain` relative to baseline category `clear`. |

### KNN 5-Fold Cross-Validation RMSE (Odd k from 3 to 31)

| k | Mean CV RMSE (min) | Std CV RMSE (min) |
| ---: | ---: | ---: |
| 3 | 7.7003 | 0.1435 |
| 5 | 7.2508 | 0.2046 |
| 7 | 7.0758 | 0.2262 |
| 9 | 6.9745 | 0.2128 |
| 11 | 6.9566 | 0.2302 |
| 13 | 6.9383 | 0.2178 |
| 15 | 6.9267 | 0.2173 |
| 17 | 6.9350 | 0.2201 |
| 19 | 6.9443 | 0.2232 |
| 21 | 6.9569 | 0.2354 |
| 23 | 6.9660 | 0.2317 |
| 25 | 6.9846 | 0.2345 |
| 27 | 7.0089 | 0.2303 |
| 29 | 7.0230 | 0.2222 |
| 31 | 7.0465 | 0.2207 |

- Best KNN: **k = 15** (CV RMSE = 6.9267 +/- 0.2173 min).

## 4. Regularisation (Ridge, Lasso, ElasticNet)

- Penalty grid (10 log-spaced values): `[0.001, 0.00359, 0.01292, 0.04642, 0.16681, 0.59948, 2.15443, 7.74264, 27.82559, 100.0]`.

| Model | Chosen Hyperparameters | Mean CV RMSE (min) | Std CV RMSE (min) | Val RMSE (min) |
| :--- | :--- | ---: | ---: | ---: |
| Ridge (GridSearchCV) | `alpha=0.59948` | 4.7934 | 0.1469 | 4.7869 |
| Lasso | `alpha=0.01292` | 4.7917 | 0.1484 | 4.7770 |
| ElasticNet | `alpha=0.00359, l1_ratio=0.8` | 4.7928 | 0.1482 | 4.7827 |

- **Lasso zeroed coefficients**: **11** features set exactly to zero: `num__items`, `num__price_tier`, `num__hour_sin`, `num__hour_cos`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`, `cat__cuisine_South Indian`, `cat__distance_band_medium`.
- **Why Lasso zeros coefficients while Ridge cannot**: Lasso's L1 penalty has sharp corners on the coordinate axes where the loss contour meets exact zero, whereas Ridge's spherical L2 penalty shrinks weights smoothly without hitting exact zero.

## 5. Tree Ensembles (Random Forest & XGBoost)

- **Random Forest (OOB on 80% ETA split)**: OOB R-squared = **0.8678**, 20% ETA validation R-squared = **0.8647** (val RMSE = 5.2632 min), reporting test R-squared = 0.8649.
- **XGBoost with early stopping (`early_stopping_rounds=30` on 20% ETA validation split)**: best iteration = **266**, validation RMSE = **4.9469 min**.

### Random Forest Top-5 Feature Importance: Impurity vs. Permutation

| Rank | Impurity-Based Feature | Impurity Score | Permutation Feature | Permutation Importance (RMSE delta) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | `num__distance_km` | 0.6565 | `num__distance_km` | 10.2026 |
| 2 | `num__prep_time_min` | 0.1493 | `num__prep_time_min` | 3.3396 |
| 3 | `num__dist_x_rain` | 0.0588 | `num__dist_x_rain` | 1.5701 |
| 4 | `num__rider_load` | 0.0271 | `num__rider_load` | 0.7441 |
| 5 | `num__is_peak` | 0.0228 | `num__is_peak` | 0.7244 |

- **Why they may disagree**: Impurity-based importance favours high-cardinality continuous features on training data, whereas permutation importance measures actual out-of-sample error increase on validation data.

## 6. Validation Protocol, Tuning, and Experiment Tracking

- All 13 runs are logged in `experiments/experiment_log.csv` with `data_version = 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d` (SHA-256 of `data/train.csv`).
- Exhaustive `GridSearchCV` was used for Ridge and 20-configuration `RandomizedSearchCV` was used for XGBoost (without `early_stopping_rounds` inside CV).
- The test set was evaluated once for `run_id = FINAL` (`Lasso`): **test RMSE = 4.9170 min**, **test MAE = 3.5303 min**, **test R-squared = 0.8889**.

## 7. Residual and Segment Analysis (Test Set)

- Overall test residuals (`actual - predicted`): mean = **-0.0465 min**, std = **4.9178 min**.

### Test RMSE by City

| City | Orders | Test RMSE (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: |
| Bengaluru | 518 | 4.6189 | 4.6231 |
| Delhi | 450 | 4.7368 | 4.7413 |
| Hyderabad | 426 | 4.9272 | 4.9329 |
| Mumbai | 525 | 4.8209 | 4.8255 |
| Pune | 473 | 5.4673 | 5.4599 |

### Test RMSE by Distance Band (Including Missing-Distance Segment)

| Distance Band | Orders | Test RMSE (min) | Residual Std (min) |
| :--- | ---: | ---: | ---: |
| short (<= 3.0 km) | 950 | 3.5891 | 3.5909 |
| medium (3.0 - 7.0 km) | 1021 | 4.1981 | 4.1917 |
| long (> 7.0 km) | 330 | 5.5863 | 5.5865 |
| distance missing | 91 | 13.7879 | 13.8340 |

- **Heteroscedasticity**: Residual standard deviation rises monotonically from **3.59 min** (short) to **4.19 min** (medium) to **5.59 min** (long), so the app should display a distance-scaled ETA window rather than a single point estimate.
- **Business translation**: A typical delivery-time estimate is off by about **3.5 minutes** (MAE) with an RMSE of **4.9 minutes**.
- **Limitations**: The model is least reliable when `distance_km` is missing (RMSE **13.79 min**, n = 91) because median imputation cannot recover true travel distance, and on long-distance trips (> 7 km, RMSE **5.59 min**) where traffic and weather variance compound. It also assumes `prep_time_min` and `rider_load` are available accurately at order placement.

## 8. Saved Artefact and Security Note

- Saved pipeline: `models/eta_pipeline.joblib` (**0.00 MB**, under 25 MB).
- SHA-256 hash: `2e28d6e3475717a5fcb93889b8c79d455a1149e05ffab1bb179a1aaa9228d110`.
- Reload verification on 5 rows of `data/test.csv`: passed (`atol=1e-9`).
- **Security warning**: `joblib` uses Python's `pickle` format, which can execute arbitrary code on load; never load a `.joblib` model file from an untrusted source.
