# Part A — Data Foundation and Statistical Audit

All exploratory statistics, outlier fences, imputation values, aggregations, and hypothesis tests below were computed strictly on the training split (`data/train.csv` / `data/train_imputed.csv`, 80% stratified on `cancelled`, seed 42). The test split (`data/test.csv` / `data/test_imputed.csv`) was never used to estimate any statistic.

## 1. Cleaning, Outlier Flagging, and Imputation Log

| Stage | Rows | Missing Cells (4 Audited Columns) | Notes |
| :--- | ---: | ---: | :--- |
| Raw loaded (keep_default_na=False) | 12400 | 1245 | Literal 'NA' in weather preserved as text; empty cells loaded as NaN |
| Step 1: Remove exact duplicates | 12000 | 1200 | Removed 400 exact duplicate rows |
| Step 2: Standardise strings & weather 'NA' | 12000 | 1440 | Standardised 1438 city values; converted 240 weather 'NA' strings to NaN |
| Step 3: Correct types (value & timestamps) | 12000 | 1440 | Parsed 1200 'INR ...' values to float and 2400 DD/MM/YYYY timestamps |
| Step 4: Remove impossible values | 11960 | 1437 | Removed 40 rows (items==0: 25, distance_km<0: 15) |
| Step 5a: Split (80/20) & IQR outlier flag | 9568 train / 2392 test | 1437 | Fences [-589.00, 2059.00] from train only; flagged 124 train, 30 test (kept intact) |
| Step 5b: Impute train & test (train stats only) | 9568 train / 2392 test | 0 | Medians: distance_km=3.56, prep_time_min=18.20, rider_load=2.00; mode weather='clear' |

- **Cleaned row count**: **11,960** rows (after removing 400 exact duplicates and 40 impossible rows).
- **Outlier flagging (IQR on training `order_value_inr`)**: Q1 = 404.00, Q3 = 1066.00, IQR = 662.00, fences = [-589.00, 2059.00]. Flagged **124** training rows and **30** test rows (`is_value_outlier = 1`); all flagged rows are retained intact for Part C anomaly detection.
- **Imputation (learned on training set only)**: numeric medians (`distance_km` = 3.56, `prep_time_min` = 18.20, `rider_load` = 2.00) and categorical mode (`weather` = `clear`). Post-imputation missing cells: **0** in both `data/train_imputed.csv` and `data/test_imputed.csv`.

## 2. Post-Cleaning Assertions and Merge Verification

- All integrity assertions in `src/cleaning.py:assert_clean_orders` passed: zero duplicates, exactly 5 canonical cities (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`), `items >= 1`, `distance_km > 0` where present, 100% of `order_ts` parsed within `2026-01-01 00:00` to `2026-04-30 23:59`, and numeric `order_value_inr`.
- Left joins of `data/train_imputed.csv` (9,568 rows) with `data/restaurants.csv` (`indicator='_merge_restaurant'`) and `data/customers.csv` (dropping duplicate `city`, `indicator='_merge_customer'`) produced **0 `left_only` rows** in both indicators.

## 3. Pandas vs. NumPy Aggregation Verification

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Training Set)

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| :--- | :--- | ---: | ---: | ---: |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | rain | 57.2152 | 428 | 0.0561 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |

### Per-City Share of Orders with Delivery Time > 60 min (Pandas vs. NumPy)

| City | Pandas (% > 60 min) | NumPy (% > 60 min) | Abs Diff |
| :--- | ---: | ---: | ---: |
| Bengaluru | 30.285412 | 30.285412 | 0.00e+00 |
| Delhi | 30.719656 | 30.719656 | 3.55e-15 |
| Hyderabad | 29.197923 | 29.197923 | 3.55e-15 |
| Mumbai | 30.108542 | 30.108542 | 0.00e+00 |
| Pune | 30.020387 | 30.020387 | 0.00e+00 |

### 5 x 3 City-by-Weather Mean Delivery Time Matrix (NumPy)

| City | clear | rain | heavy_rain |
| :--- | ---: | ---: | ---: |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

- Maximum absolute difference between NumPy and pandas outputs: **1.07e-13** (threshold `< 1e-6`, assertion passed).

## 4. Exploratory Analysis (Training Set)

### Skewness Before and After Natural-Log Transform

| Feature | Raw Skewness | Log-Transformed Skewness |
| :--- | ---: | ---: |
| `delivery_time_min` | 0.7173 | -0.0892 |
| `order_value_inr` | 10.5778 | 0.6672 |

### Top 3 Features Most Correlated with `delivery_time_min`

| Rank | Feature | Pearson r |
| ---: | :--- | ---: |
| 1 | `distance_km` | 0.7820 |
| 2 | `prep_time_min` | 0.3703 |
| 3 | `rider_load` | 0.1915 |

### Data-Quality Assessment (Four Dimensions)

| Dimension | Concrete Defect Found | Affected Rows / Cells | Fixing Cleaning Step |
| :--- | :--- | ---: | :--- |
| Accuracy | Impossible values: `items == 0` (25 rows) and `distance_km == -1.0` (15 rows) | 40 rows | Step 4 (remove impossible values) |
| Completeness | Empty cells in `distance_km`, `prep_time_min`, `rider_load` plus literal `'NA'` strings in `weather` (240 rows) | 1437 missing cells after Step 4 (1,200 empty + 240 `'NA'` pre-Step 4) | Step 2 (`'NA'` to `NaN`) & Step 5b (training-only imputation) |
| Consistency | Exact duplicates (400 rows), city case/space/`Bangalore` variants (1438 rows), `INR` text values (1200 rows), `DD/MM/YYYY` dates (2400 rows) | 400 dupes; 1438 cities; 1200 values; 2400 timestamps | Steps 1, 2, and 3 |
| Timeliness | Timestamps outside `2026-01-01 00:00` to `2026-04-30 23:59` or in the future | None found (0 rows) | Verified by Step 3 parsing & post-cleaning assertions |

## 5. Hypothesis Tests (Imputed Training Set, alpha = 0.05)

### Test 1: Delivery Time in Clear vs. Rain Weather

- **Shapiro-Wilk normality check (n = 500 per group, seed 42)**: `clear` W = 0.9619 (p = 4.3140e-10); `rain` W = 0.9763 (p = 3.0709e-07).
- **Test chosen**: **Mann-Whitney U test**, because both weather samples reject normality at alpha = 0.05 (delivery times are right-skewed), making a non-parametric rank test more appropriate than a parametric t-test.
- **$H_0$**: The distribution of `delivery_time_min` is identical in `clear` and `rain` weather.
- **$H_1$**: The distribution of `delivery_time_min` differs between `clear` and `rain` weather.
- **Statistic & p-value**: statistic = 5216525.0000, p = 3.2699e-65 (alpha = 0.05). Mean delivery time: `clear` = 51.52 min vs. `rain` = 57.47 min.
- **Business decision**: Reject H0 — rain significantly increases delivery time, so ETA quotes and rider buffers must adjust dynamically when rain starts.

### Test 2: Delivery Time Across the Five Cities

- **Test chosen**: **Kruskal-Wallis H test** (consistent with the non-normal delivery-time distribution identified in Test 1).
- **$H_0$**: Delivery-time distributions are identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- **$H_1$**: At least one city has a different delivery-time distribution.
- **Statistic & p-value**: statistic = 2.9936, p = 5.5890e-01 (alpha = 0.05).
- **Business decision**: Fail to reject H0 — delivery times do not differ significantly across the five cities, so a single national ETA model can share parameters across cities without city-specific SLA tiers.

### Test 3: Independence of Payment Mode and Cancellation

- **$H_0$**: `payment_mode` and `cancelled` are statistically independent.
- **$H_1$**: `payment_mode` and `cancelled` are associated (not independent).
- **Test**: Chi-square test of independence: chi2 = 182.2249, dof = 3, p = 2.9172e-39 (alpha = 0.05).
- **Business decision**: Reject H0 — cancellation rates vary substantially by payment mode (especially cash-on-delivery), so payment mode is a strong candidate risk feature for Part B Stage 2.
- **Causation note**: A significant chi-square association only shows that cancellation rates co-vary with payment mode and does not prove that choosing a payment method causes cancellations, because unobserved confounders (such as customer intent or first-time ordering behaviour) can drive both.

#### Observed Frequencies (`payment_mode` x `cancelled`)

| payment_mode | cancelled = 0 | cancelled = 1 | Total |
| :--- | ---: | ---: | ---: |
| card | 1841 | 96 | 1937 |
| cod | 1574 | 247 | 1821 |
| upi | 4653 | 245 | 4898 |
| wallet | 874 | 38 | 912 |

#### Expected Frequencies Under Independence

| payment_mode | cancelled = 0 | cancelled = 1 |
| :--- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval for Mean Delivery Time & Error Definitions

- **Sample statistics (n = 9,568)**: mean = 53.9166 min, std = 14.5575 min, SE = 0.1488 min.
- **95% Confidence Interval**: **[53.6249, 54.2083] minutes** (`53.9166 +/- 1.96 * 0.1488`).
- **Interpretation**: If we repeated this sampling and interval-construction procedure across many independent samples of orders, 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I and Type II errors for Test 1**: A Type I error (false positive) would conclude that rain changes delivery time when it actually does not, causing unnecessary ETA padding; a Type II error (false negative) would fail to detect a real rain delay, leaving customers with over-optimistic delivery promises.
