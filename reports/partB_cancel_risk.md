# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Framing and Class-Imbalance Diagnostics

- **Positive class**: `cancelled = 1` (order cancelled before delivery).
- **Class counts**: Training set = **626** cancelled / **8942** completed (positive rate = **0.0654**); Test set = **157** cancelled / **2235** completed (positive rate = **0.0656**).
- **Dummy 'never cancelled' accuracy**: **0.9346** (train) and **0.9344** (test).
- **No-skill Precision-Recall AUC**: **0.0654** (train) / **0.0656** (test).
- **Why PR-AUC over Accuracy and ROC-AUC**: Because ~93.5% of orders succeed, a constant-zero dummy classifier gets ~93.5% accuracy and ROC-AUC remains inflated by abundant true negatives. PR-AUC focuses directly on the rare positive class and the precision-recall trade-off governing proactive outreach.

## 2. Leakage Audit with Evidence

- Plain Logistic Regression trained WITH `refund_issued` and `delivery_time_min`: test ROC-AUC = **0.9979**.
- Both columns occur only *after* order outcome/delivery and are excluded from all subsequent models.

### Updated Leakage Register (Order-Time Cancellation Risk)

| Column (`orders.csv`) | Decision | Reason |
| :--- | :--- | :--- |
| `order_id`, `customer_id` | Excluded | Arbitrary identifiers |
| `cancelled` | Excluded | Binary classification target |
| `refund_issued` | Excluded | Post-outcome leakage |
| `delivery_time_min` | Excluded | Realised only after delivery completes |
| `is_value_outlier` | Excluded | Audit flag reserved for Part C |
| `prep_time_min` | **Kept** | Estimated kitchen prep time available at order placement |
| `rider_load` | **Kept** | Live nearby rider load from dispatch at order placement |

## 3. Logistic Regression (Default vs. Class-Weighted)

- **Default Logistic Regression (0.50)**: TN=2229, FP=6, FN=144, TP=13 | Precision=0.6842, Recall=0.0828, F1=0.1477.
- **Hand-computation assertion**: matched scikit-learn precision/recall/F1 to `< 1e-12`.
- **Balanced Logistic Regression (`class_weight='balanced'`, 0.50)**: TN=1654, FP=581, FN=41, TP=116 | Precision=0.1664, Recall=0.7389, F1=0.2717.

### Predicted Probabilities vs. Default 0.50 Class Predictions (First 5 Test Orders)

| Test Row | `order_id` | Actual `cancelled` | Predicted Probability | Predicted Class (0.50) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 100376 | 0 | 0.0191 | 0 |
| 1 | 105045 | 0 | 0.2046 | 0 |
| 2 | 105272 | 0 | 0.0112 | 0 |
| 3 | 104708 | 0 | 0.0073 | 0 |
| 4 | 101619 | 1 | 0.5316 | 1 |

## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison

| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Std) | CV ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| a) Logistic Regression (default) | 0.5052 | 0.0495 | 0.0896 | 0.2625 | 0.0344 | 0.7797 |
| b) Logistic Regression (class_weight='balanced') | 0.1525 | 0.6822 | 0.2492 | 0.2496 | 0.0293 | 0.7772 |
| c) Logistic Regression + SMOTE (imblearn Pipeline) | 0.1556 | 0.6918 | 0.2540 | 0.2503 | 0.0291 | 0.7754 |
| d) Random Forest (class_weight='balanced') | 0.2778 | 0.2844 | 0.2800 | 0.2352 | 0.0268 | 0.7676 |
| e) XGBoost (scale_pos_weight) | 0.1670 | 0.6278 | 0.2637 | 0.2626 | 0.0265 | 0.7803 |

- **Selected model**: **e) XGBoost (scale_pos_weight)** (mean CV PR-AUC = **0.2626 +/- 0.0265**). Note: the gap between the top two approaches (0.2626 vs. 0.2625) is smaller than one fold standard deviation (0.0265), representing a near-tie; we select **e) XGBoost (scale_pos_weight)** by the pre-specified mean CV PR-AUC criterion.

## 5. Interpretable Decision Tree and Pruning

| Tree Model | Train PR-AUC | Test PR-AUC | Train-Test Gap |
| :--- | ---: | ---: | ---: |
| Unconstrained Decision Tree (Gini) | 1.0000 | 0.0789 | +0.9211 |
| Pruned Decision Tree (`max_depth=4, min_samples_leaf=20`) | 0.2157 | 0.2228 | -0.0071 |

- **Root Gini impurity verification**: hand `0.1222916096` vs. library `0.1222916096` (assertion `< 1e-9` passed).

### Pruned Tree Rules (depth <= 4)

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- class: 1
```

## 6. Business-Cost Threshold Tuning (INR 120 FN / INR 15 FP)

- Optimal OOF threshold: **0.56** (OOF expected cost = **INR 5679.87** per 1,000 orders). Saved to `models/cancel_threshold.json`.
- Test-set ranking metrics: **PR-AUC = 0.3367**, **ROC-AUC = 0.7954**.

| Threshold | Cost (INR / 1,000 orders) | Test Precision | Test Recall | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.56 (Cost-Optimal) | 5443.14 | 0.2017 | 0.6115 | 1855 | 380 | 61 | 96 |
| 0.50 (Default) | 5543.48 | 0.1790 | 0.6943 | 1735 | 500 | 48 | 109 |

## 7. SHAP Explainability (XGBoost TreeExplainer)

### Global Top-5 Features by Mean |SHAP|

| Rank | Feature | Mean |SHAP| (log-odds) |
| ---: | :--- | ---: |
| 1 | `num__rider_load` | 0.4696 |
| 2 | `num__order_value_inr` | 0.4182 |
| 3 | `cat__payment_mode_cod` | 0.4172 |
| 4 | `num__distance_km` | 0.3784 |
| 5 | `num__promo_used` | 0.2143 |

### Local Explanations for Three Test Orders (Additivity Verified Against Raw Margin)

| Case | `order_id` | Predicted Prob | Base Value | Sum(SHAP) + Base | Raw Margin | Abs Diff | Top 3 Contributions (Feature: SHAP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Highest predicted risk | 107570 | 0.9555 | +0.0877 | +3.0657 | +3.0657 | 7.15e-07 | `cat__weather_heavy_rain`: +0.7254; `num__distance_km`: +0.6684; `cat__payment_mode_cod`: +0.5573 |
| Median predicted risk | 107417 | 0.2903 | +0.0877 | -0.8938 | -0.8938 | 1.19e-07 | `num__rider_load`: -1.2008; `cat__payment_mode_cod`: +0.8753; `num__promo_used`: -0.2900 |
| Lowest predicted risk | 100533 | 0.0177 | +0.0877 | -4.0150 | -4.0150 | 9.54e-07 | `num__order_value_inr`: -1.4118; `num__rider_load`: -1.0105; `num__distance_km`: -0.5910 |

- **Highest predicted risk (order 107570, prob 0.955)**: Risk is primarily driven by `weather_heavy_rain` (SHAP +0.725), alongside weather `heavy_rain` and payment mode `cod`.
- **Median predicted risk (order 107417, prob 0.290)**: Risk is primarily driven by `rider_load` (SHAP -1.201), alongside weather `rain` and payment mode `cod`.
- **Lowest predicted risk (order 100533, prob 0.018)**: Risk is primarily driven by `order_value_inr` (SHAP -1.412), alongside weather `clear` and payment mode `card`.

## 8. Saved Artefacts

- Pipeline: `models/cancel_pipeline.joblib` (**0.05 MB**, under 25 MB, `build_features` embedded as step 1).
- Threshold: `models/cancel_threshold.json`.
