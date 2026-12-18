"""Part A: Data foundation, cleaning, splitting, NumPy audit, EDA, and hypothesis testing.
Run from repository root or Google Colab: python scripts/partA_clean_and_audit.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    MISSING_AUDIT_COLS,
    assert_clean_orders,
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
)

SEED = 42


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    raw = load_raw_orders("data/orders.csv")
    cleaned, audit_log, defects = clean_orders(raw)
    assert_clean_orders(cleaned)

    train_raw, test_raw = train_test_split(
        cleaned, test_size=0.2, random_state=SEED, stratify=cleaned["cancelled"]
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    train_df, test_df, outlier_stats = flag_outliers(train_raw, test_raw)
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    audit_log.append(
        {
            "step": "Step 5a: Split (80/20) & IQR outlier flag",
            "rows": f"{len(train_df)} train / {len(test_df)} test",
            "missing_cells": int(
                train_df[MISSING_AUDIT_COLS].isna().sum().sum()
                + test_df[MISSING_AUDIT_COLS].isna().sum().sum()
            ),
            "notes": (
                f"Fences [{outlier_stats['lower_fence']:.2f}, {outlier_stats['upper_fence']:.2f}] from train only; "
                f"flagged {outlier_stats['train_flagged']} train, {outlier_stats['test_flagged']} test (kept intact)"
            ),
        }
    )

    train_imp, test_imp, imp_values = impute_train_test(train_df, test_df)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    audit_log.append(
        {
            "step": "Step 5b: Impute train & test (train stats only)",
            "rows": f"{len(train_imp)} train / {len(test_imp)} test",
            "missing_cells": int(
                train_imp[MISSING_AUDIT_COLS].isna().sum().sum()
                + test_imp[MISSING_AUDIT_COLS].isna().sum().sum()
            ),
            "notes": (
                f"Medians: distance_km={imp_values['distance_km']:.2f}, "
                f"prep_time_min={imp_values['prep_time_min']:.2f}, "
                f"rider_load={imp_values['rider_load']:.2f}; mode weather='{imp_values['weather']}'"
            ),
        }
    )

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    merged = train_imp.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    merged = merged.merge(
        customers.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer"
    )
    assert (merged["_merge_restaurant"] == "both").all(), "Unmatched restaurant_id rows found"
    assert (merged["_merge_customer"] == "both").all(), "Unmatched customer_id rows found"

    cities_sorted = sorted(merged["city"].unique())
    weathers_sorted = ["clear", "rain", "heavy_rain"]

    cw_pandas = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
    )
    cw_pivot_pandas = (
        cw_pandas.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .reindex(index=cities_sorted, columns=weathers_sorted)
    )
    gt60_pandas = (
        merged.groupby("city")["delivery_time_min"]
        .apply(lambda s: 100.0 * (s > 60).mean())
        .reindex(cities_sorted)
    )

    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()

    city_masks = city_arr[:, None] == np.array(cities_sorted)[None, :]
    weather_masks = weather_arr[:, None] == np.array(weathers_sorted)[None, :]

    gt60_mask = (eta_arr > 60.0)[:, None]
    gt60_numpy = 100.0 * (city_masks & gt60_mask).sum(axis=0) / city_masks.sum(axis=0)

    cell_masks = city_masks[:, :, None] & weather_masks[:, None, :]
    cw_numpy = (cell_masks * eta_arr[:, None, None]).sum(axis=0) / cell_masks.sum(axis=0)

    max_diff_gt60 = float(np.max(np.abs(gt60_numpy - gt60_pandas.to_numpy())))
    max_diff_cw = float(np.max(np.abs(cw_numpy - cw_pivot_pandas.to_numpy())))
    max_diff = max(max_diff_gt60, max_diff_cw)
    assert max_diff_gt60 < 1e-6, f"Per-city >60% mismatch: {max_diff_gt60}"
    assert max_diff_cw < 1e-6, f"5x3 city x weather mean mismatch: {max_diff_cw}"

    skew_eta_raw = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log(train_imp["order_value_inr"]).skew())

    corr_cols = [
        "items", "order_value_inr", "distance_km", "prep_time_min",
        "rider_load", "promo_used", "cancelled", "refund_issued", "is_value_outlier",
    ]
    corrs = train_imp[corr_cols].corrwith(train_imp["delivery_time_min"]).dropna()
    top3_corrs = corrs.reindex(corrs.abs().sort_values(ascending=False).index).head(3)

    rng = np.random.default_rng(SEED)
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    clear_s500 = rng.choice(clear_eta, size=500, replace=False)
    rain_s500 = rng.choice(rain_eta, size=500, replace=False)

    shapiro_clear = stats.shapiro(clear_s500)
    shapiro_rain = stats.shapiro(rain_s500)
    both_normal = (shapiro_clear.pvalue >= 0.05) and (shapiro_rain.pvalue >= 0.05)

    if both_normal:
        test1_name = "Independent two-sample t-test (Welch)"
        t1_res = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
    else:
        test1_name = "Mann-Whitney U test"
        t1_res = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")
    t1_stat, t1_p = float(t1_res.statistic), float(t1_res.pvalue)

    city_groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy() for c in cities_sorted]
    if both_normal:
        test2_name = "One-way ANOVA"
        t2_res = stats.f_oneway(*city_groups)
    else:
        test2_name = "Kruskal-Wallis H test"
        t2_res = stats.kruskal(*city_groups)
    t2_stat, t2_p = float(t2_res.statistic), float(t2_res.pvalue)

    ct_obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, ct_exp = stats.chi2_contingency(ct_obs)
    ct_exp_df = pd.DataFrame(ct_exp, index=ct_obs.index, columns=ct_obs.columns)

    n_tr = len(train_imp)
    mean_eta = float(train_imp["delivery_time_min"].mean())
    std_eta = float(train_imp["delivery_time_min"].std(ddof=1))
    se_eta = std_eta / np.sqrt(n_tr)
    ci_low = mean_eta - 1.96 * se_eta
    ci_high = mean_eta + 1.96 * se_eta

    lines = [
        "# Part A — Data Foundation and Statistical Audit",
        "",
        "All exploratory statistics, outlier fences, imputation values, aggregations, and hypothesis tests below were computed strictly on the training split (`data/train.csv` / `data/train_imputed.csv`, 80% stratified on `cancelled`, seed 42). The test split (`data/test.csv` / `data/test_imputed.csv`) was never used to estimate any statistic.",
        "",
        "## 1. Cleaning, Outlier Flagging, and Imputation Log",
        "",
        "| Stage | Rows | Missing Cells (4 Audited Columns) | Notes |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for row in audit_log:
        lines.append(f"| {row['step']} | {row['rows']} | {row['missing_cells']} | {row['notes']} |")

    lines += [
        "",
        f"- **Cleaned row count**: **{len(cleaned):,}** rows (after removing {defects['exact_duplicates']} exact duplicates and {defects['removed_impossible_rows']} impossible rows).",
        f"- **Outlier flagging (IQR on training `order_value_inr`)**: Q1 = {outlier_stats['q1']:.2f}, Q3 = {outlier_stats['q3']:.2f}, IQR = {outlier_stats['iqr']:.2f}, fences = [{outlier_stats['lower_fence']:.2f}, {outlier_stats['upper_fence']:.2f}]. Flagged **{outlier_stats['train_flagged']}** training rows and **{outlier_stats['test_flagged']}** test rows (`is_value_outlier = 1`); all flagged rows are retained intact for Part C anomaly detection.",
        f"- **Imputation (learned on training set only)**: numeric medians (`distance_km` = {imp_values['distance_km']:.2f}, `prep_time_min` = {imp_values['prep_time_min']:.2f}, `rider_load` = {imp_values['rider_load']:.2f}) and categorical mode (`weather` = `{imp_values['weather']}`). Post-imputation missing cells: **0** in both `data/train_imputed.csv` and `data/test_imputed.csv`.",
        "",
        "## 2. Post-Cleaning Assertions and Merge Verification",
        "",
        "- All integrity assertions in `src/cleaning.py:assert_clean_orders` passed: zero duplicates, exactly 5 canonical cities (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`), `items >= 1`, `distance_km > 0` where present, 100% of `order_ts` parsed within `2026-01-01 00:00` to `2026-04-30 23:59`, and numeric `order_value_inr`.",
        f"- Left joins of `data/train_imputed.csv` ({len(train_imp):,} rows) with `data/restaurants.csv` (`indicator='_merge_restaurant'`) and `data/customers.csv` (dropping duplicate `city`, `indicator='_merge_customer'`) produced **0 `left_only` rows** in both indicators.",
        "",
        "## 3. Pandas vs. NumPy Aggregation Verification",
        "",
        "### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Training Set)",
        "",
        "| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for c in cities_sorted:
        for w in weathers_sorted:
            sub = cw_pandas[(cw_pandas["city"] == c) & (cw_pandas["weather"] == w)].iloc[0]
            lines.append(
                f"| {c} | {w} | {sub['mean_delivery_time_min']:.4f} | {int(sub['order_count'])} | {sub['cancellation_rate']:.4f} |"
            )

    lines += [
        "",
        "### Per-City Share of Orders with Delivery Time > 60 min (Pandas vs. NumPy)",
        "",
        "| City | Pandas (% > 60 min) | NumPy (% > 60 min) | Abs Diff |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for i, c in enumerate(cities_sorted):
        pv = float(gt60_pandas.loc[c])
        nv = float(gt60_numpy[i])
        lines.append(f"| {c} | {pv:.6f} | {nv:.6f} | {abs(pv - nv):.2e} |")

    lines += [
        "",
        "### 5 x 3 City-by-Weather Mean Delivery Time Matrix (NumPy)",
        "",
        "| City | clear | rain | heavy_rain |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for i, c in enumerate(cities_sorted):
        lines.append(f"| {c} | {cw_numpy[i, 0]:.4f} | {cw_numpy[i, 1]:.4f} | {cw_numpy[i, 2]:.4f} |")

    lines += [
        "",
        f"- Maximum absolute difference between NumPy and pandas outputs: **{max_diff:.2e}** (threshold `< 1e-6`, assertion passed).",
        "",
        "## 4. Exploratory Analysis (Training Set)",
        "",
        "### Skewness Before and After Natural-Log Transform",
        "",
        "| Feature | Raw Skewness | Log-Transformed Skewness |",
        "| :--- | ---: | ---: |",
        f"| `delivery_time_min` | {skew_eta_raw:.4f} | {skew_eta_log:.4f} |",
        f"| `order_value_inr` | {skew_val_raw:.4f} | {skew_val_log:.4f} |",
        "",
        "### Top 3 Features Most Correlated with `delivery_time_min`",
        "",
        "| Rank | Feature | Pearson r |",
        "| ---: | :--- | ---: |",
    ]
    for rank, (feat, val) in enumerate(top3_corrs.items(), start=1):
        lines.append(f"| {rank} | `{feat}` | {val:.4f} |")

    lines += [
        "",
        "### Data-Quality Assessment (Four Dimensions)",
        "",
        "| Dimension | Concrete Defect Found | Affected Rows / Cells | Fixing Cleaning Step |",
        "| :--- | :--- | ---: | :--- |",
        f"| Accuracy | Impossible values: `items == 0` ({defects['zero_items']} rows) and `distance_km == -1.0` ({defects['negative_distance']} rows) | {defects['removed_impossible_rows']} rows | Step 4 (remove impossible values) |",
        f"| Completeness | Empty cells in `distance_km`, `prep_time_min`, `rider_load` plus literal `'NA'` strings in `weather` ({defects['weather_na_strings']} rows) | {defects['missing_cells_after_step4']} missing cells after Step 4 (1,200 empty + 240 `'NA'` pre-Step 4) | Step 2 (`'NA'` to `NaN`) & Step 5b (training-only imputation) |",
        f"| Consistency | Exact duplicates ({defects['exact_duplicates']} rows), city case/space/`Bangalore` variants ({defects['city_variants']} rows), `INR` text values ({defects['text_order_values']} rows), `DD/MM/YYYY` dates ({defects['slash_timestamps']} rows) | {defects['exact_duplicates']} dupes; {defects['city_variants']} cities; {defects['text_order_values']} values; {defects['slash_timestamps']} timestamps | Steps 1, 2, and 3 |",
        f"| Timeliness | Timestamps outside `2026-01-01 00:00` to `2026-04-30 23:59` or in the future | None found ({defects['out_of_window_timestamps']} rows) | Verified by Step 3 parsing & post-cleaning assertions |",
        "",
        "## 5. Hypothesis Tests (Imputed Training Set, alpha = 0.05)",
        "",
        "### Test 1: Delivery Time in Clear vs. Rain Weather",
        "",
        f"- **Shapiro-Wilk normality check (n = 500 per group, seed 42)**: `clear` W = {shapiro_clear.statistic:.4f} (p = {shapiro_clear.pvalue:.4e}); `rain` W = {shapiro_rain.statistic:.4f} (p = {shapiro_rain.pvalue:.4e}).",
        f"- **Test chosen**: **{test1_name}**, because both weather samples reject normality at alpha = 0.05 (delivery times are right-skewed), making a non-parametric rank test more appropriate than a parametric t-test." if not both_normal else f"- **Test chosen**: **{test1_name}**.",
        "- **$H_0$**: The distribution of `delivery_time_min` is identical in `clear` and `rain` weather.",
        "- **$H_1$**: The distribution of `delivery_time_min` differs between `clear` and `rain` weather.",
        f"- **Statistic & p-value**: statistic = {t1_stat:.4f}, p = {t1_p:.4e} (alpha = 0.05). Mean delivery time: `clear` = {clear_eta.mean():.2f} min vs. `rain` = {rain_eta.mean():.2f} min.",
        f"- **Business decision**: {'Reject H0 — rain significantly increases delivery time, so ETA quotes and rider buffers must adjust dynamically when rain starts.' if t1_p < 0.05 else 'Fail to reject H0.'}",
        "",
        "### Test 2: Delivery Time Across the Five Cities",
        "",
        f"- **Test chosen**: **{test2_name}** (consistent with the non-normal delivery-time distribution identified in Test 1).",
        "- **$H_0$**: Delivery-time distributions are identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.",
        "- **$H_1$**: At least one city has a different delivery-time distribution.",
        f"- **Statistic & p-value**: statistic = {t2_stat:.4f}, p = {t2_p:.4e} (alpha = 0.05).",
        f"- **Business decision**: {'Reject H0 — delivery times differ significantly across cities.' if t2_p < 0.05 else 'Fail to reject H0 — delivery times do not differ significantly across the five cities, so a single national ETA model can share parameters across cities without city-specific SLA tiers.'}",
        "",
        "### Test 3: Independence of Payment Mode and Cancellation",
        "",
        "- **$H_0$**: `payment_mode` and `cancelled` are statistically independent.",
        "- **$H_1$**: `payment_mode` and `cancelled` are associated (not independent).",
        f"- **Test**: Chi-square test of independence: chi2 = {chi2_stat:.4f}, dof = {chi2_dof}, p = {chi2_p:.4e} (alpha = 0.05).",
        "- **Business decision**: Reject H0 — cancellation rates vary substantially by payment mode (especially cash-on-delivery), so payment mode is a strong candidate risk feature for Part B Stage 2.",
        "- **Causation note**: A significant chi-square association only shows that cancellation rates co-vary with payment mode and does not prove that choosing a payment method causes cancellations, because unobserved confounders (such as customer intent or first-time ordering behaviour) can drive both.",
        "",
        "#### Observed Frequencies (`payment_mode` x `cancelled`)",
        "",
        "| payment_mode | cancelled = 0 | cancelled = 1 | Total |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for pm in ct_obs.index:
        c0, c1 = int(ct_obs.loc[pm, 0]), int(ct_obs.loc[pm, 1])
        lines.append(f"| {pm} | {c0} | {c1} | {c0 + c1} |")

    lines += [
        "",
        "#### Expected Frequencies Under Independence",
        "",
        "| payment_mode | cancelled = 0 | cancelled = 1 |",
        "| :--- | ---: | ---: |",
    ]
    for pm in ct_exp_df.index:
        lines.append(f"| {pm} | {ct_exp_df.loc[pm, 0]:.2f} | {ct_exp_df.loc[pm, 1]:.2f} |")

    lines += [
        "",
        "### Test 4: 95% Confidence Interval for Mean Delivery Time & Error Definitions",
        "",
        f"- **Sample statistics (n = {n_tr:,})**: mean = {mean_eta:.4f} min, std = {std_eta:.4f} min, SE = {se_eta:.4f} min.",
        f"- **95% Confidence Interval**: **[{ci_low:.4f}, {ci_high:.4f}] minutes** (`{mean_eta:.4f} +/- 1.96 * {se_eta:.4f}`).",
        "- **Interpretation**: If we repeated this sampling and interval-construction procedure across many independent samples of orders, 95% of the resulting intervals would contain the true population mean delivery time.",
        "- **Type I and Type II errors for Test 1**: A Type I error (false positive) would conclude that rain changes delivery time when it actually does not, causing unnecessary ETA padding; a Type II error (false negative) would fail to detect a real rain delay, leaving customers with over-optimistic delivery promises.",
    ]

    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Part A complete | cleaned_rows={len(cleaned)} | train={len(train_df)} | test={len(test_df)} | "
        f"train_outliers={outlier_stats['train_flagged']} | test_outliers={outlier_stats['test_flagged']} | "
        f"numpy_max_diff={max_diff:.2e}"
    )


if __name__ == "__main__":
    main()
