"""Data cleaning, outlier flagging, and training-only imputation for orders.csv."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _count_missing_audit_cells(df: pd.DataFrame) -> int:
    return int(df[MISSING_AUDIT_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders.csv preserving literal 'NA' strings while parsing empty cells as NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _parse_order_ts(series: pd.Series) -> pd.Series:
    """Parse mixed YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM timestamps using explicit formats."""
    s = series.astype(str).str.strip()
    is_slash = s.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[~is_slash] = pd.to_datetime(s.loc[~is_slash], format="%Y-%m-%d %H:%M")
    parsed.loc[is_slash] = pd.to_datetime(s.loc[is_slash], format="%d/%m/%Y %H:%M")
    return parsed


def _parse_order_value(series: pd.Series) -> pd.Series:
    """Convert order_value_inr strings like 'INR 1,240' and numeric strings to float."""
    cleaned = (
        series.astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return cleaned.astype(float)


def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, int]]:
    """Apply the four ordered cleaning steps and return (cleaned_df, audit_log, defect_counts)."""
    out = df.copy()
    audit_log: List[Dict[str, object]] = [
        {
            "step": "Raw loaded (keep_default_na=False)",
            "rows": len(out),
            "missing_cells": _count_missing_audit_cells(out),
            "notes": "Literal 'NA' in weather preserved as text; empty cells loaded as NaN",
        }
    ]

    dup_count = int(out.duplicated(keep="first").sum())
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 1: Remove exact duplicates",
            "rows": len(out),
            "missing_cells": _count_missing_audit_cells(out),
            "notes": f"Removed {dup_count} exact duplicate rows",
        }
    )

    city_raw = out["city"].astype(str)
    city_clean = city_raw.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    city_defect_count = int((city_raw != city_clean).sum())
    weather_na_str_count = int((out["weather"].astype(str).str.strip() == "NA").sum())

    out["city"] = city_clean
    out["weather"] = out["weather"].astype(str).str.strip().replace({"NA": np.nan})
    out["payment_mode"] = out["payment_mode"].astype(str).str.strip().str.lower()
    audit_log.append(
        {
            "step": "Step 2: Standardise strings & weather 'NA'",
            "rows": len(out),
            "missing_cells": _count_missing_audit_cells(out),
            "notes": f"Standardised {city_defect_count} city values; converted {weather_na_str_count} weather 'NA' strings to NaN",
        }
    )

    slash_ts_count = int(out["order_ts"].astype(str).str.contains("/", regex=False).sum())
    text_val_count = int(out["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())

    out["order_value_inr"] = _parse_order_value(out["order_value_inr"])
    out["order_ts"] = _parse_order_ts(out["order_ts"])
    for num_col in ["distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")
    for int_col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        out[int_col] = pd.to_numeric(out[int_col], errors="raise").astype(int)

    audit_log.append(
        {
            "step": "Step 3: Correct types (value & timestamps)",
            "rows": len(out),
            "missing_cells": _count_missing_audit_cells(out),
            "notes": f"Parsed {text_val_count} 'INR ...' values to float and {slash_ts_count} DD/MM/YYYY timestamps",
        }
    )

    zero_items_count = int((out["items"] == 0).sum())
    neg_dist_count = int((out["distance_km"] < 0).sum())
    impossible_mask = (out["items"] == 0) | (out["distance_km"] < 0)
    removed_impossible = int(impossible_mask.sum())
    out = out.loc[~impossible_mask].reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 4: Remove impossible values",
            "rows": len(out),
            "missing_cells": _count_missing_audit_cells(out),
            "notes": f"Removed {removed_impossible} rows (items==0: {zero_items_count}, distance_km<0: {neg_dist_count})",
        }
    )

    out_of_window = int(
        (~out["order_ts"].between(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59"))).sum()
    )

    defect_counts = {
        "exact_duplicates": dup_count,
        "city_variants": city_defect_count,
        "weather_na_strings": weather_na_str_count,
        "slash_timestamps": slash_ts_count,
        "text_order_values": text_val_count,
        "zero_items": zero_items_count,
        "negative_distance": neg_dist_count,
        "removed_impossible_rows": removed_impossible,
        "missing_cells_after_step4": _count_missing_audit_cells(out),
        "out_of_window_timestamps": out_of_window,
    }
    return out, audit_log, defect_counts


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Fail loudly if any post-cleaning data integrity invariant is violated."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == EXPECTED_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Found rows with items < 1"
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km values"
    assert df["order_ts"].notna().all(), "Found unparsed NaT timestamps"
    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    ).all(), "Found timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr contains missing values"


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Flag order_value_inr IQR outliers using fences learned strictly on the training set."""
    tr = train.copy()
    te = test.copy()
    q1 = float(tr["order_value_inr"].quantile(0.25))
    q3 = float(tr["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    tr["is_value_outlier"] = ((tr["order_value_inr"] < lower) | (tr["order_value_inr"] > upper)).astype(int)
    te["is_value_outlier"] = ((te["order_value_inr"] < lower) | (te["order_value_inr"] > upper)).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    return tr, te, stats


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Impute numeric medians and weather mode learned strictly on the training set."""
    tr = train.copy()
    te = test.copy()

    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    learned: Dict[str, object] = {}
    for col in num_cols:
        med = float(tr[col].median())
        learned[col] = med
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])
    learned["weather"] = weather_mode
    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert tr.isna().sum().sum() == 0, "Training set still has missing values after imputation"
    assert te.isna().sum().sum() == 0, "Test set still has missing values after imputation"
    return tr, te, learned
