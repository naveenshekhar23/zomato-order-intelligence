"""Population Stability Index (PSI) data drift detector for numeric and categorical features."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

NUMERIC_DRIFT_COLS = ["distance_km", "prep_time_min", "order_value_inr", "rider_load"]
CAT_DRIFT_COLS = ["city", "weather", "payment_mode"]
EPS = 1e-6


def numeric_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref_vals = ref.dropna().to_numpy(dtype=float)
    cur_vals = cur.dropna().to_numpy(dtype=float)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_hist, _ = np.histogram(ref_vals, bins=edges)
    cur_hist, _ = np.histogram(cur_vals, bins=edges)
    ref_pct = np.clip(ref_hist / max(len(ref_vals), 1), EPS, 1.0)
    cur_pct = np.clip(cur_hist / max(len(cur_vals), 1), EPS, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    ref_vc = ref.fillna("MISSING").value_counts(normalize=True)
    cur_vc = cur.fillna("MISSING").value_counts(normalize=True)
    cats = sorted(set(ref_vc.index) | set(cur_vc.index))
    psi = 0.0
    for c in cats:
        p = max(float(ref_vc.get(c, 0.0)), EPS)
        q = max(float(cur_vc.get(c, 0.0)), EPS)
        psi += (q - p) * np.log(q / p)
    return float(psi)


def classify_psi(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_drift"


def compute_drift_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for col in NUMERIC_DRIFT_COLS:
        val = numeric_psi(ref_df[col], cur_df[col])
        rows.append({"feature": col, "type": "numeric", "psi": round(val, 4), "status": classify_psi(val)})
    for col in CAT_DRIFT_COLS:
        val = categorical_psi(ref_df[col], cur_df[col])
        rows.append({"feature": col, "type": "categorical", "psi": round(val, 4), "status": classify_psi(val)})
    return rows


def simulate_shifted_batch(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 6.0
    shifted["prep_time_min"] = shifted["prep_time_min"] + 10.0
    mask = rng.random(len(shifted)) < 0.60
    shifted.loc[mask, "weather"] = "heavy_rain"
    return shifted


def main() -> None:
    train_df = pd.read_csv(REPO_ROOT / "data" / "train.csv")
    test_df = pd.read_csv(REPO_ROOT / "data" / "test.csv")
    shifted_df = simulate_shifted_batch(test_df)

    base = compute_drift_report(train_df, test_df)
    shifted = compute_drift_report(train_df, shifted_df)

    print("Baseline (train vs test):")
    for r in base:
        print(f"  {r['feature']}: PSI={r['psi']:.4f} ({r['status']})")
    print("Shifted batch (train vs shifted test):")
    for r in shifted:
        print(f"  {r['feature']}: PSI={r['psi']:.4f} ({r['status']})")


if __name__ == "__main__":
    main()
