"""MLOps release gates: validates model artifacts, size limits, and test metrics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


def run_gates(
    max_eta_rmse: float = 6.0,
    min_cancel_pr_auc: float = 0.25,
    max_model_mb: float = 25.0,
) -> tuple[bool, list[dict]]:
    checks: list[dict] = []

    eta_path = REPO_ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = REPO_ROOT / "models" / "cancel_pipeline.joblib"
    thresh_path = REPO_ROOT / "models" / "cancel_threshold.json"
    mlp_path = REPO_ROOT / "models" / "cancel_mlp.pt"
    test_path = REPO_ROOT / "data" / "test.csv"

    # Gate 1: Artifact existence and size < 25 MB
    for p in [eta_path, cancel_path, thresh_path, mlp_path]:
        exists = p.exists()
        size_mb = (p.stat().st_size / (1024 * 1024)) if exists else float("inf")
        ok = exists and size_mb < max_model_mb
        checks.append(
            {
                "gate": f"artifact_size:{p.name}",
                "observed": f"{size_mb:.3f} MB" if exists else "MISSING",
                "threshold": f"< {max_model_mb:.1f} MB",
                "passed": ok,
            }
        )

    if not all(c["passed"] for c in checks):
        return False, checks

    # Gate 2: Threshold JSON validity
    thresh_obj = json.loads(thresh_path.read_text(encoding="utf-8"))
    opt_thresh = float(thresh_obj.get("threshold", thresh_obj.get("optimal_threshold", -1.0)))
    th_ok = 0.0 < opt_thresh < 1.0
    checks.append(
        {
            "gate": "cancel_threshold_valid",
            "observed": f"{opt_thresh:.4f}",
            "threshold": "0 < t < 1",
            "passed": th_ok,
        }
    )

    # Gate 3: ETA test RMSE
    test_df = pd.read_csv(test_path)
    eta_model = joblib.load(eta_path)
    eta_preds = eta_model.predict(test_df)
    eta_rmse = float(root_mean_squared_error(test_df["delivery_time_min"], eta_preds))
    checks.append(
        {
            "gate": "eta_test_rmse",
            "observed": f"{eta_rmse:.4f}",
            "threshold": f"<= {max_eta_rmse:.2f}",
            "passed": eta_rmse <= max_eta_rmse,
        }
    )

    # Gate 4: Cancellation test PR-AUC
    cancel_model = joblib.load(cancel_path)
    cancel_probs = cancel_model.predict_proba(test_df)[:, 1]
    pr_auc = float(average_precision_score(test_df["cancelled"], cancel_probs))
    checks.append(
        {
            "gate": "cancel_test_pr_auc",
            "observed": f"{pr_auc:.4f}",
            "threshold": f">= {min_cancel_pr_auc:.2f}",
            "passed": pr_auc >= min_cancel_pr_auc,
        }
    )

    # Gate 5: No NaN predictions
    no_nan = bool(np.isfinite(eta_preds).all() and np.isfinite(cancel_probs).all())
    checks.append(
        {
            "gate": "finite_predictions",
            "observed": str(no_nan),
            "threshold": "True",
            "passed": no_nan,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLOps model release gates.")
    parser.add_argument("--max-eta-rmse", type=float, default=6.0)
    parser.add_argument("--min-cancel-pr-auc", type=float, default=0.25)
    parser.add_argument("--max-model-mb", type=float, default=25.0)
    args = parser.parse_args()

    passed, checks = run_gates(
        max_eta_rmse=args.max_eta_rmse,
        min_cancel_pr_auc=args.min_cancel_pr_auc,
        max_model_mb=args.max_model_mb,
    )
    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"[{status}] {c['gate']}: observed={c['observed']} (threshold {c['threshold']})")

    if passed:
        print("RELEASE GATES: PASSED")
        sys.exit(0)
    else:
        print("RELEASE GATES: FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
