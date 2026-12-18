"""Part B Stage 2: Cancellation-Risk Classifier, Resampling, Cost Thresholding, and SHAP.
Run from repository root or Google Colab: python scripts/partB_cancel.py
"""
from __future__ import annotations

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
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    compute_freq_counts,
    make_model_pipeline,
    make_preprocessor,
)

SEED = 42
COST_FN = 120.0
COST_FP = 15.0


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true) * 1000.0)


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df["cancelled"].to_numpy(dtype=int)
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    freq_counts = compute_freq_counts(train_df)

    tr_pos, tr_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    te_pos, te_neg = int((y_test == 1).sum()), int((y_test == 0).sum())
    tr_pos_rate, te_pos_rate = float(y_train.mean()), float(y_test.mean())
    dummy_acc_tr, dummy_acc_te = float(1.0 - tr_pos_rate), float(1.0 - te_pos_rate)

    leaky_num = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]

    def build_leaky_features(df: pd.DataFrame, fc: dict) -> pd.DataFrame:
        base = build_features(df, fc)
        base["refund_issued"] = df["refund_issued"].astype(float).values
        base["delivery_time_min"] = df["delivery_time_min"].astype(float).values
        return base

    leaky_prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_num),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    leaky_pipe = Pipeline([
        ("features", FunctionTransformer(build_leaky_features, kw_args={"fc": freq_counts}, validate=False)),
        ("prep", leaky_prep),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    leaky_pipe.fit(train_df, y_train)
    leaky_test_roc = float(roc_auc_score(y_test, leaky_pipe.predict_proba(test_df)[:, 1]))

    lr_def = make_model_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), freq_counts, linear_family=True)
    lr_def.fit(train_df, y_train)
    p_def = lr_def.predict_proba(test_df)[:, 1]
    y_pred_def = lr_def.predict(test_df)
    tn_d, fp_d, fn_d, tp_d = [int(x) for x in confusion_matrix(y_test, y_pred_def, labels=[0, 1]).ravel()]
    hand_prec_d = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0.0
    hand_rec_d = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0.0
    hand_f1_d = (2 * hand_prec_d * hand_rec_d / (hand_prec_d + hand_rec_d)) if (hand_prec_d + hand_rec_d) > 0 else 0.0
    lib_prec_d = float(precision_score(y_test, y_pred_def, zero_division=0))
    lib_rec_d = float(recall_score(y_test, y_pred_def, zero_division=0))
    lib_f1_d = float(f1_score(y_test, y_pred_def, zero_division=0))
    assert abs(hand_prec_d - lib_prec_d) < 1e-12
    assert abs(hand_rec_d - lib_rec_d) < 1e-12
    assert abs(hand_f1_d - lib_f1_d) < 1e-12

    lr_bal = make_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        freq_counts, linear_family=True,
    )
    lr_bal.fit(train_df, y_train)
    y_pred_bal = lr_bal.predict(test_df)
    tn_b, fp_b, fn_b, tp_b = [int(x) for x in confusion_matrix(y_test, y_pred_bal, labels=[0, 1]).ravel()]
    prec_b = float(precision_score(y_test, y_pred_bal, zero_division=0))
    rec_b = float(recall_score(y_test, y_pred_bal, zero_division=0))
    f1_b = float(f1_score(y_test, y_pred_bal, zero_division=0))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scale_pos = float(tr_neg / tr_pos)
    approaches = [
        ("a) Logistic Regression (default)", make_model_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), freq_counts, linear_family=True)),
        ("b) Logistic Regression (class_weight='balanced')", make_model_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), freq_counts, linear_family=True)),
        ("c) Logistic Regression + SMOTE (imblearn Pipeline)", ImbPipeline(steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
            ("prep", make_preprocessor(linear_family=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ])),
        ("d) Random Forest (class_weight='balanced')", make_model_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1), freq_counts, linear_family=False)),
        ("e) XGBoost (scale_pos_weight)", make_model_pipeline(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos, random_state=SEED, n_jobs=-1, eval_metric="logloss", tree_method="hist"), freq_counts, linear_family=False)),
    ]
    scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
    cv_summary = []
    for name, pipe in approaches:
        res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_summary.append({
            "name": name, "pipe": pipe,
            "precision": float(res["test_precision"].mean()),
            "recall": float(res["test_recall"].mean()),
            "f1": float(res["test_f1"].mean()),
            "pr_auc": float(res["test_pr_auc"].mean()),
            "pr_auc_std": float(res["test_pr_auc"].std()),
            "roc_auc": float(res["test_roc_auc"].mean()),
        })

    cv_ranked = sorted(cv_summary, key=lambda r: r["pr_auc"], reverse=True)
    best_entry, second_entry = cv_ranked[0], cv_ranked[1]
    near_tie = (best_entry["pr_auc"] - second_entry["pr_auc"]) < best_entry["pr_auc_std"]

    dt_full = make_model_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts, linear_family=False)
    dt_full.fit(train_df, y_train)
    dt_full_tr_pr = float(average_precision_score(y_train, dt_full.predict_proba(train_df)[:, 1]))
    dt_full_te_pr = float(average_precision_score(y_test, dt_full.predict_proba(test_df)[:, 1]))

    dt_pruned = make_model_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=20, random_state=SEED), freq_counts, linear_family=False)
    dt_pruned.fit(train_df, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(train_df)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(test_df)[:, 1]))

    p1_root = float(y_train.mean())
    hand_gini = 1.0 - ((1.0 - p1_root) ** 2 + p1_root ** 2)
    lib_gini = float(dt_pruned.named_steps["model"].tree_.impurity[0])
    assert abs(hand_gini - lib_gini) < 1e-9

    tree_rules_txt = export_text(dt_pruned.named_steps["model"], feature_names=list(dt_pruned.named_steps["prep"].get_feature_names_out()), max_depth=4)

    oof_probs = cross_val_predict(best_entry["pipe"], train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    best_thresh, best_oof_cost = 0.50, 1e18
    for th in np.round(np.arange(0.05, 0.951, 0.01), 2):
        c_val = expected_cost_per_1000(y_train, (oof_probs >= th).astype(int))
        if c_val < best_oof_cost:
            best_oof_cost, best_thresh = c_val, float(th)

    final_cancel_pipe = best_entry["pipe"]
    final_cancel_pipe.fit(train_df, y_train)
    test_probs = final_cancel_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    pred_opt = (test_probs >= best_thresh).astype(int)
    cm_opt = confusion_matrix(y_test, pred_opt, labels=[0, 1])
    cost_opt = expected_cost_per_1000(y_test, pred_opt)
    rec_opt = float(recall_score(y_test, pred_opt, zero_division=0))
    prec_opt = float(precision_score(y_test, pred_opt, zero_division=0))

    pred_05 = (test_probs >= 0.50).astype(int)
    cm_05 = confusion_matrix(y_test, pred_05, labels=[0, 1])
    cost_05 = expected_cost_per_1000(y_test, pred_05)
    rec_05 = float(recall_score(y_test, pred_05, zero_division=0))
    prec_05 = float(precision_score(y_test, pred_05, zero_division=0))

    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump({
            "threshold": best_thresh,
            "model": best_entry["name"],
            "oof_cost_per_1000_inr": round(best_oof_cost, 2),
            "test_cost_per_1000_inr": round(cost_opt, 2),
            "cost_fn_inr": COST_FN,
            "cost_fp_inr": COST_FP,
        }, f, indent=2)

    model_path = "models/cancel_pipeline.joblib"
    joblib.dump(final_cancel_pipe, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    assert model_size_mb < 25.0

    xgb_pipe = approaches[4][1]
    xgb_pipe.fit(train_df, y_train)
    X_test_xgb = xgb_pipe.named_steps["prep"].transform(xgb_pipe.named_steps["features"].transform(test_df))
    xgb_feat_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
    xgb_model = xgb_pipe.named_steps["model"]

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_xgb)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    raw_margins = xgb_model.predict(X_test_xgb, output_margin=True)
    xgb_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    top5_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_feat_names).sort_values(ascending=False).head(5)

    order_idx_sorted = np.argsort(xgb_probs)
    case_details = []
    for label, idx in [("Highest predicted risk", int(order_idx_sorted[-1])), ("Median predicted risk", int(order_idx_sorted[len(order_idx_sorted) // 2])), ("Lowest predicted risk", int(order_idx_sorted[0]))]:
        sv = shap_values[idx]
        margin = float(raw_margins[idx])
        reconstructed = float(base_val + sv.sum())
        diff = abs(reconstructed - margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label}: diff={diff}"
        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        row_info = test_df.iloc[idx]
        case_details.append({
            "label": label, "order_id": int(row_info["order_id"]), "prob": float(xgb_probs[idx]),
            "base_value": base_val, "raw_margin": margin, "reconstructed": reconstructed, "diff": diff,
            "contribs": [(xgb_feat_names[j], float(sv[j])) for j in top3_idx],
            "weather": str(row_info["weather"]), "payment_mode": str(row_info["payment_mode"]),
        })

    lines = [
        "# Part B, Stage 2 — Cancellation-Risk Classifier",
        "",
        "## 1. Framing and Class-Imbalance Diagnostics",
        "",
        "- **Positive class**: `cancelled = 1` (order cancelled before delivery).",
        f"- **Class counts**: Training set = **{tr_pos}** cancelled / **{tr_neg}** completed (positive rate = **{tr_pos_rate:.4f}**); Test set = **{te_pos}** cancelled / **{te_neg}** completed (positive rate = **{te_pos_rate:.4f}**).",
        f"- **Dummy 'never cancelled' accuracy**: **{dummy_acc_tr:.4f}** (train) and **{dummy_acc_te:.4f}** (test).",
        f"- **No-skill Precision-Recall AUC**: **{tr_pos_rate:.4f}** (train) / **{te_pos_rate:.4f}** (test).",
        "- **Why PR-AUC over Accuracy and ROC-AUC**: Because ~93.5% of orders succeed, a constant-zero dummy classifier gets ~93.5% accuracy and ROC-AUC remains inflated by abundant true negatives. PR-AUC focuses directly on the rare positive class and the precision-recall trade-off governing proactive outreach.",
        "",
        "## 2. Leakage Audit with Evidence",
        "",
        f"- Plain Logistic Regression trained WITH `refund_issued` and `delivery_time_min`: test ROC-AUC = **{leaky_test_roc:.4f}**.",
        "- Both columns occur only *after* order outcome/delivery and are excluded from all subsequent models.",
        "",
        "### Updated Leakage Register (Order-Time Cancellation Risk)",
        "",
        "| Column (`orders.csv`) | Decision | Reason |",
        "| :--- | :--- | :--- |",
        "| `order_id`, `customer_id` | Excluded | Arbitrary identifiers |",
        "| `cancelled` | Excluded | Binary classification target |",
        "| `refund_issued` | Excluded | Post-outcome leakage |",
        "| `delivery_time_min` | Excluded | Realised only after delivery completes |",
        "| `is_value_outlier` | Excluded | Audit flag reserved for Part C |",
        "| `prep_time_min` | **Kept** | Estimated kitchen prep time available at order placement |",
        "| `rider_load` | **Kept** | Live nearby rider load from dispatch at order placement |",
        "",
        "## 3. Logistic Regression (Default vs. Class-Weighted)",
        "",
        f"- **Default Logistic Regression (0.50)**: TN={tn_d}, FP={fp_d}, FN={fn_d}, TP={tp_d} | Precision={lib_prec_d:.4f}, Recall={lib_rec_d:.4f}, F1={lib_f1_d:.4f}.",
        f"- **Hand-computation assertion**: matched scikit-learn precision/recall/F1 to `< 1e-12`.",
        f"- **Balanced Logistic Regression (`class_weight='balanced'`, 0.50)**: TN={tn_b}, FP={fp_b}, FN={fn_b}, TP={tp_b} | Precision={prec_b:.4f}, Recall={rec_b:.4f}, F1={f1_b:.4f}.",
        "",
        "### Predicted Probabilities vs. Default 0.50 Class Predictions (First 5 Test Orders)",
        "",
        "| Test Row | `order_id` | Actual `cancelled` | Predicted Probability | Predicted Class (0.50) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in range(5):
        lines.append(f"| {i} | {int(test_df.iloc[i]['order_id'])} | {int(y_test[i])} | {p_def[i]:.4f} | {int(y_pred_def[i])} |")

    lines += [
        "",
        "## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison",
        "",
        "| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Std) | CV ROC-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in cv_summary:
        lines.append(f"| {r['name']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['pr_auc']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |")

    tie_note = (
        f"Note: the gap between the top two approaches ({best_entry['pr_auc']:.4f} vs. {second_entry['pr_auc']:.4f}) is smaller than one fold standard deviation ({best_entry['pr_auc_std']:.4f}), representing a near-tie; we select **{best_entry['name']}** by the pre-specified mean CV PR-AUC criterion."
        if near_tie else f"**{best_entry['name']}** leads by more than one fold standard deviation."
    )
    lines += [
        "",
        f"- **Selected model**: **{best_entry['name']}** (mean CV PR-AUC = **{best_entry['pr_auc']:.4f} +/- {best_entry['pr_auc_std']:.4f}**). {tie_note}",
        "",
        "## 5. Interpretable Decision Tree and Pruning",
        "",
        "| Tree Model | Train PR-AUC | Test PR-AUC | Train-Test Gap |",
        "| :--- | ---: | ---: | ---: |",
        f"| Unconstrained Decision Tree (Gini) | {dt_full_tr_pr:.4f} | {dt_full_te_pr:.4f} | {dt_full_tr_pr - dt_full_te_pr:+.4f} |",
        f"| Pruned Decision Tree (`max_depth=4, min_samples_leaf=20`) | {dt_pruned_tr_pr:.4f} | {dt_pruned_te_pr:.4f} | {dt_pruned_tr_pr - dt_pruned_te_pr:+.4f} |",
        "",
        f"- **Root Gini impurity verification**: hand `{hand_gini:.10f}` vs. library `{lib_gini:.10f}` (assertion `< 1e-9` passed).",
        "",
        "### Pruned Tree Rules (depth <= 4)",
        "",
        "```text",
        tree_rules_txt.strip(),
        "```",
        "",
        "## 6. Business-Cost Threshold Tuning (INR 120 FN / INR 15 FP)",
        "",
        f"- Optimal OOF threshold: **{best_thresh:.2f}** (OOF expected cost = **INR {best_oof_cost:.2f}** per 1,000 orders). Saved to `models/cancel_threshold.json`.",
        f"- Test-set ranking metrics: **PR-AUC = {test_pr_auc:.4f}**, **ROC-AUC = {test_roc_auc:.4f}**.",
        "",
        "| Threshold | Cost (INR / 1,000 orders) | Test Precision | Test Recall | TN | FP | FN | TP |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {best_thresh:.2f} (Cost-Optimal) | {cost_opt:.2f} | {prec_opt:.4f} | {rec_opt:.4f} | {int(cm_opt[0,0])} | {int(cm_opt[0,1])} | {int(cm_opt[1,0])} | {int(cm_opt[1,1])} |",
        f"| 0.50 (Default) | {cost_05:.2f} | {prec_05:.4f} | {rec_05:.4f} | {int(cm_05[0,0])} | {int(cm_05[0,1])} | {int(cm_05[1,0])} | {int(cm_05[1,1])} |",
        "",
        "## 7. SHAP Explainability (XGBoost TreeExplainer)",
        "",
        "### Global Top-5 Features by Mean |SHAP|",
        "",
        "| Rank | Feature | Mean |SHAP| (log-odds) |",
        "| ---: | :--- | ---: |",
    ]
    for rank, (f_name, val) in enumerate(top5_shap.items(), start=1):
        lines.append(f"| {rank} | `{f_name}` | {val:.4f} |")

    lines += [
        "",
        "### Local Explanations for Three Test Orders (Additivity Verified Against Raw Margin)",
        "",
        "| Case | `order_id` | Predicted Prob | Base Value | Sum(SHAP) + Base | Raw Margin | Abs Diff | Top 3 Contributions (Feature: SHAP) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for c in case_details:
        c_str = "; ".join(f"`{fn}`: {v:+.4f}" for fn, v in c["contribs"])
        lines.append(f"| {c['label']} | {c['order_id']} | {c['prob']:.4f} | {c['base_value']:+.4f} | {c['reconstructed']:+.4f} | {c['raw_margin']:+.4f} | {c['diff']:.2e} | {c_str} |")

    lines += [""]
    for c in case_details:
        top_f = c["contribs"][0][0].replace("num__", "").replace("cat__", "")
        lines.append(f"- **{c['label']} (order {c['order_id']}, prob {c['prob']:.3f})**: Risk is primarily driven by `{top_f}` (SHAP {c['contribs'][0][1]:+.3f}), alongside weather `{c['weather']}` and payment mode `{c['payment_mode']}`.")

    lines += [
        "",
        "## 8. Saved Artefacts",
        "",
        f"- Pipeline: `models/cancel_pipeline.joblib` (**{model_size_mb:.2f} MB**, under 25 MB, `build_features` embedded as step 1).",
        "- Threshold: `models/cancel_threshold.json`.",
    ]

    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Part B Stage 2 complete | best={best_entry['name']} | cv_pr_auc={best_entry['pr_auc']:.4f} | "
        f"test_pr_auc={test_pr_auc:.4f} | opt_thresh={best_thresh:.2f} | "
        f"test_cost_opt={cost_opt:.2f} vs test_cost_05={cost_05:.2f} | model_mb={model_size_mb:.2f}"
    )


if __name__ == "__main__":
    main()
