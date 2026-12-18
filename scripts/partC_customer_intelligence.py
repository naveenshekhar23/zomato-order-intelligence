"""Part C: Customer Segmentation, Anomaly Detection, and Item-Based Collaborative Filtering.
Run from repository root or Google Colab: python scripts/partC_customer_intelligence.py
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
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


def dunn_index(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    max_diam = 0.0
    for c in unique_labels:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            d_c = dist_matrix[np.ix_(idx, idx)].max()
            if d_c > max_diam:
                max_diam = float(d_c)
    min_inter = np.inf
    for i in range(len(unique_labels)):
        idx_i = np.where(labels == unique_labels[i])[0]
        for j in range(i + 1, len(unique_labels)):
            idx_j = np.where(labels == unique_labels[j])[0]
            d_ij = dist_matrix[np.ix_(idx_i, idx_j)].min()
            if d_ij < min_inter:
                min_inter = float(d_ij)
    return float(min_inter / max_diam) if max_diam > 0 else 0.0


def score_anomaly(order_ids: np.ndarray, flags: np.ndarray, truth_set: set[int]) -> dict:
    y_true = np.array([1 if int(oid) in truth_set else 0 for oid in order_ids], dtype=int)
    y_pred = flags.astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {
        "flagged": int(y_pred.sum()),
        "tp": tp,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def fit_item_cf(ratings_df: pd.DataFrame):
    global_mean = float(ratings_df["rating"].mean())
    all_items = sorted(ratings_df["restaurant_id"].unique().tolist())
    item_to_idx = {rid: idx for idx, rid in enumerate(all_items)}
    user_means = {int(u): float(m) for u, m in ratings_df.groupby("user_id")["rating"].mean().to_dict().items()}

    users = sorted(ratings_df["user_id"].unique().tolist())
    user_to_idx = {uid: idx for idx, uid in enumerate(users)}
    mat = np.zeros((len(users), len(all_items)), dtype=np.float64)
    user_centred: dict[int, dict[int, float]] = {}
    for row in ratings_df.itertuples(index=False):
        u, i = int(row.user_id), int(row.restaurant_id)
        c_val = float(row.rating) - user_means[u]
        mat[user_to_idx[u], item_to_idx[i]] = c_val
        user_centred.setdefault(u, {})[i] = c_val

    norms = np.linalg.norm(mat, axis=0)
    normed = mat / np.where(norms == 0, 1.0, norms)[None, :]
    sim_mat = normed.T @ normed
    np.fill_diagonal(sim_mat, 0.0)
    sim_by_item = {rid: sim_mat[idx] for rid, idx in item_to_idx.items()}
    return global_mean, user_means, user_centred, sim_by_item, all_items, item_to_idx


def predict_item_cf(u, i, global_mean, user_means, user_centred, sim_by_item, item_to_idx, k_max=10) -> float:
    if u not in user_means:
        return global_mean
    u_mean = user_means[u]
    if i not in sim_by_item:
        return u_mean
    sim_vec = sim_by_item[i]
    neighbors = []
    for j, c_val in user_centred.get(u, {}).items():
        if j == i or j not in item_to_idx:
            continue
        s = float(sim_vec[item_to_idx[j]])
        if s > 0.0:
            neighbors.append((s, j, c_val))
    if not neighbors:
        return u_mean
    neighbors.sort(key=lambda x: (-x[0], x[1]))
    top_n = neighbors[:k_max]
    num = sum(s * c_val for s, _, c_val in top_n)
    den = sum(abs(s) for s, _, _ in top_n)
    return float(u_mean + num / den) if den > 0 else u_mean


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    cust = pd.read_csv("data/customers.csv")
    seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X_cust = StandardScaler().fit_transform(cust[seg_cols])
    dist_mat = squareform(pdist(X_cust, metric="euclidean"))

    k_results, km_models = [], {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(X_cust)
        k_results.append((k, float(km.inertia_), dunn_index(dist_mat, labels)))
        km_models[k] = (km, labels)

    chosen_k = 3
    km3, labels3 = km_models[chosen_k]
    cust["cluster"] = labels3
    profile = cust.groupby("cluster")[seg_cols].mean()
    profile["size"] = cust.groupby("cluster").size()
    profile = profile.sort_values("avg_order_value_inr")

    seg_names, seg_actions = [], []
    for _, row in profile.iterrows():
        if row["promo_share"] >= 0.30:
            seg_names.append("High-Frequency Deal Seekers")
            seg_actions.append("Shift from flat discounts to loyalty-tier bundles (Gold) to preserve order frequency while improving unit margin.")
        elif row["late_night_share"] >= 0.25:
            seg_names.append("Premium Late-Night Spenders")
            seg_actions.append("Prioritise reliable late-night rider coverage and curated high-AOV menus after 10 PM with express delivery SLAs.")
        else:
            seg_names.append("Occasional Value Diners")
            seg_actions.append("Use targeted mid-week reactivation nudges and low-minimum free-delivery trials to lift monthly order frequency.")
    profile["business_name"] = seg_names
    profile["recommended_action"] = seg_actions

    pca = PCA(random_state=SEED).fit(X_cust)
    evr = pca.explained_variance_ratio_
    assert abs(float(evr.sum()) - 1.0) < 1e-6
    cum_evr = np.cumsum(evr)
    n_comp_95 = int(np.searchsorted(cum_evr, 0.95) + 1)
    centroids_2d = pca.transform(km3.cluster_centers_)[:, :2]
    centroid_map = {cid: (float(centroids_2d[cid, 0]), float(centroids_2d[cid, 1])) for cid in range(chosen_k)}

    tr_ord, te_ord = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    orders_all = pd.concat([tr_ord, te_ord], ignore_index=True)
    truth_set = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].astype(int).tolist())
    truth_in_clean = int(orders_all["order_id"].isin(truth_set).sum())

    anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    X_anom = orders_all[anom_cols].copy()
    for col in anom_cols:
        X_anom[col] = X_anom[col].fillna(X_anom[col].median())

    val = X_anom["order_value_inr"].to_numpy(dtype=float)
    flag_z = np.abs((val - val.mean()) / val.std(ddof=1)) > 3.0
    q1, q3 = np.percentile(val, [25, 75])
    iqr = q3 - q1
    flag_iqr = (val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr)
    flag_iso_01 = IsolationForest(contamination=0.01, random_state=SEED).fit_predict(X_anom) == -1

    oids = orders_all["order_id"].to_numpy(dtype=int)
    res_z = score_anomaly(oids, flag_z, truth_set)
    res_iqr = score_anomaly(oids, flag_iqr, truth_set)
    res_iso_01 = score_anomaly(oids, flag_iso_01, truth_set)

    iso_sens = []
    for cont in [0.005, 0.01, 0.02]:
        r = score_anomaly(oids, IsolationForest(contamination=cont, random_state=SEED).fit_predict(X_anom) == -1, truth_set)
        r["contamination"] = cont
        iso_sens.append(r)

    train_val_skew = float(tr_ord["order_value_inr"].skew())

    inter = pd.read_csv("data/interactions.csv")
    sparsity_panel = 1.0 - len(inter) / (3000 * 80)
    sparsity_active = 1.0 - len(inter) / (inter["user_id"].nunique() * inter["restaurant_id"].nunique())

    inter_tr, inter_te = train_test_split(inter, test_size=0.2, random_state=SEED)
    g_mean, u_means, u_cent, sim_by_item, all_items, item_to_idx = fit_item_cf(inter_tr)
    y_te_r = inter_te["rating"].to_numpy(dtype=float)
    rmse_global = float(root_mean_squared_error(y_te_r, np.full(len(inter_te), g_mean)))
    pred_cf = np.array([predict_item_cf(int(r.user_id), int(r.restaurant_id), g_mean, u_means, u_cent, sim_by_item, item_to_idx) for r in inter_te.itertuples(index=False)], dtype=float)
    rmse_cf = float(root_mean_squared_error(y_te_r, pred_cf))
    assert rmse_cf < rmse_global

    g_all, u_means_all, u_cent_all, sim_all, all_items_all, item_to_idx_all = fit_item_cf(inter)
    top5_recs = {}
    for uid in [1, 2, 3]:
        already_rated = set(inter.loc[inter["user_id"] == uid, "restaurant_id"].astype(int).tolist())
        scored = [(rid, predict_item_cf(uid, rid, g_all, u_means_all, u_cent_all, sim_all, item_to_idx_all)) for rid in all_items_all if rid not in already_rated]
        scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
        top5_recs[uid] = (len(already_rated), scored[:5])

    lines = [
        "# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation",
        "",
        "## 1. Customer Segmentation (K-Means, K = 2 to 7)",
        "",
        "| K | WCSS (Inertia) | Dunn Index |",
        "| ---: | ---: | ---: |",
    ]
    for k, wcss, dunn in k_results:
        lines.append(f"| {k} | {wcss:.2f} | {dunn:.4f} |")

    lines += [
        "",
        f"- **Choice of K = {chosen_k}**: WCSS drops sharply from K = 2 ({k_results[0][1]:.1f}) to K = 3 ({k_results[1][1]:.1f}) before flattening into an elbow, while the Dunn index peaks post-elbow at K = 3 ({k_results[1][2]:.4f}).",
        "",
        "## 2. Segment Profiles, Actions, and PCA",
        "",
        "| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cid, row in profile.iterrows():
        lines.append(f"| {cid} | {row['business_name']} | {int(row['size'])} | {row['monthly_orders']:.2f} | {row['avg_order_value_inr']:.2f} | {row['promo_share']:.3f} | {row['late_night_share']:.3f} | {row['recommended_action']} |")

    lines += [
        "",
        "### PCA Explained Variance",
        "",
        "| Component | Explained Variance Ratio | Cumulative Variance |",
        "| :--- | ---: | ---: |",
    ]
    for i, (e, ce) in enumerate(zip(evr, cum_evr), start=1):
        lines.append(f"| PC{i} | {e:.6f} | {ce:.6f} |")

    lines += [
        "",
        f"- Sum of explained-variance ratios: **{evr.sum():.6f}**. Components for >= 95% variance: **{n_comp_95}**.",
        "",
        "### Cluster Centroids in 2D PCA Space",
        "",
        "| Cluster | Business Name | PC1 | PC2 |",
        "| ---: | :--- | ---: | ---: |",
    ]
    for cid, row in profile.iterrows():
        c1, c2 = centroid_map[cid]
        lines.append(f"| {cid} | {row['business_name']} | {c1:+.4f} | {c2:+.4f} |")

    lines += [
        "",
        "- **PCA limitation**: PCA only captures linear combinations that maximise global variance, so it can compress smaller-variance dimensions like late-night share when projecting to 2D. Principal components also mix behavioural variables into abstract axes that are less directly interpretable for operations teams than unscaled metrics.",
        "",
        "## 3. Abnormal-Basket Anomaly Detection",
        "",
        f"Evaluated on all {len(orders_all):,} cleaned orders ({truth_in_clean} of 120 injected anomalies survived Step 4).",
        "",
        "| Method | Flagged Count | True Positives | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| (a) Z-score (`|z| > 3` on `order_value_inr`) | {res_z['flagged']} | {res_z['tp']} | {res_z['precision']:.4f} | {res_z['recall']:.4f} | {res_z['f1']:.4f} |",
        f"| (b) IQR rule (`1.5 * IQR` on `order_value_inr`) | {res_iqr['flagged']} | {res_iqr['tp']} | {res_iqr['precision']:.4f} | {res_iqr['recall']:.4f} | {res_iqr['f1']:.4f} |",
        f"| (c) Isolation Forest (`contamination=0.01`, 5 features) | {res_iso_01['flagged']} | {res_iso_01['tp']} | {res_iso_01['precision']:.4f} | {res_iso_01['recall']:.4f} | {res_iso_01['f1']:.4f} |",
        "",
        "## 4. Isolation Forest Sensitivity and Deployment Decision",
        "",
        "| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in iso_sens:
        lines.append(f"| {r['contamination']:.3f} | {r['flagged']} | {r['tp']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")

    lines += [
        "",
        f"I would deploy the **z-score rule (`|z| > 3` on `order_value_inr`)** for extreme-value basket detection—it achieves F1 = **{res_z['f1']:.4f}** (precision {res_z['precision']:.4f}, recall {res_z['recall']:.4f}) versus Isolation Forest's F1 = **{res_iso_01['f1']:.4f}** at `contamination=0.01`—optionally paired with Isolation Forest (`0.01`) for multivariate anomalies. Z-score rules fail under heavy skew or masking where extreme values inflate the mean and standard deviation. Although `order_value_inr` is strongly right-skewed (Part A skewness = **{train_val_skew:.2f}**), the injected baskets (INR 14,000–40,000) lie so far above normal orders that masking does not hide them here.",
        "",
        "## 5. Item-Based Collaborative Filtering",
        "",
        f"- **Matrix sparsity**: **{sparsity_panel:.4f}** over the 3,000 x 80 panel ({len(inter):,} ratings; {sparsity_active:.4f} over active users).",
        "- **Neighbour rule**: Mean-centred item-item cosine similarity fitted on 80% training ratings (`seed=42`); top at-most-10 positively similar rated neighbours (ties broken by smaller `restaurant_id`).",
        "",
        "| Predictor | Test RMSE |",
        "| :--- | ---: |",
        f"| (i) Global-Mean Predictor | {rmse_global:.4f} |",
        f"| (ii) Item-Based Collaborative Filter | {rmse_cf:.4f} |",
        "",
        f"- **Comparison**: Item-based CF is lower (**{rmse_cf:.4f}** vs. **{rmse_global:.4f}**). Despite **{sparsity_panel:.1%}** sparsity, 80 restaurants across 3,000 users (~246 ratings/restaurant) give dense enough co-rating overlap to learn cuisine clusters.",
        "",
        "### Top-5 Recommended Restaurants (Refit on All Ratings; Already-Rated Excluded)",
        "",
        "| User ID | Rated Count | Top-5 Recommendations (`restaurant_id`: predicted rating) |",
        "| ---: | ---: | :--- |",
    ]
    for uid in [1, 2, 3]:
        rcnt, t5 = top5_recs[uid]
        lines.append(f"| {uid} | {rcnt} | " + ", ".join(f"{rid} ({p:.4f})" for rid, p in t5) + " |")

    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"Part C complete | K={chosen_k} (WCSS={k_results[1][1]:.1f}, Dunn={k_results[1][2]:.4f}) | "
        f"anom_F1(z/iqr/iso)={res_z['f1']:.3f}/{res_iqr['f1']:.3f}/{res_iso_01['f1']:.3f} | "
        f"CF_RMSE={rmse_cf:.4f} vs Global={rmse_global:.4f} | "
        f"u1={[r for r, _ in top5_recs[1][1]]} | u2={[r for r, _ in top5_recs[2][1]]} | u3={[r for r, _ in top5_recs[3][1]]}"
    )


if __name__ == "__main__":
    main()
