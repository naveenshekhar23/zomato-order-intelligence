# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation (K-Means, K = 2 to 7)

| K | WCSS (Inertia) | Dunn Index |
| ---: | ---: | ---: |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Choice of K = 3**: WCSS drops sharply from K = 2 (3587.0) to K = 3 (900.6) before flattening into an elbow, while the Dunn index peaks post-elbow at K = 3 (0.3342).

## 2. Segment Profiles, Actions, and PCA

| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | Occasional Value Diners | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Use targeted mid-week reactivation nudges and low-minimum free-delivery trials to lift monthly order frequency. |
| 2 | High-Frequency Deal Seekers | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Shift from flat discounts to loyalty-tier bundles (Gold) to preserve order frequency while improving unit margin. |
| 0 | Premium Late-Night Spenders | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Prioritise reliable late-night rider coverage and curated high-AOV menus after 10 PM with express delivery SLAs. |

### PCA Explained Variance

| Component | Explained Variance Ratio | Cumulative Variance |
| :--- | ---: | ---: |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- Sum of explained-variance ratios: **1.000000**. Components for >= 95% variance: **3**.

### Cluster Centroids in 2D PCA Space

| Cluster | Business Name | PC1 | PC2 |
| ---: | :--- | ---: | ---: |
| 1 | Occasional Value Diners | -1.5106 | +0.0398 |
| 2 | High-Frequency Deal Seekers | +1.2697 | -1.2700 |
| 0 | Premium Late-Night Spenders | +1.4340 | +2.2305 |

- **PCA limitation**: PCA only captures linear combinations that maximise global variance, so it can compress smaller-variance dimensions like late-night share when projecting to 2D. Principal components also mix behavioural variables into abstract axes that are less directly interpretable for operations teams than unscaled metrics.

## 3. Abnormal-Basket Anomaly Detection

Evaluated on all 11,960 cleaned orders (120 of 120 injected anomalies survived Step 4).

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| (a) Z-score (`|z| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Sensitivity and Deployment Decision

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy the **z-score rule (`|z| > 3` on `order_value_inr`)** for extreme-value basket detection—it achieves F1 = **1.0000** (precision 1.0000, recall 1.0000) versus Isolation Forest's F1 = **0.9750** at `contamination=0.01`—optionally paired with Isolation Forest (`0.01`) for multivariate anomalies. Z-score rules fail under heavy skew or masking where extreme values inflate the mean and standard deviation. Although `order_value_inr` is strongly right-skewed (Part A skewness = **10.58**), the injected baskets (INR 14,000–40,000) lie so far above normal orders that masking does not hide them here.

## 5. Item-Based Collaborative Filtering

- **Matrix sparsity**: **0.9179** over the 3,000 x 80 panel (19,694 ratings; 0.9178 over active users).
- **Neighbour rule**: Mean-centred item-item cosine similarity fitted on 80% training ratings (`seed=42`); top at-most-10 positively similar rated neighbours (ties broken by smaller `restaurant_id`).

| Predictor | Test RMSE |
| :--- | ---: |
| (i) Global-Mean Predictor | 1.1751 |
| (ii) Item-Based Collaborative Filter | 1.0055 |

- **Comparison**: Item-based CF is lower (**1.0055** vs. **1.1751**). Despite **91.8%** sparsity, 80 restaurants across 3,000 users (~246 ratings/restaurant) give dense enough co-rating overlap to learn cuisine clusters.

### Top-5 Recommended Restaurants (Refit on All Ratings; Already-Rated Excluded)

| User ID | Rated Count | Top-5 Recommendations (`restaurant_id`: predicted rating) |
| ---: | ---: | :--- |
| 1 | 7 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 6 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 3 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |
