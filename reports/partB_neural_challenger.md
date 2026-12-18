# Part B, Stage 3 — Neural-Network Challenger (PyTorch)

## 1. Architecture and Parameter Count Verification

- **Architecture**: `Input(36) -> Linear(36, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (He/Kaiming normal initialisation).
- **Parameter count by formula**: **4,673**; by `sum(p.numel())`: **4,673** (assertion passed).
- **Loss & optimiser**: `BCEWithLogitsLoss(pos_weight=14.277)`, `Adam(lr=1e-3)`, `CosineAnnealingLR(T_max=60, eta_min=1e-5)`, batch size `256`.

## 2. Training Log (Early Stopping Patience = 8, Cap = 60 Epochs)

- Early stopping triggered after epoch **14**; best validation PR-AUC = **0.2882** at epoch **6**.
- Checkpoint `models/cancel_mlp.pt` (0.024 MB). Reload max logit diff = **0.00e+00** (assertion `< 1e-6` passed).

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| ---: | ---: | ---: | ---: |
| 1 | 1.2940 | 0.1912 | 0.001000 |
| 2 | 1.1380 | 0.2487 | 0.000999 |
| 3 | 1.0865 | 0.2708 | 0.000997 |
| 4 | 1.0535 | 0.2793 | 0.000994 |
| 5 | 1.0260 | 0.2843 | 0.000989 |
| 6 | 1.0030 | 0.2882 | 0.000983 |
| 7 | 0.9872 | 0.2869 | 0.000976 |
| 8 | 0.9654 | 0.2829 | 0.000967 |
| 9 | 0.9471 | 0.2814 | 0.000957 |
| 10 | 0.9399 | 0.2818 | 0.000946 |
| 11 | 0.9348 | 0.2716 | 0.000934 |
| 12 | 0.9153 | 0.2722 | 0.000920 |
| 13 | 0.9030 | 0.2802 | 0.000905 |
| 14 | 0.8934 | 0.2624 | 0.000890 |

## 3. Head-to-Head Test-Set Comparison (Stage 2 Champion vs. Neural Challenger)

| Model | Threshold (Val/OOF Cost-Tuned) | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 2: e) XGBoost (scale_pos_weight) | 0.56 | 0.3367 | 0.6115 | 0.2017 | 5443.14 |
| Stage 3: PyTorch MLP Challenger | 0.63 | 0.2557 | 0.4586 | 0.2000 | 6070.23 |

## 4. Serving Recommendation

Serve the **Stage 2 tabular model (e) XGBoost (scale_pos_weight))** rather than the PyTorch MLP challenger. On the held-out test set, the Stage 2 model achieves a PR-AUC of **0.3367** and an operating cost of **INR 5443.14 per 1,000 orders** (recall 0.6115, precision 0.2017 at threshold 0.56), compared with the MLP's PR-AUC of **0.2557** and cost of **INR 6070.23 per 1,000 orders** (recall 0.4586, precision 0.2000 at threshold 0.63). Beyond lower operating cost, the Stage 2 scikit-learn pipeline is simpler to serve inside FastAPI, avoids PyTorch inference overhead, and provides direct interpretability and fast SHAP explanations for operations reviews.
