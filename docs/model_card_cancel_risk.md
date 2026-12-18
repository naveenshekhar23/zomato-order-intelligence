# Model Card — Cancellation-Risk Classifier

## Model Details
- **Artifact**: `models/cancel_pipeline.joblib` + cost-optimized decision threshold `models/cancel_threshold.json` (`threshold = 0.56`).
- **Challenger**: PyTorch MLP (`models/cancel_mlp.pt`) evaluated on the identical Part A test split.
- **Task**: Predict probability that an order is cancelled before delivery (`cancelled = 1`, rare positive class ~`6.5%`).

## Performance & Business Threshold
- **Held-out Test PR-AUC**: `0.3367`
- **Operating Threshold**: `0.56` chosen to minimize expected business cost (false negatives cost significantly more than proactive outreach false positives).

## Fairness & Responsible AI
- **City Selection-Rate Ratio (min/max)**: `0.7528`
- **City TPR Gap**: `0.1442`
- **Safeguards**: Model outputs trigger supportive interventions (proactive ETA updates, priority rider matching) and are never used to auto-cancel or penalize customers.
