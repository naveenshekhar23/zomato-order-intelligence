# Model Card — Delivery-Time (ETA) Regression Model

## Model Details
- **Artifact**: `models/eta_pipeline.joblib` (scikit-learn `Pipeline` with `FunctionTransformer`, `ColumnTransformer`, and regularized linear regressor).
- **Task**: Predict order delivery time in minutes (`delivery_time_min`) at order placement.
- **Training Data**: `data/train.csv` (`9,568` cleaned orders, stratified chronological/random Part A split, seed `42`).
- **Evaluation Data**: `data/test.csv` (`2,392` held-out orders).

## Performance Summary
- **Held-out Test RMSE**: `4.9170 min`
- **City-level ETA RMSE spread**: `0.848 min` across all cities.

## Intended Use & Limitations
- **Intended Use**: Real-time checkout ETA display and kitchen/rider dispatch planning via `/predict/eta`.
- **Out-of-Scope Use**: Not validated for non-food courier deliveries or extreme unmodeled city-wide disruptions.
- **Monitoring**: Track feature PSI (`distance_km`, `prep_time_min`, `weather`, `rider_load`) via `mlops/drift.py` and retrain when PSI > `0.25` or rolling RMSE exceeds `6.0 min`.
