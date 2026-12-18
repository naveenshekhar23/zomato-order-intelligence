"""Shared feature engineering, preprocessing pipelines, and validation split helpers."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak",
    "hour_sin",
    "hour_cos",
    "restaurant_order_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_RESTAURANTS_CACHE: Optional[pd.DataFrame] = None


def _load_restaurants(path: str = "data/restaurants.csv") -> pd.DataFrame:
    global _RESTAURANTS_CACHE
    if _RESTAURANTS_CACHE is None:
        _RESTAURANTS_CACHE = pd.read_csv(path)
    return _RESTAURANTS_CACHE


def build_features(df: pd.DataFrame, freq_counts: Dict[int, int]) -> pd.DataFrame:
    """Create leak-free order-time features; embedded as step 1 of saved pipelines."""
    out = df.copy()

    rest = _load_restaurants()
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    missing_rest_cols = [c for c in rest_cols if c not in out.columns]
    if missing_rest_cols:
        out = out.merge(
            rest[["restaurant_id"] + missing_rest_cols],
            on="restaurant_id",
            how="left",
        )

    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour.astype(float)
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)

    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)

    out["restaurant_order_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0.0).astype(float)
    )

    weather_series = out["weather"]
    is_rain = np.where(
        weather_series.isna(),
        np.nan,
        weather_series.isin(["rain", "heavy_rain"]).astype(float),
    )
    out["dist_x_rain"] = out["distance_km"].astype(float) * is_rain

    dist = out["distance_km"].astype(float)
    band = pd.Series(np.nan, index=out.index, dtype=object)
    band.loc[dist.notna() & (dist <= 3.0)] = "short"
    band.loc[dist.notna() & (dist > 3.0) & (dist <= 7.0)] = "medium"
    band.loc[dist.notna() & (dist > 7.0)] = "long"
    out["distance_band"] = band

    return out[MODEL_FEATURES]


def compute_freq_counts(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute restaurant_id frequency dictionary strictly from the training set."""
    return {int(k): int(v) for k, v in train_df["restaurant_id"].value_counts().to_dict().items()}


def get_eta_val_split(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single 80/20 random split of train.csv reused across all Stage 1 validation checks."""
    tr, va = train_test_split(train_df, test_size=0.2, random_state=42)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def make_preprocessor(linear_family: bool = False) -> ColumnTransformer:
    """Build ColumnTransformer with training-only imputation, scaling, and OHE."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe_kwargs = {"handle_unknown": "ignore", "sparse_output": False}
    if linear_family:
        ohe_kwargs["drop"] = "first"
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(**ohe_kwargs)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_model_pipeline(
    estimator,
    freq_counts: Dict[int, int],
    linear_family: bool = False,
) -> Pipeline:
    """Assemble full pipeline starting with FunctionTransformer(build_features)."""
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("prep", make_preprocessor(linear_family=linear_family)),
            ("model", estimator),
        ]
    )
