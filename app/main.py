"""Part E FastAPI application serving ETA regression, cancellation risk, and support assistant."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.assistant import SupportAssistant
from mlops.monitoring import LatencyTimer, log_prediction, summarize_logs

MODELS_DIR = REPO_ROOT / "models"


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., description="ISO timestamp, e.g. 2026-11-15 20:15:00")
    items: int = Field(..., ge=1, le=50)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., ge=0.1, le=50.0)
    prep_time_min: float = Field(..., ge=1.0, le=180.0)
    rider_load: int = Field(..., ge=0, le=20)
    promo_used: int = Field(0, ge=0, le=1)
    city: str = Field(..., min_length=2)
    weather: str = Field("clear")
    payment_mode: str = Field("upi")


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=1)
    mode: Literal["zero_shot", "few_shot"] = "few_shot"


class SupportAnswerRequest(BaseModel):
    question: str = Field(..., min_length=1)
    method: Literal["bm25", "dense", "hybrid", "reranked"] = "reranked"


class ServiceState:
    def __init__(self) -> None:
        self.eta_model = None
        self.cancel_model = None
        self.cancel_threshold: float = 0.5
        self.assistant: SupportAssistant | None = None

    def ensure_loaded(self) -> None:
        if self.eta_model is None:
            cwd = os.getcwd()
            try:
                os.chdir(REPO_ROOT)
                self.eta_model = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
                self.cancel_model = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
                th_data = json.loads((MODELS_DIR / "cancel_threshold.json").read_text(encoding="utf-8"))
                self.cancel_threshold = float(th_data.get("threshold", th_data.get("optimal_threshold", 0.5)))
                self.assistant = SupportAssistant()
            finally:
                os.chdir(cwd)


state = ServiceState()
app = FastAPI(title="Zomato Order Intelligence Platform API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    state.ensure_loaded()
    return {
        "status": "ok",
        "models_loaded": True,
        "cancel_threshold": state.cancel_threshold,
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest) -> dict[str, Any]:
    state.ensure_loaded()
    with LatencyTimer() as t:
        cwd = os.getcwd()
        try:
            os.chdir(REPO_ROOT)
            df = pd.DataFrame([req.model_dump()])
            pred = float(state.eta_model.predict(df)[0])
        finally:
            os.chdir(cwd)
    pred = max(5.0, round(pred, 2))
    log_prediction("/predict/eta", t.elapsed_ms, 200, {"eta_min": pred, "city": req.city})
    return {"eta_min": pred, "latency_ms": round(t.elapsed_ms, 2)}


@app.post("/predict/cancel")
def predict_cancel(req: OrderRequest) -> dict[str, Any]:
    state.ensure_loaded()
    with LatencyTimer() as t:
        cwd = os.getcwd()
        try:
            os.chdir(REPO_ROOT)
            df = pd.DataFrame([req.model_dump()])
            prob = float(state.cancel_model.predict_proba(df)[0, 1])
        finally:
            os.chdir(cwd)
    flag = bool(prob >= state.cancel_threshold)
    log_prediction(
        "/predict/cancel",
        t.elapsed_ms,
        200,
        {"cancel_prob": round(prob, 4), "cancel_flag": flag},
    )
    return {
        "cancel_prob": round(prob, 4),
        "cancel_flag": flag,
        "threshold_used": state.cancel_threshold,
        "latency_ms": round(t.elapsed_ms, 2),
    }


@app.post("/support/triage")
def support_triage(req: TriageRequest) -> dict[str, Any]:
    state.ensure_loaded()
    assert state.assistant is not None
    with LatencyTimer() as t:
        res = state.assistant.triage(req.text, mode=req.mode)
    log_prediction(
        "/support/triage",
        t.elapsed_ms,
        200,
        {"category": res["category"], "blocked": res["blocked"]},
    )
    res["latency_ms"] = round(t.elapsed_ms, 2)
    return res


@app.post("/support/answer")
def support_answer(req: SupportAnswerRequest) -> dict[str, Any]:
    state.ensure_loaded()
    assert state.assistant is not None
    with LatencyTimer() as t:
        res = state.assistant.answer(req.question, method=req.method)
    log_prediction(
        "/support/answer",
        t.elapsed_ms,
        200,
        {"abstained": res["abstained"], "blocked": res["blocked"], "citations": res["citations"]},
    )
    res["latency_ms"] = round(t.elapsed_ms, 2)
    return res


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return summarize_logs()
