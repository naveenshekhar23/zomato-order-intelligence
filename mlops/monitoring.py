"""Lightweight JSONL request/prediction logging and latency percentile reporting."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"
LOG_FILE = LOG_DIR / "predictions.jsonl"


def log_prediction(
    endpoint: str,
    latency_ms: float,
    status_code: int,
    payload_summary: dict[str, Any] | None = None,
    log_path: Path = LOG_FILE,
) -> None:
    """Append a single structured prediction event as one JSONL line."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(float(latency_ms), 3),
        "status_code": int(status_code),
        "summary": payload_summary or {},
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def summarize_logs(log_path: Path = LOG_FILE) -> dict[str, Any]:
    """Compute request counts, error rate, and latency P50/P95/P99 from JSONL logs."""
    if not log_path.exists():
        return {
            "total_requests": 0,
            "error_rate": 0.0,
            "latency_ms_p50": 0.0,
            "latency_ms_p95": 0.0,
            "latency_ms_p99": 0.0,
            "by_endpoint": {},
        }

    records = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not records:
        return {
            "total_requests": 0,
            "error_rate": 0.0,
            "latency_ms_p50": 0.0,
            "latency_ms_p95": 0.0,
            "latency_ms_p99": 0.0,
            "by_endpoint": {},
        }

    lats = np.array([float(r.get("latency_ms", 0.0)) for r in records], dtype=float)
    errors = sum(1 for r in records if int(r.get("status_code", 200)) >= 400)
    by_ep: dict[str, int] = {}
    for r in records:
        ep = str(r.get("endpoint", "unknown"))
        by_ep[ep] = by_ep.get(ep, 0) + 1

    return {
        "total_requests": len(records),
        "error_rate": round(errors / len(records), 4),
        "latency_ms_p50": round(float(np.percentile(lats, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(lats, 95)), 2),
        "latency_ms_p99": round(float(np.percentile(lats, 99)), 2),
        "by_endpoint": by_ep,
    }


class LatencyTimer:
    """Context manager measuring wall-clock duration in milliseconds."""

    def __init__(self) -> None:
        self.start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "LatencyTimer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0
