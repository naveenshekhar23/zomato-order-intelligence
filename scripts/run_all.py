"""End-to-end runner for Parts A through E (Google Colab & local friendly).
Run from anywhere: python scripts/run_all.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STEPS = [
    ("Data Generator", ["data/generate_data.py"]),
    ("Part A — Data Cleaning & Audit", ["scripts/partA_clean_and_audit.py"]),
    ("Part B Stage 1 — ETA Regression", ["scripts/partB_eta.py"]),
    ("Part B Stage 2 — Cancellation Risk", ["scripts/partB_cancel.py"]),
    ("Part B Stage 3 — PyTorch Neural Challenger", ["scripts/partB_neural.py"]),
    ("Part C — Customer Intelligence", ["scripts/partC_customer_intelligence.py"]),
    ("Part D — Build ChromaDB Index", ["scripts/partD_build_index.py"]),
    ("Part D — Support Assistant Evaluation", ["scripts/partD_support_assistant.py"]),
    ("Part E — API, Gates, Drift & Responsible AI", ["scripts/partE_verify_and_audit.py"]),
]


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.setdefault("USE_LOCAL_LLM", "0")

    t_total = time.perf_counter()
    for label, args in STEPS:
        print(f"\n=== {label} ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, *args], cwd=str(REPO_ROOT), env=env)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"FAILED: {label} (exit code {proc.returncode}) after {elapsed:.1f}s", flush=True)
            sys.exit(proc.returncode)
        print(f"OK: {label} ({elapsed:.1f}s)", flush=True)

    print(f"\nALL PARTS COMPLETE in {time.perf_counter() - t_total:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
