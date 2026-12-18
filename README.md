# Zomato Order Intelligence Platform

End-to-end, reproducible ML and LLM support-assistant system covering **Part A** (data foundation and statistical audit), **Part B** (ETA regression, cost-sensitive cancellation classification, and PyTorch neural challenger), **Part C** (customer segmentation, anomaly detection, and item-based collaborative filtering), **Part D** (ticket triage, hybrid + cross-encoder RAG, guardrails, and evaluation), and **Part E** (FastAPI serving, release gates, monitoring, PSI drift detection, and responsible-AI documentation).

All data is synthetic and generated deterministically by `data/generate_data.py`.

## Repository Structure

- `data/` — untouched `generate_data.py`, 8 generated datasets, Part A splits (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`), and `oos_questions.json`
- `src/` — reusable cleaning (`cleaning.py`) and leak-free feature engineering (`features.py`)
- `scripts/` — runnable scripts for Parts A–E plus one-command `run_all.py`
- `models/` — saved pipelines (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`), each under 25 MB
- `prompts/` — prompt templates for zero-shot triage, few-shot triage, grounded RAG answering, and judge rubric
- `guardrails/` — `input_guard.py` (prompt-injection blocking, PII redaction, length limits) and `output_guard.py` (ungrounded URL removal, PII redaction, unsupported promise blocking)
- `app/` — `assistant.py` (Part D support assistant) and `main.py` (Part E FastAPI app)
- `mlops/` — `pipeline_gates.py`, `monitoring.py`, `drift.py`
- `tests/` — `api_checks.py`
- `reports/` — Markdown reports for Parts A through E
- `docs/` — model cards (`model_card_eta.md`, `model_card_cancel_risk.md`), `decisions.md`, and `verification_log.md`
- `experiments/` — `experiment_log.csv`

## Running on Google Colab

Google Colab already pre-installs `numpy`, `pandas`, `scipy`, `scikit-learn`, and `torch`. Use `requirements-colab.txt` so you only install the missing packages without breaking Colab's pre-installed stack. Every script automatically resolves the repository root and Python path, so no `PYTHONPATH=.` or `%cd` boilerplate is required.

**Cell 1 — Unzip (or clone) and install Colab dependencies:**
```python
!unzip -q -o zomato-order-intelligence.zip
!pip install -q -r zomato-order-intelligence/requirements-colab.txt
```

**Cell 2 — Run the entire project end to end (Parts A through E):**
```python
!python zomato-order-intelligence/scripts/run_all.py
```

To inspect any generated report inside Colab:
```python
!cat zomato-order-intelligence/reports/partE_mlops_and_fairness.md
```

## Local Reproduction (Linux / macOS / Windows)

Use Python 3.11 or 3.12 with the pinned `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py
```

To start the API server locally:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Models & Fallback Notes

- **Embeddings (Part D)**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local CPU) stored in persistent local ChromaDB (`chroma_store/`).
- **Cross-Encoder Re-ranker (Part D)**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU).
- **LLM Backend (Part D/E)**: Defaults to the rubric-approved deterministic CPU stub (`USE_LOCAL_LLM=0`) for fast, reproducible execution on CPU-only machines and Google Colab. Set `USE_LOCAL_LLM=1` to run `Qwen/Qwen2.5-0.5B-Instruct` locally via Hugging Face `transformers`.
- **Docker (Part E)**: `Dockerfile` is provided for containerized Uvicorn serving (`python:3.11-slim` with `libgomp1`).
