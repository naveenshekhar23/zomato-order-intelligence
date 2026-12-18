# Zomato Order Intelligence Platform

An end-to-end Machine Learning, RAG and MLOps platform for food delivery analytics.

This project demonstrates how data science and machine learning can be used to improve delivery-time prediction, identify cancellation risks, understand customer behaviour, detect anomalies and automate customer support.

**Project type:** End-to-end ML / MLOps Capstone  
**Data:** Synthetic, reproducibly generated  
**Deployment:** FastAPI  
**Environment:** Python, Google Colab and local execution

---

## 1. Project Overview

Food delivery platforms generate large amounts of operational and customer data. Analysing this data can help businesses make better decisions about delivery operations, customer experience and risk management.

This project develops an integrated intelligence platform covering five major areas:

- Data auditing and preprocessing
- Predictive machine learning
- Customer intelligence and recommendations
- Retrieval-Augmented Generation (RAG) support assistant
- API serving, monitoring, drift detection and responsible AI

All datasets are synthetically generated using a fixed random seed. No real Zomato customer or transaction data is used.

## 2. System Architecture

```mermaid
flowchart TD
    A["Synthetic Data Generation"] --> B["Part A: Data Auditing & Cleaning"]
    B --> C["Part B: Predictive Machine Learning"]
    C --> D["ETA Regression"]
    C --> E["Cancellation Risk Classification"]
    C --> F["PyTorch Neural Challenger"]
    D --> G["Part C: Customer Intelligence"]
    E --> G
    F --> G
    G --> H["Customer Segmentation"]
    G --> I["Anomaly Detection"]
    G --> J["Item-based Recommendations"]
    H --> K["Part D: RAG Support Assistant"]
    I --> K
    J --> K
    K --> L["Document Embeddings & ChromaDB"]
    L --> M["Retrieval, Reranking & Guardrails"]
    M --> N["Part E: FastAPI Serving"]
    N --> O["API Verification"]
    N --> P["Latency Monitoring"]
    N --> Q["Drift Detection & Fairness Audit"]
    N --> R["Release Gates"]
```

The platform is organised into five stages:

```text
              SYNTHETIC DATA GENERATION
                         |
                         v
              DATA CLEANING & AUDITING
                         |
                         v
              MACHINE LEARNING MODELS
               /                   \
              v                     v
       ETA PREDICTION        CANCELLATION RISK
              |                     |
              +----------+----------+
                         |
                         v
              CUSTOMER INTELLIGENCE
             /          |           \
       SEGMENTATION  ANOMALIES   RECOMMENDATIONS
                         |
                         v
              RAG SUPPORT ASSISTANT
             RETRIEVAL + RERANKING
                  + GUARDRAILS
                         |
                         v
                  FASTAPI SERVING
                         |
                         v
             MONITORING & DRIFT AUDIT
```

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data analysis | NumPy, Pandas, SciPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| NLP and embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| RAG | Retrieval, reranking and evaluation |
| API development | FastAPI |
| Monitoring | PSI-based drift detection |
| Deployment | Docker |
| Development | Google Colab, VS Code |

## 4. Project Modules

### Part A — Data Foundation and Auditing

- Synthetic dataset generation
- Duplicate and missing-value handling
- Data quality checks
- Outlier detection
- Train/test splitting
- NumPy-based numerical verification

### Part B — Predictive Machine Learning

**Delivery Time Prediction**
- Regression modelling
- Model comparison
- Feature engineering
- Evaluation using RMSE

**Cancellation Risk Prediction**
- Binary classification
- XGBoost
- Precision-Recall AUC evaluation
- Cost-sensitive threshold optimisation

**Neural Network Challenger**
- PyTorch-based neural network
- Model training and validation
- Comparison against the XGBoost model

### Part C — Customer Intelligence

- Customer segmentation using clustering
- Anomaly detection
- Item-based collaborative filtering
- Personalised item recommendations

### Part D — RAG Support Assistant

- Document indexing and embeddings
- Vector search using ChromaDB
- Hybrid retrieval and cross-encoder reranking
- Ticket triage
- Input and output guardrails
- Retrieval and answer evaluation

### Part E — MLOps and Responsible AI

- FastAPI model serving
- API verification
- Latency benchmarking
- Release gates
- Population Stability Index (PSI) drift monitoring
- Subgroup fairness analysis
- Model governance recommendations

## 5. Model Evaluation Results

The following results were obtained during the project execution.

| Experiment | Result |
|---|---:|
| ETA baseline RMSE | 14.7496 min |
| ETA best model RMSE | 4.9170 min |
| Cancellation XGBoost PR-AUC | 0.3367 |
| Optimised cancellation threshold | 0.56 |
| XGBoost optimised test cost | 5,443.14 |
| Neural network PR-AUC | 0.2557 |
| Collaborative filtering RMSE | 1.0055 |
| Global recommendation baseline RMSE | 1.1751 |

### RAG Evaluation

| Metric | Result |
|---|---:|
| Reranked Hit@3 | 0.875 |
| Mean Reciprocal Rank | 0.844 |
| Mean judge accuracy | 4.44 |
| Guardrail checks passed | 12/12 |

### API and MLOps Evaluation

| Metric | Result |
|---|---:|
| API verification | PASS |
| Requests benchmarked | 50 |
| P50 latency | 25.16 ms |
| P95 latency | 28.71 ms |
| P99 latency | 31.24 ms |
| Default release gate | PASS |
| Strict stress-test gate | FAIL as expected |

### Drift and Fairness Monitoring

The shifted-data simulation detected significant distribution changes in:

- Distance: PSI 10.7167
- Preparation time: PSI 3.8965
- Weather: PSI 1.7027

The city selection-rate ratio was 0.7528, below the 0.80 four-fifths screening reference. This is a signal for further fairness investigation, not proof of discrimination.

## 6. Repository Structure

```text
zomato-order-intelligence/
│
├── app/                  # FastAPI application and assistant
├── data/                 # Synthetic datasets and generator
├── docs/                 # Model cards and documentation
├── experiments/          # Experiment logs
├── guardrails/           # Input and output safety checks
├── mlops/                # Monitoring, drift and release gates
├── models/               # Model configuration and thresholds
├── prompts/              # RAG and triage prompt templates
├── reports/              # Evaluation reports for Parts A-E
├── scripts/              # Executable project pipelines
├── src/                  # Reusable preprocessing modules
├── tests/                # API verification tests
│
├── Dockerfile
├── requirements.txt
├── requirements-colab.txt
└── README.md
```

## 7. Running the Project

### Google Colab

Clone the repository:

```python
!git clone https://github.com/naveenshekhar23/zomato-order-intelligence.git
```

Move into the project directory:

```python
%cd zomato-order-intelligence
```

Install dependencies:

```python
!pip install -r requirements-colab.txt
```

Run the complete pipeline:

```python
!python scripts/run_all.py
```

### Local Environment

Recommended Python version: 3.11 or 3.12.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the complete pipeline:

```bash
python scripts/run_all.py
```

### Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

## 8. Important Limitations

- All datasets are synthetic and do not represent actual Zomato transactions.
- Evaluation metrics are based on generated datasets and project-specific test sets.
- Drift results demonstrate monitoring behaviour under simulated distribution shifts.
- Fairness metrics are diagnostic indicators and require further investigation.
- Model performance should be independently validated on representative real-world data before operational deployment.

## 9. Future Improvements

- Validate models using real-world food delivery datasets.
- Improve cancellation-risk calibration.
- Expand fairness analysis across additional customer and operational subgroups.
- Introduce automated CI/CD workflows.
- Deploy the API to a cloud environment.
- Add real-time monitoring dashboards.

## 10. Author

**Naveen Shekhar**

Machine Learning | Data Science | Music Production

GitHub: [@naveenshekhar23](https://github.com/naveenshekhar23)

---

*Built as an end-to-end Machine Learning and MLOps capstone project.*
