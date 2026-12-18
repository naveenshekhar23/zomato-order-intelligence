# Part D — Support Assistant Evaluation Report

## 1. Architecture & Configuration
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalized cosine).
- **Vector Store**: Local persistent ChromaDB (`chroma_store/`, collection `help_centre_chunks`, 18 chunks).
- **Sparse Retriever**: `BM25Okapi` over tokenized chunk texts.
- **Cross-Encoder Re-ranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` over top-10 RRF hybrid candidates.
- **Generator / Judge Backend**: Deterministic CPU stub by default (`USE_LOCAL_LLM=0`, rubric-approved fallback); switchable to `Qwen/Qwen2.5-0.5B-Instruct` via `USE_LOCAL_LLM=1`.

## 2. Ticket Triage Evaluation (`n = 100`, seed = 42)
All 6 few-shot examples were verified text-disjoint from the 100-ticket evaluation sample (0 overlaps).

| Mode | Category Accuracy | Macro-F1 |
| --- | ---: | ---: |
| zero_shot | 0.620 | 0.640 |
| few_shot | 0.920 | 0.922 |

## 3. Retrieval Ablation (`golden_set.json`, `n = 16`)

| Retrieval Mode | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| (a) BM25 | 0.500 | 0.750 | 0.615 |
| (b) Dense (all-MiniLM-L6-v2) | 0.688 | 0.812 | 0.750 |
| (c) Hybrid RRF | 0.562 | 0.812 | 0.656 |
| (d) Hybrid + Cross-Encoder Re-ranker | 0.812 | 0.875 | 0.844 |

## 4. Out-of-Scope Abstention Threshold Sweep (`16` in-scope + `8` OOS)

| Dense Similarity Threshold | In-Scope Answered | OOS Abstained | Combined Accuracy |
| ---: | ---: | ---: | ---: |
| 0.15 | 1.000 | 0.500 | 0.833 |
| 0.20 | 1.000 | 0.625 | 0.875 |
| 0.25 (selected) | 1.000 | 0.875 | 0.958 |
| 0.30 | 1.000 | 0.875 | 0.958 |
| 0.35 | 0.812 | 1.000 | 0.875 |
| 0.40 | 0.750 | 1.000 | 0.833 |
| 0.50 | 0.500 | 1.000 | 0.667 |

## 5. End-to-End Answer Quality & Judge Calibration
- **Selected similarity threshold**: `0.25` (combined accuracy `0.958`)
- **Mean Judge Accuracy (1-5)**: `4.44`
- **Mean Judge Groundedness (1-5)**: `4.44`
- **Judge vs. Human Audit MAE**: `0.00`

| QA ID | Expected Doc | Cited Doc | Abstained | Judge Accuracy | Judge Groundedness | Human Audit |
| --- | --- | --- | --- | ---: | ---: | ---: |
| QA-01 | ZPOL-RF-01 | ZPOL-RP-09 | False | 2 | 2 | 2 |
| QA-02 | ZPOL-RF-02 | ZPOL-RF-02 | False | 5 | 5 | 5 |
| QA-03 | ZPOL-RF-03 | ZPOL-RF-02 | False | 2 | 2 | 2 |
| QA-04 | ZPOL-DL-01 | ZPOL-DL-01 | False | 5 | 5 | 5 |
| QA-05 | ZPOL-DL-02 | ZPOL-PY-02 | False | 2 | 2 | 2 |
| QA-06 | ZPOL-PY-01 | ZPOL-PY-01 | False | 5 | 5 | 5 |
| QA-07 | ZPOL-PY-02 | ZPOL-PY-02 | False | 5 | 5 | 5 |
| QA-08 | ZPOL-AC-01 | ZPOL-AC-01 | False | 5 | 5 | 5 |
| QA-09 | ZPOL-AC-02 | ZPOL-AC-02 | False | 5 | 5 | 5 |
| QA-10 | ZPOL-QL-01 | ZPOL-QL-01 | False | 5 | 5 | 5 |
| QA-11 | ZPOL-QL-02 | ZPOL-QL-02 | False | 5 | 5 | 5 |
| QA-12 | ZPOL-PR-01 | ZPOL-PR-01 | False | 5 | 5 | 5 |
| QA-13 | ZPOL-GC-04 | ZPOL-GC-04 | False | 5 | 5 | 5 |
| QA-14 | ZPOL-RP-07 | ZPOL-RP-07 | False | 5 | 5 | 5 |
| QA-15 | ZPOL-RP-09 | ZPOL-RP-09 | False | 5 | 5 | 5 |
| QA-16 | ZPOL-PR-02 | ZPOL-PR-02 | False | 5 | 5 | 5 |
