# Evaluation results

Auto-filled by the scripts in `backend/scripts/`. Newest sections are at the bottom.

## ML model: TF-IDF + Logistic Regression (test split) (2026-12-20 05:40 UTC)

| Precision (fraud) | Recall (fraud) | F1 (fraud) | ROC-AUC |
|---|---|---|---|
| 0.8281 | 0.9191 | 0.8712 | 0.9914 |

Confusion matrix at threshold 0.5: TN=3370, FP=33, FN=14, TP=159. Test rows: 3576 (173 fraud). Model size: 1.0 MB.

## RAG retrieval: recall@3 (2026-12-20 05:57 UTC)

| Queries | recall@3 | MRR | Mean top-1 similarity | min_similarity |
|---|---|---|---|---|
| 50 | 0.960 | 0.800 | 0.750 | 0.55 |

Knowledge base chunks by source: {'dataset': 3294, 'curated': 50}. Misses: 2.

Retrieval tuning history (same 50 queries, full KB of 50 curated + 3,294 dataset chunks):

| Retriever version | recall@3 |
|---|---|
| Plain top-3 over all chunks | 0.54 |
| + BGE query instruction prefix | 0.70 |
| + separate pattern / example groups (1 example slot) | 0.96 |

Similarity of the best-matching curated pattern (min_similarity is 0.55):

| Input | p10 | median | p90 | share >= 0.55 |
|---|---|---|---|---|
| 50 scam eval queries | 0.661 | 0.754 | 0.806 | 1.00 |
| 100 legit test-split posts | 0.590 | 0.621 | 0.694 | 0.98 |
| 3 off-topic texts | 0.415 | 0.481 | 0.487 | 0.00 |

## ML model: calibrated TF-IDF + Logistic Regression (70/15/15 split) (2026-12-20 08:55 UTC)

Split 70/15/15 (train/validation/test, stratified, seed 42). Probabilities are calibrated with a sigmoid on validation; routing thresholds are chosen on validation; the test split is used only for the numbers below.

**Test split, threshold 0.5:**

| Precision (fraud) | Recall (fraud) | F1 (fraud) | ROC-AUC | Brier |
|---|---|---|---|---|
| 0.9052 | 0.8077 | 0.8537 | 0.9897 | 0.0105 |

Confusion matrix: TN=2541, FP=11, FN=25, TP=105. Test rows: 2682 (130 fraud). Validation Brier score 0.0214 before calibration, 0.0078 after.

**Routing thresholds (chosen on validation):** fast_scam_ml_alone = 0.5717 (precision >= 0.95), fast_safe_ml_max = 0.0078 (scam-recall loss <= 0.02), fast_scam_ml_with_hard_rule = 0.5 (config default (too few validation cases)).

ML-only routing (rules and retrieval not included):

| Split | fast_scam precision | fast_scam share | fast_safe scam-recall loss | fast_safe share | uncertain share |
|---|---|---|---|---|---|
| validation (tuning) | 0.9554 | 0.0418 | 0.0154 | 0.8397 | 0.1186 |
| test (report) | 0.9292 | 0.0421 | 0.0231 | 0.8229 | 0.135 |

Model version afb2cc9bb9da, 1.0 MB.

## RAG retrieval: recall@3 (2026-12-20 10:02 UTC)

| Queries | recall@3 | MRR | Mean top-1 similarity | min_similarity |
|---|---|---|---|---|
| 50 | 0.960 | 0.810 | 0.749 | 0.55 |

Knowledge base chunks by source: {'dataset': 2885, 'curated': 50}. Misses: 2.

## Pipeline comparison (no LLM) (2026-12-20 10:09 UTC)

Mode: **no LLM (uncertain cases get the ML fallback verdict)**. Thresholds: fast_scam_ml_alone=0.5717, fast_safe_ml_max=0.0078, rag_min_similarity=0.55.

**Short messages (data/eval/ml_smoke.jsonl)** (40 messages, 20 scams):

| System | Precision | Recall | F1 |
|---|---|---|---|
| Rules only | 1.0 | 1.0 | 1.0 |
| ML only (score >= 0.5) | 1.0 | 0.05 | 0.095 |
| Pipeline: flagged (SCAM or SUSPICIOUS) | 0.526 | 1.0 | 0.69 |
| Pipeline: SCAM only | 1.0 | 0.05 | 0.095 |

Routing: fast_scam 2.5%, fast_safe 0.0%, LLM path 97.5% (LLM answered 0, ML fallback 39). Time: 4.1 s.

**Kaggle test split** (2682 messages, 130 scams):

| System | Precision | Recall | F1 |
|---|---|---|---|
| Rules only | 0.0 | 0.0 | 0.0 |
| ML only (score >= 0.5) | 0.905 | 0.808 | 0.854 |
| Pipeline: flagged (SCAM or SUSPICIOUS) | 0.267 | 0.977 | 0.42 |
| Pipeline: SCAM only | 0.929 | 0.808 | 0.864 |

Routing: fast_scam 4.2%, fast_safe 0.0%, LLM path 95.8% (LLM answered 0, ML fallback 2569). Time: 1259.8 s.
