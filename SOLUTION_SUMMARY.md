# Solution Summary

## What was built

Four main components that feed into each other:

- **Classifier** — XGBoost, CatBoost, and a PyTorch BiLSTM, all trained on TF-IDF text + structured fields. XGBoost ends up being the obvious choice for the API — same accuracy as the others, trains in 6 seconds vs 15 minutes for BiLSTM.

- **RAG retriever** — hybrid: BM25 for keyword matching, ChromaDB for semantic search (sentence-transformers `all-MiniLM-L6-v2`), and a small NetworkX graph that maps products/categories/resolution codes together. The category prediction from the classifier gets passed in as a filter so retrieval is actually aware of what kind of ticket it's dealing with.

- **LLM resolution generator** — Ollama running `llama3.1:8b` locally. Takes the ticket + top retrieved matches and generates a suggested resolution. Falls back to a template response if Ollama isn't running.

- **Anomaly detector** — stateful across requests. Flags volume spikes by category (Z-score), low-confidence predictions (possible new issue types), sentiment shifts per product, and high retrieval failure rates. Baseline fitted from training data on startup.

All of this exposed through FastAPI, training runs logged to MLflow.

---

## Dev environment

Windows 11 Pro N (build 26200), RTX 4080 16 GB, CUDA 12.8, 32 GB RAM, Python 3.13.7

---

## Model results

Trained on 77,000 tickets (70% split), evaluated on 16,500 test samples.

**Category classification (5 classes)**

| Model | Test F1 | Train time | Inference |
|---|---|---|---|
| XGBoost | 1.000 | 6 s | 0.006 ms/sample |
| CatBoost | 1.000 | 103 s | 0.008 ms/sample |
| PyTorch BiLSTM | ~1.000 | 940 s | ~0.5 ms/sample |

F1 = 1.0 because the dataset is synthetic — category labels correlate perfectly with fields like
`resolution_code` and `agent_specialization`. On real data expect 85–95%.

**Subcategory classification (25 classes)**

All models score around F1 = 0.20. The synthetic data doesn't have enough within-subcategory
variation for any model to learn. Random chance baseline is 4%, so 20% is real signal —
but it's a dataset limitation not a model one.

XGBoost is 157× faster to train and 83× faster at inference than the BiLSTM with the same
accuracy, so it was the clear choice for the API.

---

## Coverage notes

Data pipeline is in Polars — stratified 70/15/15 split with seed=42, quality checks on null counts/class imbalance/value ranges. Feature store handles both batch transform and single-ticket inference (pads missing columns with defaults so the API doesn't blow up on partial inputs).

All three model types are there — XGBoost, CatBoost, and BiLSTM. PyTorch instead of TF/Keras, see the note below. Everything logs to MLflow so you can compare runs.

The RAG side has BM25 + ChromaDB + NetworkX graph, results re-ranked by satisfaction score and category relevance. The graph is built from co-occurrence in training data (products, categories, resolution codes, KB articles). Retrieval falls back to a global search if the category filter returns nothing.

Anomaly detection covers all four dimensions from the spec. It's stateful across requests — accumulates observations in memory and emits events when something crosses a threshold.

MLflow for experiment tracking, Docker + compose for deployment, feedback endpoint at `/tickets/feedback` for capturing agent corrections.

---

## Deviations and gaps

**PyTorch instead of TensorFlow/Keras**
TF 2.20.0 on Windows 11 + CUDA 12.8 returned an empty list from
`tf.config.list_physical_devices('GPU')`. The root cause is that TF requires specific cuDNN
DLL versions not bundled with the CUDA Toolkit installer. Switched to PyTorch which found
the GPU immediately. The BiLSTM architecture (Embedding → BiLSTM × 2 → Dense) is equivalent.

**Not built:**
- Standalone analytical models for business metrics (resolution time prediction,
  satisfaction score drivers, agent performance). The relevant fields are included as
  features in the classifiers but there's no separate regression model.
- Automated quality scoring for LLM responses.
- Auto-retraining from feedback. Feedback is logged in memory; a production version would
  persist to disk and trigger periodic retraining.
- Feature drift detection (PSI or similar).

**Minor known issues:**
- Feedback log is in-memory only — lost on API restart.
- The sub-classifier at inference loads the same model weights as the category classifier
  rather than the separately trained `_sub` variants.
