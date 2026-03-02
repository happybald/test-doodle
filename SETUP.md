# Setup Guide

## How it works

```
support_tickets.json
        │
        ▼
   Data pipeline          70/15/15 stratified split, TF-IDF + numerical features
        │
   ┌────┴────────────────────────┐
   ▼            ▼                ▼
XGBoost     CatBoost      PyTorch BiLSTM      all logged to MLflow
   └────────────┴────────────────┘
                │  best model selected at startup
                ▼
         Hybrid retriever          BM25 + ChromaDB (sentence-transformers) + NetworkX graph
                │
          Ollama LLM               llama3.1:8b, local, GPU — generates resolution suggestion
                │
         Anomaly detector          volume spikes, novel issues, sentiment shifts, retrieval failures
                │
           FastAPI REST            /tickets/process, /solutions/search, /anomalies/*
```

**Note on deep learning:** The README mentions TensorFlow/Keras. This uses PyTorch instead —
TF 2.x doesn't find the GPU on Windows without manually installing specific cuDNN DLLs that
aren't included in the CUDA Toolkit. PyTorch just works. The BiLSTM architecture is identical.

---

## Stack

| | |
|---|---|
| API | FastAPI 0.133.1 + Uvicorn 0.41.0 |
| Classical ML | XGBoost 3.2.0, CatBoost 1.2.10 |
| Deep learning | PyTorch ≥ 2.4.0 (BiLSTM) |
| Embeddings | sentence-transformers 5.2.3 (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB 1.5.1 |
| Graph | NetworkX 3.6.1 |
| LLM | Ollama `llama3.1:8b` (client 0.6.1) |
| Experiment tracking | MLflow 3.10.0 |
| Data processing | Polars 1.38.1 |
| Package manager | uv |

---

## Tested on

| | |
|---|---|
| OS | Windows 11 Pro N (build 26200) |
| GPU | NVIDIA RTX 4080 16 GB |
| CUDA | 12.8 (driver 591.74) |
| RAM | 32 GB |
| Python | 3.13.7 |

Minimum: Python 3.11+, 16 GB RAM. GPU is optional but training is much slower on CPU.

---

## Local setup

### 1. Install dependencies

```bash
pip install uv
uv pip install -e .
```

GPU (CUDA 12.x):
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --reinstall
```

GPU (CUDA 11.8):
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu118 --reinstall
```

Verify:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. Configure

```bash
copy .env.example .env
```

Defaults work out of the box for local dev.

### 3. Ollama

Download from https://ollama.com, install, then:

```bash
ollama serve
ollama pull llama3.1:8b
```

### 4. Dataset

Drop `support_tickets.json` into the project root (same folder as `pyproject.toml`).

### 5. Ingest

```bash
python scripts/ingest.py
```

Runs the ETL, builds the feature store, embeds ~93k tickets into ChromaDB,
builds the knowledge graph, and fits the anomaly detector baseline.
Takes about 5–10 minutes on GPU (embedding is the bottleneck). Safe to re-run — ChromaDB upserts are idempotent.

### 6. Train

```bash
python scripts/train.py
```

Trains XGBoost, CatBoost, and BiLSTM. Each run is logged to MLflow.

```bash
# Individual models
python scripts/train.py --model xgboost
python scripts/train.py --model catboost
python scripts/train.py --model deep_learning
```

View results:
```bash
mlflow ui --backend-store-uri ./mlruns
# http://localhost:5000
```

Rough runtimes on RTX 4080: XGBoost ~6s, CatBoost ~100s, BiLSTM ~15min.

### 7. Evaluate

```bash
python scripts/evaluate.py
```

Saves per-class metrics to `reports/evaluation_report.json`.

### 8. Start the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI: http://localhost:8000/docs

---

## Docker

```bash
copy .env.example .env
docker compose up --build
```

On first run, pull the model:
```bash
docker exec -it doodle-ollama-1 ollama pull llama3.1:8b
```

Services:

| | |
|---|---|
| API + Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Ollama | http://localhost:11434 |

The trained models and ChromaDB are mounted from your local `./models` and `./chroma_db`
directories, so you don't need to retrain inside the container.

GPU in Docker on Windows requires NVIDIA Container Toolkit installed in WSL2.

---

## API

### Process a ticket

```http
POST /tickets/process
Content-Type: application/json

{
  "subject": "Database sync failing with timeout",
  "description": "Getting ERROR_TIMEOUT_429 when syncing large datasets. Started after the recent update.",
  "product": "DataSync Pro",
  "priority": "high",
  "severity": "P2",
  "customer_tier": "enterprise",
  "error_logs": "ERROR_TIMEOUT_429: Connection timeout after 30s",
  "customer_sentiment": "frustrated"
}
```

Returns: classification (category + confidence), retrieved similar tickets,
LLM-generated resolution suggestion, and any anomaly events.

### Search solutions

```http
GET /solutions/search?query=database+timeout&category=Technical+Issue&n=5
```

### Feedback

```http
POST /tickets/feedback

{
  "ticket_id": "TK-A1B2C3D4",
  "resolution_helpful": true,
  "satisfaction_score": 4,
  "agent_correction": null
}
```

### Anomaly monitoring

```http
GET /anomalies/summary
GET /anomalies/events?severity=high&limit=10
GET /health
```

---

## Reproducing results

```bash
# seed=42 is the default — same splits and weights every run
python scripts/ingest.py
python scripts/train.py
python scripts/evaluate.py
```

---

## Tests

```bash
uv pip install -e ".[dev]"
pytest tests/ -v
```
