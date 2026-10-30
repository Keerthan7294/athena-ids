# Agentic IDS: 5-Agent Network Intrusion Detection & Forensic Triage System

A high-performance, containerized multi-agent intrusion detection and explainable forensic triage web console. Evaluates raw network flow telemetry (e.g. CIC-IDS2017, UNSW-NB15, or custom CSV captures) through a 5-agent pipeline, providing real-time forensic insights and alert volume compression.

---

## Architecture Overview

```
                      Raw Flow Ingestion / CSV Capture
                                    │
                                    ▼
                      Network Data Preprocessing
                      (NaN / Inf Imputation, IQR, Scaling)
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
          Agent 1: Signature               Agent 2: Anomaly
          (Random Forest / LightGBM)       (Isolation Forest)
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
                          Agent 3: Behavioral
                 (Causal Sliding-Window State Machine)
                                    │
                                    ▼
                         Evidence Correlation Batch
                                    │
                                    ▼
                         Agent 4: Investigation
                 (MITRE ATT&CK RAG + Episodic Memory)
                                    │
                                    ▼
                       Agent 5: Meta-Classification
                    (Calibrated Stacking Meta-Ensemble)
                                    │
                                    ▼
                   Forensic Triage & Incident Report
```

---

## Key Features

- **5-Agent Collaborative Pipeline:**
  - **A1:** Multi-class attack signature classification.
  - **A2:** Unsupervised outlier and zero-day anomaly detection.
  - **A3:** Temporal event clustering and causal sliding-window tracking.
  - **A4:** Vector similarity retrieval over MITRE ATT&CK techniques and incident memory.
  - **A5:** Stacking meta-classifier producing calibrated probabilities and actionable containment playbooks.
- **Minimal, Utilitarian Web Dashboard:** Dark slate theme (`#0f172a`), drag-and-drop CSV ingestion, 4 plain-English KPI cards, interactive HTML/CSS confusion matrix, per-class breakdown, and collapsible forensic triage reports.
- **High Alert Compression:** Reduces raw alerts by >80% to eliminate analyst alert fatigue.
- **100% Offline / Local Execution:** Runs with zero external cloud dependencies or API keys required.

---

## Quickstart (Local Execution)

### 1. Prerequisites
- Python 3.10+ (Python 3.11 recommended)
- Git

### 2. Installation
```bash
git clone https://github.com/<YOUR_USERNAME>/agentic_ids.git
cd agentic_ids
pip install -r requirements.txt
```

### 3. Launch Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser at **[http://localhost:8000](http://localhost:8000)**.

---

## Running with Docker

### Using Docker Compose
```bash
docker-compose up --build -d
```
The application will be live at `http://localhost:8000`.

### Using Docker CLI
```bash
docker build -t agentic-ids .
docker run -p 8000:8000 agentic-ids
```

---

## Deploying Online (Dynamic Cloud Hosting)

Because this application runs an active Python FastAPI backend with machine learning models, choose one of the following dynamic hosting options:

### Option A: Render (Free Web Service)
1. Fork or push this repository to GitHub.
2. Sign in to [Render](https://render.com) and click **New + > Web Service**.
3. Connect your GitHub repository.
4. Set:
   - **Environment:** Docker
   - **Plan:** Free
5. Render automatically builds the `Dockerfile` and deploys your live dynamic URL (e.g., `https://agentic-ids.onrender.com`).

### Option B: Railway
1. Sign in to [Railway](https://railway.app).
2. Click **New Project > Deploy from GitHub repo**.
3. Select this repository. Railway detects the `Dockerfile` and deploys automatically.

### Option C: Hugging Face Spaces (Docker Space)
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space).
2. Select **Docker** as the Space SDK.
3. Push this repository to the Space remote. Hugging Face builds and hosts the dynamic dashboard.

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check & pipeline model readiness |
| `GET` | `/api/v1/sample-datasets` | List pre-packaged benchmark datasets |
| `POST` | `/api/v1/benchmark/upload` | Upload flow capture (CSV, Parquet, PKL) |
| `POST` | `/api/v1/benchmark/execute` | Launch asynchronous 5-agent evaluation |
| `GET` | `/api/v1/benchmark/status/{task_id}` | Poll evaluation progress (0-100%) |
| `GET` | `/api/v1/benchmark/results/{task_id}` | Retrieve full evaluation metrics & reports |

---

## Testing

Run the automated evaluation test suite:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
