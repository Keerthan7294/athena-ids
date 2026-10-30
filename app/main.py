"""
FastAPI Application: 5-Agent Intrusion Detection & Forensic Triage System.

Provides high-throughput REST API endpoints and serves the responsive SOC Cyber Dashboard.
"""
from __future__ import annotations

import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure root paths are in sys.path
BASE_DIR = Path(__file__).resolve().parents[1]
AGENTIC_IDS_DIR = BASE_DIR / "agentic_ids"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(AGENTIC_IDS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTIC_IDS_DIR))

from app.services.data_service import data_service
from app.services.pipeline_service import pipeline_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s")
logger = logging.getLogger("ids.api")

app = FastAPI(
    title="Agentic IDS - 5-Agent Cyber Threat Triage Platform",
    description="Containerized, local multi-agent intrusion detection and explainable forensic triage web application.",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class ExecuteBenchmarkRequest(BaseModel):
    file_id: str = Field(..., description="ID of uploaded dataset or sample dataset key")
    label_column: Optional[str] = Field(None, description="Target label column (auto-detected if None)")
    tau_signature: float = Field(0.65, ge=0.0, le=1.0, description="Agent 1 Signature detection threshold")
    tau_anomaly: float = Field(0.60, ge=0.0, le=1.0, description="Agent 2 Anomaly detection threshold")
    window_seconds: float = Field(60.0, ge=5.0, le=3600.0, description="Agent 3 Sliding temporal window in seconds")
    enable_llm_explanations: bool = Field(True, description="Enable structured explainable triage incident reports")
    max_rows: Optional[int] = Field(15000, description="Row limit for evaluation responsiveness (0 for full)")


@app.on_event("startup")
async def startup_event() -> None:
    """Pre-generate built-in sample datasets on startup for immediate 1-click testing."""
    logger.info("Initializing Agentic IDS backend services...")
    try:
        samples = data_service.ensure_sample_datasets()
        logger.info("Sample datasets initialized: %s", list(samples.keys()))
    except Exception as exc:
        logger.warning("Failed to initialize sample datasets: %s", exc)


# -----------------------------------------------------------------------------
# REST API Endpoints
# -----------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    """Health check and model readiness state."""
    lightgbm_avail = False
    xgboost_avail = False
    faiss_avail = False
    try:
        import lightgbm
        lightgbm_avail = True
    except ImportError:
        pass
    try:
        import xgboost
        xgboost_avail = True
    except ImportError:
        pass
    try:
        import faiss
        faiss_avail = True
    except ImportError:
        pass

    mem_rss_mb = 0.0
    active_threads = 1
    try:
        import psutil
        proc = psutil.Process()
        mem_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        active_threads = proc.num_threads()
    except Exception:
        pass

    return {
        "status": "healthy",
        "service": "Agentic-IDS-5Agent-Pipeline",
        "version": "1.0.0-stable",
        "model_ready": True,
        "backends": {
            "agent1_signature": "LightGBM" if lightgbm_avail else "RandomForest (Scikit-Learn)",
            "agent2_anomaly": "Isolation Forest (Scikit-Learn)",
            "agent3_behavioral": "Causal Sliding-Window State Machine",
            "agent4_rag": "FAISS IndexFlatIP" if faiss_avail else "NumPy Cosine Similarity Matrix",
            "agent5_stacking": "XGBoost" if xgboost_avail else "HistGradientBoosting (Calibrated)",
        },
        "system": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "offline_mode": True,
            "memory_rss_mb": mem_rss_mb,
            "active_threads": active_threads,
        }
    }


@app.get("/api/v1/sample-datasets", tags=["Benchmark"])
async def list_sample_datasets() -> Dict[str, Any]:
    """List available pre-packaged benchmark datasets."""
    samples = data_service.ensure_sample_datasets()
    info = []
    for key, path in samples.items():
        size = path.stat().st_size if path.exists() else 0
        desc = "CIC-IDS2017 multi-attack campaign telemetry (5,000 flows)" if "cicids" in key else "UNSW-NB15 modern cyber attack taxonomy sample (5,000 flows)"
        info.append({
            "key": key,
            "name": path.name,
            "size_kb": round(size / 1024, 1),
            "description": desc,
            "rows": 5000,
        })
    return {"sample_datasets": info}


@app.post("/api/v1/benchmark/upload", tags=["Benchmark"])
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload dataset (CSV, Parquet, or PKL), inspect headers, and return detected schemas."""
    try:
        file_id = f"upload_{uuid.uuid4().hex[:10]}"
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        saved_path = data_service.save_upload_stream(content, file.filename or "data.csv", file_id)
        inspection = data_service.inspect_file(saved_path)
        inspection["file_id"] = file_id
        return inspection
    except Exception as exc:
        logger.exception("Upload processing failed")
        raise HTTPException(status_code=500, detail=f"Failed to process upload: {str(exc)}")


@app.post("/api/v1/benchmark/execute", tags=["Benchmark"])
async def execute_benchmark(req: ExecuteBenchmarkRequest) -> Dict[str, Any]:
    """Asynchronously trigger evaluation on the uploaded file with configurable parameters."""
    file_path = None
    # Check if file_id is a sample dataset key
    samples = data_service.ensure_sample_datasets()
    if req.file_id in samples:
        file_path = samples[req.file_id]
    else:
        # Check uploaded files in cache
        for candidate in data_service.cache_dir.glob(f"{req.file_id}.*"):
            file_path = candidate
            break

    if not file_path or not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset with ID '{req.file_id}' not found. Please upload a file first.",
        )

    task_id = pipeline_service.launch_benchmark(
        file_path=file_path,
        label_column=req.label_column,
        tau_signature=req.tau_signature,
        tau_anomaly=req.tau_anomaly,
        window_seconds=req.window_seconds,
        enable_llm_explanations=req.enable_llm_explanations,
        max_rows=req.max_rows,
    )

    return {
        "task_id": task_id,
        "status": "queued",
        "message": "5-Agent Intrusion Detection & Forensic Triage Pipeline initialized.",
        "config": {
            "tau_signature": req.tau_signature,
            "tau_anomaly": req.tau_anomaly,
            "window_seconds": req.window_seconds,
            "enable_llm_explanations": req.enable_llm_explanations,
            "max_rows": req.max_rows,
        }
    }


@app.get("/api/v1/benchmark/status/{task_id}", tags=["Benchmark"])
async def get_benchmark_status(task_id: str) -> Dict[str, Any]:
    """Stream progress percentage (0–100%) and current active agent (A1 -> A5)."""
    task = pipeline_service.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    return {
        "task_id": task.task_id,
        "status": task.status,
        "progress": task.progress,
        "current_agent": task.current_agent,
        "message": task.message,
        "elapsed_seconds": task.elapsed_seconds,
        "error": task.error,
    }


@app.get("/api/v1/benchmark/results/{task_id}", tags=["Benchmark"])
async def get_benchmark_results(task_id: str) -> Dict[str, Any]:
    """Return the full JSON payload with metrics, alert compression, confusion matrix, and forensic reports."""
    task = pipeline_service.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    if task.status == "running" or task.status == "queued":
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "task_id": task.task_id,
                "status": task.status,
                "progress": task.progress,
                "current_agent": task.current_agent,
                "message": task.message,
            },
        )

    if task.status == "failed":
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {task.error}")

    if not task.result:
        raise HTTPException(status_code=500, detail="No result payload found for completed task.")

    return task.result


# -----------------------------------------------------------------------------
# Static Dashboard Frontend Mounting
# -----------------------------------------------------------------------------
STATIC_DIR = BASE_DIR / "app" / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    """Serve custom favicon."""
    fav = STATIC_DIR / "favicon.ico"
    if fav.exists():
        return FileResponse(fav, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.get("/privacy-policy", tags=["Compliance"])
async def serve_privacy_policy() -> FileResponse:
    """Serve data privacy and local telemetry retention policy."""
    policy_file = STATIC_DIR / "privacy-policy.html"
    if not policy_file.exists():
        raise HTTPException(status_code=404, detail="Privacy policy file not found.")
    return FileResponse(policy_file)


@app.get("/terms", tags=["Compliance"])
async def serve_terms() -> FileResponse:
    """Serve acceptable use terms and dual-use research disclaimer."""
    terms_file = STATIC_DIR / "terms.html"
    if not terms_file.exists():
        raise HTTPException(status_code=404, detail="Terms of service file not found.")
    return FileResponse(terms_file)


@app.get("/", tags=["UI"])
async def serve_index() -> FileResponse:
    """Serve the primary Network Intrusion Detection & Flow Triage Console."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(index_file)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
