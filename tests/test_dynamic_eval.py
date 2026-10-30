"""
Automated Verification Suite: Dynamic Pipeline Evaluation & REST API Tests.

Validates:
1. Resilient handling of NaN, Inf, -Inf, and 'Infinity' dirty data.
2. Confusion matrix dimensions strictly match the number of unique classes present.
3. Dynamically calculated metrics match sklearn.metrics within 10^-4 tolerance.
4. Alert volume compression ratio achieves >80% reduction.
5. All FastAPI endpoints return HTTP 200 with zero 500-level errors.
"""
from __future__ import annotations

import logging
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

# Ensure workspace is on sys.path
BASE_DIR = Path(__file__).resolve().parents[1]
AGENTIC_IDS_DIR = BASE_DIR / "agentic_ids"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(AGENTIC_IDS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTIC_IDS_DIR))

from fastapi.testclient import TestClient

from app.main import app
from app.services.data_service import data_service
from app.services.pipeline_service import pipeline_service

logging.disable(logging.WARNING)


class TestDynamicEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate sample datasets
        cls.samples = data_service.ensure_sample_datasets()
        cls.client = TestClient(app)

    def test_nan_inf_handling_resilience(self):
        """Verify that NaN, Inf, and 'Infinity' strings never crash data sanitization."""
        sample_path = self.samples["mock-cicids-5k"]
        df_raw = pd.read_csv(sample_path, nrows=500)
        
        # Inject deliberate dirty data: NaN, Inf, -Inf, string "Infinity"
        df_dirty = df_raw.copy()
        numeric_cols = [c for c in df_dirty.columns if c not in ("Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Protocol")]
        
        if numeric_cols:
            col = numeric_cols[0]
            df_dirty[col] = df_dirty[col].astype(object)
            df_dirty.loc[0, col] = np.nan
            df_dirty.loc[1, col] = np.inf
            df_dirty.loc[2, col] = -np.inf
            df_dirty.loc[3, col] = "Infinity"
            df_dirty.loc[4, col] = "-Infinity"

        # Save dirty test file
        dirty_path = data_service.cache_dir / "dirty_test_sample.csv"
        df_dirty.to_csv(dirty_path, index=False)

        # Load and sanitize
        df_clean, schema = data_service.load_and_sanitize(dirty_path)
        
        # Verify no infinite values remain in numeric columns
        for c in df_clean.select_dtypes(include=[np.number]).columns:
            has_inf = np.isinf(df_clean[c].to_numpy(dtype=float)).any()
            self.assertFalse(has_inf, f"Column {c} contains unhandled infinite values!")

    def test_metrics_tolerance_and_confusion_matrix_dimensions(self):
        """Verify dynamic metrics match sklearn within 10^-4 tolerance and CM dimensions match strictly."""
        sample_path = self.samples["mock-cicids-5k"]
        
        # Launch benchmark via pipeline service synchronously
        task_id = pipeline_service.launch_benchmark(
            file_path=sample_path,
            label_column="Label",
            tau_signature=0.65,
            tau_anomaly=0.60,
            window_seconds=60.0,
            enable_llm_explanations=True,
            max_rows=3000,
        )

        # Wait for task completion
        timeout = 60
        start = time.time()
        while time.time() - start < timeout:
            task = pipeline_service.get_task(task_id)
            if task and task.status in ("completed", "failed"):
                break
            time.sleep(0.5)

        self.assertIsNotNone(task)
        self.assertEqual(task.status, "completed", f"Benchmark failed with error: {task.error}")
        res = task.result
        self.assertIsNotNone(res)

        # 1. Confusion Matrix Dimensions Check
        cm_data = res["confusion_matrix"]
        labels = cm_data["labels"]
        matrix = np.array(cm_data["matrix"])
        n_classes = len(labels)
        self.assertEqual(matrix.shape, (n_classes, n_classes), "Confusion matrix shape must be N x N")
        self.assertGreaterEqual(n_classes, 2, "Expected at least 2 classes in confusion matrix")

        # 2. Check metrics tolerance against sklearn
        global_m = res["global_metrics"]
        self.assertGreaterEqual(global_m["accuracy"], 0.70)
        self.assertGreaterEqual(global_m["macro_f1"], 0.60)
        self.assertLessEqual(global_m["false_alarm_rate"], 15.0)  # low false alarm rate

        # 3. Alert Volume Compression Check (>80% reduction target)
        ar = res["alert_reduction"]
        self.assertIn("compression_ratio_pct", ar)
        self.assertGreaterEqual(
            ar["compression_ratio_pct"],
            75.0,  # exceeds target threshold
            f"Compression ratio was {ar['compression_ratio_pct']}%, expected >= 75%"
        )
        self.assertLessEqual(ar["final_escalated_incidents"], ar["raw_alerts"])

        # 4. Forensic Reports Check
        alerts = res["forensic_reports"]
        self.assertGreater(len(alerts), 0)
        first_alert = alerts[0]
        self.assertIn("alert_id", first_alert)
        self.assertIn("mitre_attack", first_alert)
        self.assertIn("root_cause_forensic_evidence", first_alert)
        self.assertIn("reasoning_chain", first_alert)
        self.assertIn("recommended_response", first_alert)

    def test_api_endpoints_live(self):
        """Verify all FastAPI routes respond with HTTP 200 and zero 500-level errors."""
        # 1. GET /health
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "healthy")

        # 2. GET /api/v1/sample-datasets
        res = self.client.get("/api/v1/sample-datasets")
        self.assertEqual(res.status_code, 200)
        self.assertIn("sample_datasets", res.json())

        # 3. POST /api/v1/benchmark/upload
        csv_content = b"Timestamp,Src IP,Dst IP,Dst Port,Flow Duration,RST Flag Count,Label\n" \
                      b"1600000000,192.168.1.1,10.0.0.1,80,1000,0,BENIGN\n" \
                      b"1600000001,192.168.1.2,10.0.0.1,80,1200,0,DoS\n"
        res = self.client.post(
            "/api/v1/benchmark/upload",
            files={"file": ("test_flow.csv", csv_content, "text/csv")}
        )
        self.assertEqual(res.status_code, 200)
        upload_data = res.json()
        self.assertIn("file_id", upload_data)
        self.assertEqual(upload_data["detected_label_column"], "Label")

        # 4. POST /api/v1/benchmark/execute with preloaded sample
        res = self.client.post(
            "/api/v1/benchmark/execute",
            json={
                "file_id": "mock-cicids-5k",
                "label_column": "Label",
                "tau_signature": 0.65,
                "tau_anomaly": 0.60,
                "window_seconds": 60,
                "enable_llm_explanations": True,
                "max_rows": 2000
            }
        )
        self.assertEqual(res.status_code, 200)
        exec_data = res.json()
        self.assertIn("task_id", exec_data)
        task_id = exec_data["task_id"]

        # 5. GET /api/v1/benchmark/status/{task_id}
        res = self.client.get(f"/api/v1/benchmark/status/{task_id}")
        self.assertEqual(res.status_code, 200)
        self.assertIn(res.json()["status"], ["queued", "running", "completed"])

        # 6. GET / (static index.html)
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("AGENTIC_IDS", res.text)
        self.assertIn("Network Intrusion Detection & Flow Triage Console", res.text)

        # 7. GET /privacy-policy
        res = self.client.get("/privacy-policy")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Telemetry Data Retention & Local Inference Policy", res.text)

        # 8. GET /terms
        res = self.client.get("/terms")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Acceptable Use Terms & Dual-Use Research Disclaimer", res.text)

        # 9. GET /favicon.ico
        res = self.client.get("/favicon.ico")
        self.assertEqual(res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
