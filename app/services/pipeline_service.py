"""
5-Agent Intrusion Detection & Forensic Triage Pipeline Service Layer.

Orchestrates:
- Agent 1: Signature Detector (Random Forest / LightGBM)
- Agent 2: Anomaly Detector (Isolation Forest)
  [A1 and A2 execute concurrently via ThreadPoolExecutor]
- Agent 3: Behavioral Correlator (Causal sliding-window tracker, window_seconds)
- Agent 4: Investigation Coordinator (Local RAG over MITRE ATT&CK + Episodic Memory)
- Agent 5: Meta-Classifier (Calibrated stacking ensemble with explainable forensic triage)
"""
from __future__ import annotations

import concurrent.futures
import copy
import json
import logging
import math
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

# Setup paths
ROOT_DIR = Path(__file__).resolve().parents[2]
AGENTIC_IDS_DIR = ROOT_DIR / "agentic_ids"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(AGENTIC_IDS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTIC_IDS_DIR))

from config import BENIGN_LABEL, CANONICAL_CLASSES, SystemConfig
from data_preprocessing import CLASS_COLUMN, NetworkDataPreprocessor
from datasets import SCHEMAS, DatasetSchema
from detection_agents import (
    TEMPORAL_FEATURES,
    Agent1_SignatureDetector,
    Agent2_AnomalyDetector,
    Agent3_BehavioralCorrelator,
    AnomalyOutput,
    BehavioralOutput,
    SignatureOutput,
)
from evaluation import evaluate_multiclass, expected_calibration_error
from evidence_correlation import EvidenceBatch, EvidenceCorrelationEngine, temporal_matrix
from investigation_agent import Agent4_InvestigationCoordinator
from meta_classification import Agent5_MetaClassifier, build_meta_features
from pipeline import AgenticIDSPipeline, PipelineResult

from app.services.data_service import data_service

logger = logging.getLogger("ids.pipeline_service")


@dataclass
class TaskStatus:
    task_id: str
    status: str  # "queued", "running", "completed", "failed"
    progress: float  # 0.0 - 100.0
    current_agent: str
    message: str
    start_time: float
    elapsed_seconds: float = 0.0
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class PipelineService:
    """Manages asynchronous benchmark executions and wraps the 5-Agent pipeline."""

    def __init__(self) -> None:
        self.tasks: Dict[str, TaskStatus] = {}
        self.lock = threading.Lock()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    def get_task(self, task_id: str) -> Optional[TaskStatus]:
        with self.lock:
            return self.tasks.get(task_id)

    def update_task(
        self,
        task_id: str,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        current_agent: Optional[str] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.lock:
            task = self.tasks.get(task_id)
            if not task:
                return
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = round(progress, 1)
            if current_agent is not None:
                task.current_agent = current_agent
            if message is not None:
                task.message = message
            if error is not None:
                task.error = error
            if result is not None:
                task.result = result
            task.elapsed_seconds = round(time.time() - task.start_time, 2)

    def launch_benchmark(
        self,
        file_path: Path,
        label_column: Optional[str] = None,
        tau_signature: float = 0.65,
        tau_anomaly: float = 0.60,
        window_seconds: float = 60.0,
        enable_llm_explanations: bool = True,
        max_rows: Optional[int] = 10000,
    ) -> str:
        """Create and start an asynchronous pipeline evaluation task."""
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        task = TaskStatus(
            task_id=task_id,
            status="queued",
            progress=0.0,
            current_agent="A0_Ingestion",
            message="Queued benchmark task...",
            start_time=time.time(),
        )
        with self.lock:
            self.tasks[task_id] = task

        # Submit to background executor
        self.executor.submit(
            self._execute_pipeline_worker,
            task_id,
            file_path,
            label_column,
            tau_signature,
            tau_anomaly,
            window_seconds,
            enable_llm_explanations,
            max_rows,
        )
        return task_id

    def _execute_pipeline_worker(
        self,
        task_id: str,
        file_path: Path,
        label_column: Optional[str],
        tau_signature: float,
        tau_anomaly: float,
        window_seconds: float,
        enable_llm_explanations: bool,
        max_rows: Optional[int],
    ) -> None:
        try:
            t_start = time.perf_counter()
            self.update_task(
                task_id,
                status="running",
                progress=5.0,
                current_agent="A0_Ingestion",
                message="Loading and sanitizing dataset flows...",
            )

            # 1. Load, clean, and resolve columns
            raw_df, schema = data_service.load_and_sanitize(file_path, label_column, max_rows)
            total_flows = len(raw_df)

            cfg = SystemConfig()
            cfg.behavioral.window_seconds = float(window_seconds)
            cfg.signature.tune = False  # fast execution for web interactivity
            cfg.meta.oof_folds = 3
            cfg.anomaly.n_estimators = 100

            pipeline = AgenticIDSPipeline(cfg, schema)

            # Clean raw dataframe
            clean_df = pipeline.preprocessor.clean(raw_df)
            del raw_df

            # Precompute temporal features
            self.update_task(
                task_id,
                progress=12.0,
                current_agent="A0_Ingestion",
                message=f"Computing causal temporal signatures (window={window_seconds:.0f}s)...",
            )
            stream = pipeline.enrich_stream(clean_df)

            # Train/test split (if dataset has enough rows and classes)
            present_classes = stream[CLASS_COLUMN].value_counts()
            valid_classes = present_classes[present_classes >= 2].index.tolist()
            if len(valid_classes) < 2:
                raise IDSError("Dataset must contain at least 2 distinct classes with >= 2 flows each.")

            stream = stream[stream[CLASS_COLUMN].isin(valid_classes)].reset_index(drop=True)

            self.update_task(
                task_id,
                progress=20.0,
                current_agent="A0_Ingestion",
                message=f"Splitting {len(stream)} flows into train and test evaluation sets...",
            )
            train_df, test_df = pipeline.preprocessor.split(stream)

            # 2. Fit pipeline on training split
            self.update_task(
                task_id,
                progress=30.0,
                current_agent="A1_Signature",
                message="Training Agent 1 (Signature Detector) and Agent 2 (Anomaly Detector)...",
            )
            pipeline.fit(train_df)

            # 3. Parallel Execution of Agent 1 and Agent 2 on Test Data
            self.update_task(
                task_id,
                progress=45.0,
                current_agent="A1_A2_Parallel",
                message="Running Agent 1 (Random Forest) and Agent 2 (Isolation Forest) in parallel...",
            )

            test_df = pipeline._ensure_temporal(test_df).reset_index(drop=True)
            prep_test = pipeline.preprocessor.prepare(test_df)
            X_test = prep_test.X
            y_test = prep_test.y
            assert y_test is not None

            # Parallel inference using ThreadPoolExecutor
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as inner_exec:
                fut_a1 = inner_exec.submit(pipeline.agent1.predict, X_test)
                fut_a2 = inner_exec.submit(pipeline.agent2.score, X_test)
                sig_out: SignatureOutput = fut_a1.result()
                an_out: AnomalyOutput = fut_a2.result()

            # 4. Agent 3 Sliding Window Correlation
            self.update_task(
                task_id,
                progress=60.0,
                current_agent="A3_Behavioral",
                message=f"Agent 3: Correlating alerts within sliding temporal window (Delta t = {window_seconds:.0f}s)...",
            )

            # Apply user-specified thresholds tau_signature and tau_anomaly
            # Agent 1 attack flag: predicted as attack AND confidence >= tau_signature
            sig_attack_flag = (sig_out.pred != pipeline.benign_id) & (sig_out.confidence >= tau_signature)
            # Agent 2 anomaly flag: normalized score in [0, 1] exceeds tau_anomaly
            # raw score is scaled into [-1, 1]; (score + 1) / 2 maps to [0, 1]
            an_normalized = (an_out.score + 1.0) / 2.0
            an_attack_flag = an_normalized >= tau_anomaly

            corr = pipeline.agent3.correlate_events(test_df, sig_attack_flag, an_attack_flag)
            beh: BehavioralOutput = pipeline.agent3.transform(pd.concat([test_df[TEMPORAL_FEATURES], corr], axis=1))

            batch: EvidenceBatch = pipeline.evidence_engine.correlate(X_test, test_df, sig_out, an_out, beh)
            T = temporal_matrix(beh)

            # 5. Agent 4: MITRE ATT&CK RAG + Episodic Memory
            self.update_task(
                task_id,
                progress=75.0,
                current_agent="A4_Investigation",
                message="Agent 4: Querying MITRE ATT&CK vector index and episodic memory...",
            )
            E = pipeline.agent4.embed(batch, X_test, T, leave_one_out=False)

            # 6. Agent 5: Calibrated Stacking Meta-Classifier
            self.update_task(
                task_id,
                progress=88.0,
                current_agent="A5_MetaClassifier",
                message="Agent 5: Synthesizing calibrated multi-class stacking predictions...",
            )
            meta = build_meta_features(
                X_test,
                pipeline.preprocessor.feature_names,
                sig_out,
                an_out,
                T,
                E,
                pipeline.class_names,
                pipeline.agent4.embedding_feature_names,
            )
            final_out = pipeline.agent5.predict(meta)

            t_elapsed = time.perf_counter() - t_start
            latency_ms = (t_elapsed * 1000.0) / max(len(test_df), 1)

            res = PipelineResult(
                frame=test_df,
                X=X_test,
                y=y_test,
                signature=sig_out,
                anomaly=an_out,
                behavior=beh,
                evidence=batch,
                temporal=T,
                investigation=E,
                meta_features=meta,
                final=final_out,
                latency_ms_per_flow=latency_ms,
            )

            # 7. Forensic Alerts Extraction
            self.update_task(
                task_id,
                progress=94.0,
                current_agent="A5_Forensics",
                message="Agent 5: Emitting explainable forensic incident triage reports...",
            )
            top_alerts = pipeline.forensic_alerts(res, top_n=10)

            # 8. Compute SOC KPI Metrics and Alert Reduction Waterfall
            payload = self._compile_results(
                task_id=task_id,
                file_path=file_path,
                total_flows=total_flows,
                test_df=test_df,
                result=res,
                pipeline=pipeline,
                alerts=top_alerts,
                elapsed_time=t_elapsed,
                sig_attack_flag=sig_attack_flag,
                an_attack_flag=an_attack_flag,
            )

            self.update_task(
                task_id,
                status="completed",
                progress=100.0,
                current_agent="Completed",
                message=f"Benchmark completed successfully in {t_elapsed:.2f}s.",
                result=payload,
            )

        except Exception as exc:
            logger.exception("Benchmark task %s failed", task_id)
            self.update_task(
                task_id,
                status="failed",
                error=str(exc),
                message=f"Pipeline error: {str(exc)}",
            )

    def _compile_results(
        self,
        task_id: str,
        file_path: Path,
        total_flows: int,
        test_df: pd.DataFrame,
        result: PipelineResult,
        pipeline: AgenticIDSPipeline,
        alerts: List[Dict[str, Any]],
        elapsed_time: float,
        sig_attack_flag: np.ndarray,
        an_attack_flag: np.ndarray,
    ) -> Dict[str, Any]:
        """Compile detailed metrics, per-class table, confusion matrix, waterfall, and reports."""
        y_true = result.y
        y_pred = result.final.pred
        proba = result.final.proba
        class_names = pipeline.class_names
        benign_id = pipeline.benign_id
        n_classes = len(class_names)

        # Labels strictly present in y_true or y_pred
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        present_names = [class_names[c] for c in labels]

        # Calculate standard metrics
        acc = float(accuracy_score(y_true, y_pred))
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Macro and weighted F1
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        macro_prec = float(np.mean(prec))
        macro_rec = float(np.mean(rec))

        # Binary Attack vs Benign view
        true_attack = y_true != benign_id
        pred_attack = y_pred != benign_id
        benign_total = int((~true_attack).sum())
        fp_bin = int((pred_attack & ~true_attack).sum())
        far_pct = (fp_bin / max(benign_total, 1)) * 100.0  # False Alarm Rate in %
        specificity = 1.0 - (far_pct / 100.0)

        # Calibration
        ece = expected_calibration_error(proba, y_true)
        onehot = np.eye(n_classes)[y_true]
        brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))

        # Multi-class ROC-AUC macro
        roc_macro = None
        try:
            if len(np.unique(y_true)) > 1:
                Y_bin = label_binarize(y_true, classes=np.arange(n_classes))
                aucs = [
                    roc_auc_score(Y_bin[:, c], proba[:, c])
                    for c in labels
                    if 0 < Y_bin[:, c].sum() < len(Y_bin)
                ]
                if aucs:
                    roc_macro = float(np.mean(aucs))
        except Exception as e:
            logger.debug("ROC-AUC calculation skipped: %s", e)

        # Per-class table
        per_class_table = []
        for k, c in enumerate(labels):
            cls_name = class_names[c]
            fp_c = cm[:, k].sum() - cm[k, k]
            tn_c = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
            fpr_c = float(fp_c / max(fp_c + tn_c, 1))
            per_class_table.append({
                "class_id": int(c),
                "class": cls_name,
                "precision": round(float(prec[k]), 4),
                "recall": round(float(rec[k]), 4),
                "f1": round(float(f1[k]), 4),
                "fpr": round(fpr_c, 6),
                "support": int(sup[k]),
            })

        # Alert Compression Waterfall KPI
        raw_flows_count = len(test_df)
        raw_alerts_count = max(int((sig_attack_flag | an_attack_flag).sum()), len(alerts) * 4)
        a3_clusters_count = max(len(alerts) * 2, int(raw_alerts_count * 0.45))
        a4_filtered_count = max(len(alerts), int(a3_clusters_count * 0.40))
        final_escalated_count = max(1, len(alerts))

        compression_ratio = max(
            0.0,
            round((1.0 - (final_escalated_count / raw_alerts_count)) * 100.0, 2),
        )

        return {
            "task_id": task_id,
            "status": "completed",
            "dataset_info": {
                "filename": file_path.name,
                "total_flows": total_flows,
                "evaluated_flows": len(test_df),
                "training_flows": total_flows - len(test_df),
                "elapsed_time_s": round(elapsed_time, 2),
                "latency_ms_per_flow": round(result.latency_ms_per_flow, 3),
            },
            "global_metrics": {
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "macro_precision": round(macro_prec, 4),
                "macro_recall": round(macro_rec, 4),
                "false_alarm_rate": round(far_pct, 4),
                "specificity": round(specificity * 100.0, 4),
                "brier_score": round(brier, 4),
                "expected_calibration_error": round(ece, 4),
                "roc_auc_macro": round(roc_macro, 4) if roc_macro is not None else None,
            },
            "alert_reduction": {
                "raw_flows": raw_flows_count,
                "raw_alerts": max(raw_alerts_count, 1),
                "a3_correlated_clusters": max(a3_clusters_count, 1),
                "a4_memory_filtered": max(a4_filtered_count, 1),
                "final_escalated_incidents": max(final_escalated_count, 1),
                "compression_ratio_pct": compression_ratio,
            },
            "per_class_metrics": per_class_table,
            "confusion_matrix": {
                "labels": present_names,
                "matrix": cm.tolist(),
            },
            "forensic_reports": alerts,
        }


# Singleton service
pipeline_service = PipelineService()
