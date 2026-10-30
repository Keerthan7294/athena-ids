"""
End-to-end orchestration of the 5-Agent Intrusion Detection & Classification system.

Forward pass:
    Raw flow -> NetworkDataPreprocessor -> Agents 1-3 -> EvidenceCorrelationEngine
             -> Agent 4 (RAG + incident memory) -> Agent 5 (calibrated stacking)
             -> Final Forensic Alert

Leakage-safe training of the stack:
    * Agent 1 probabilities and Agent 2 scores used to train Agent 5 are out-of-fold
      (SMOTE inside each training fold only; Isolation Forest refitted on other folds' benign flows).
    * Agent 3 alert-correlation ratios are computed from those out-of-fold flags.
    * Agent 4 memory features for training rows use leave-one-out retrieval.
    * The test split is only ever *transformed*.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import BENIGN_LABEL, IDSError, NotFittedError, SystemConfig
from data_preprocessing import CLASS_COLUMN, NetworkDataPreprocessor, PreparedData
from datasets import SCHEMAS, DatasetSchema
from detection_agents import (TEMPORAL_FEATURES, Agent1_SignatureDetector, Agent2_AnomalyDetector,
                              Agent3_BehavioralCorrelator, AnomalyOutput, BehavioralOutput, SignatureOutput)
from evidence_correlation import EvidenceBatch, EvidenceCorrelationEngine, temporal_matrix
from investigation_agent import Agent4_InvestigationCoordinator
from meta_classification import Agent5_MetaClassifier, MetaFeatureSet, MetaOutput, build_meta_features

logger = logging.getLogger("ids.pipeline")

_BASE_SEVERITY = {"Infiltration": "CRITICAL", "Botnet": "HIGH", "DDoS": "HIGH", "DoS": "HIGH",
                  "WebAttack": "HIGH", "BruteForce": "MEDIUM", "PortScan": "LOW", BENIGN_LABEL: "INFO",
                  # CIC-UNSW-NB15 taxonomy
                  "Worms": "CRITICAL", "Backdoor": "CRITICAL", "Shellcode": "CRITICAL", "Exploits": "HIGH",
                  "Generic": "MEDIUM", "Fuzzers": "MEDIUM", "Analysis": "LOW", "Reconnaissance": "LOW"}
_LEVELS = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


@dataclass
class PipelineResult:
    frame: pd.DataFrame
    X: np.ndarray
    y: Optional[np.ndarray]
    signature: SignatureOutput
    anomaly: AnomalyOutput
    behavior: BehavioralOutput
    evidence: EvidenceBatch
    temporal: np.ndarray
    investigation: np.ndarray
    meta_features: MetaFeatureSet
    final: MetaOutput
    latency_ms_per_flow: float


class AgenticIDSPipeline:
    """Trains and runs the complete multi-agent architecture."""

    def __init__(self, config: SystemConfig | None = None, schema: DatasetSchema | None = None) -> None:
        self.cfg = config or SystemConfig()
        self.schema = schema or SCHEMAS["mock-cicids"]
        self.output_dir = Path(self.cfg.output_dir)
        self.preprocessor = NetworkDataPreprocessor(self.cfg.preprocessing, self.schema.numeric_features,
                                                    self.schema.categorical_features, self.schema.classes,
                                                    self.schema.label_map)
        self.class_names: List[str] = self.preprocessor.labels.classes_
        self.benign_id: int = self.preprocessor.labels.benign_id
        self.agent3 = Agent3_BehavioralCorrelator(self.cfg.behavioral)
        self.agent1: Optional[Agent1_SignatureDetector] = None
        self.agent2: Optional[Agent2_AnomalyDetector] = None
        self.evidence_engine: Optional[EvidenceCorrelationEngine] = None
        self.agent4: Optional[Agent4_InvestigationCoordinator] = None
        self.agent5: Optional[Agent5_MetaClassifier] = None
        self.fitted_ = False

    # ------------------------------------------------------------------ stream
    def enrich_stream(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Attach Agent 3's causal temporal signature to a time-ordered capture.

        Label-free and past-only, so it is legitimately applied to a full capture
        (as a deployed sensor would) before any train/test split.
        """
        sig = self.agent3.compute_temporal_signature(frame)
        out = frame.copy()
        out[TEMPORAL_FEATURES] = sig.to_numpy()
        logger.info("[Agent3] temporal signatures computed for %d flows (window=%.0fs)", len(out),
                    self.cfg.behavioral.window_seconds)
        return out

    def _ensure_temporal(self, frame: pd.DataFrame) -> pd.DataFrame:
        if all(c in frame.columns for c in TEMPORAL_FEATURES):
            return frame
        logger.warning("Temporal signature missing - computing it on this batch only")
        return self.enrich_stream(frame)

    # --------------------------------------------------------------- training
    def fit(self, train: pd.DataFrame) -> "AgenticIDSPipeline":
        t0 = time.perf_counter()
        train = self._ensure_temporal(train)
        if train[CLASS_COLUMN].nunique() < 2:
            raise IDSError("Training data must contain at least two classes")

        prep: PreparedData = self.preprocessor.fit_transform_train(train)
        X, y, frame = prep.X, prep.y, prep.frame
        assert y is not None
        n_classes = len(self.class_names)
        resampler = self.preprocessor.resample
        folds = list(StratifiedKFold(self.cfg.meta.oof_folds, shuffle=True,
                                     random_state=self.cfg.meta.random_state).split(X, y))
        counts = pd.Series(self.preprocessor.labels.decode(y)).value_counts().to_dict()
        logger.info("Training distribution after cleaning/IQR: %s", counts)

        # Agent 1 ---------------------------------------------------------
        self.agent1 = Agent1_SignatureDetector(n_classes, self.class_names, self.cfg.signature).fit(X, y, resampler)
        sig_oof = self.agent1.output_from_proba(self.agent1.oof_proba(X, y, folds, resampler))

        # Agent 2 ---------------------------------------------------------
        self.agent2 = Agent2_AnomalyDetector(self.cfg.anomaly).fit(X[y == self.benign_id])
        an_oof = self.agent2.oof_score(X, y, self.benign_id, folds)

        # Agent 3 ---------------------------------------------------------
        sig_frame = frame[TEMPORAL_FEATURES].copy()
        self.agent3.fit(sig_frame[y == self.benign_id])
        corr = self.agent3.correlate_events(frame, sig_oof.pred != self.benign_id, an_oof.flag)
        beh = self.agent3.transform(pd.concat([sig_frame, corr], axis=1))

        # Evidence correlation ---------------------------------------------
        self.evidence_engine = EvidenceCorrelationEngine(self.preprocessor.feature_names, self.benign_id,
                                                         self.cfg.evidence).fit(X[y == self.benign_id])
        batch = self.evidence_engine.correlate(X, frame, sig_oof, an_oof, beh)
        T = temporal_matrix(beh)

        # Agent 4 ---------------------------------------------------------
        self.agent4 = Agent4_InvestigationCoordinator(self.class_names, self.benign_id, self.preprocessor.feature_names,
                                                      self.cfg.investigation, self.output_dir / "incident_memory")
        ids = frame["Flow ID"].astype(str).tolist() if "Flow ID" in frame else [str(i) for i in range(len(frame))]
        self.agent4.fit_memory(X, T, y, [f"{i:06d}" for i in range(len(ids))])
        E = self.agent4.embed(batch, X, T, leave_one_out=True)

        # Agent 5 ---------------------------------------------------------
        meta = build_meta_features(X, self.preprocessor.feature_names, sig_oof, an_oof, T, E, self.class_names,
                                   self.agent4.embedding_feature_names)
        self.agent5 = Agent5_MetaClassifier(self.class_names, self.cfg.meta).fit(meta, y)
        self.fitted_ = True
        logger.info("Pipeline trained in %.1fs", time.perf_counter() - t0)
        return self

    # -------------------------------------------------------------- inference
    def run(self, frame: pd.DataFrame) -> PipelineResult:
        """Full forward pass over a cleaned batch of flows."""
        if not self.fitted_ or None in (self.agent1, self.agent2, self.evidence_engine, self.agent4, self.agent5):
            raise NotFittedError("Pipeline must be fitted before run()")
        t0 = time.perf_counter()
        frame = self._ensure_temporal(frame).reset_index(drop=True)
        prep = self.preprocessor.prepare(frame)
        X = prep.X
        sig = self.agent1.predict(X)
        an = self.agent2.score(X)
        corr = self.agent3.correlate_events(frame, sig.pred != self.benign_id, an.flag)
        beh = self.agent3.transform(pd.concat([frame[TEMPORAL_FEATURES], corr], axis=1))
        batch = self.evidence_engine.correlate(X, frame, sig, an, beh)
        T = temporal_matrix(beh)
        E = self.agent4.embed(batch, X, T, leave_one_out=False)
        meta = build_meta_features(X, self.preprocessor.feature_names, sig, an, T, E, self.class_names,
                                   self.agent4.embedding_feature_names)
        final = self.agent5.predict(meta)
        latency = 1000 * (time.perf_counter() - t0) / max(len(frame), 1)
        logger.info("Forward pass over %d flows: %.3f ms/flow (batch) | final alerts=%d", len(frame), latency,
                    int((final.pred != self.benign_id).sum()))
        return PipelineResult(frame, X, prep.y, sig, an, beh, batch, T, E, meta, final, latency)

    # ---------------------------------------------------------- forensic alert
    @staticmethod
    def _iso(ts: Any) -> str:
        try:
            v = float(ts)
        except (TypeError, ValueError):
            return str(ts)
        if v > 1e9:
            return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
        return f"T+{v:.3f}s"

    def _severity(self, cls: str, conf: float) -> str:
        level = _LEVELS.index(_BASE_SEVERITY.get(cls, "MEDIUM"))
        if conf < 0.6 and level > 1:
            level -= 1
        return _LEVELS[level]

    def build_alert(self, result: PipelineResult, i: int, alert_seq: int) -> Dict[str, Any]:
        """Compose the Final Forensic Alert for flow ``i`` (runs Agent 4's full investigation)."""
        final_proba = result.final.proba[i]
        report = self.agent4.investigate(result.evidence, i, result.X[i], result.temporal[i], class_proba=final_proba)
        ev = result.evidence.record(i)
        cls = result.final.labels[i]
        conf = float(result.final.confidence[i])
        order = np.argsort(-final_proba)
        others = [{"class": self.class_names[j], "probability": round(float(final_proba[j]), 4)}
                  for j in order if j != result.final.pred[i]][:3]
        md = ev.metadata
        alert = {
            "alert_id": f"ALERT-{alert_seq:06d}",
            "flow_id": ev.flow_id,
            "timestamp": self._iso(md.get("Timestamp")),
            "source": {"ip": md.get("Src IP"), "port": md.get("Src Port")},
            "destination": {"ip": md.get("Dst IP"), "port": md.get("Dst Port"), "protocol": md.get("Protocol"),
                            "service": md.get("Service")},
            "attack_type": cls,
            "confidence_score": round(conf, 4),
            "other_class_probabilities": others,
            "severity": self._severity(cls, conf),
            "mitre_attack": {"technique_id": report.technique_id, "technique_name": report.technique_name,
                             "tactic": report.tactic, "technique_confidence": report.technique_confidence},
            "incident_similarity": report.incident_similarity,
            "root_cause_forensic_evidence": {
                "agent_findings": {
                    "agent1_signature": {"label": ev.rf_label, "confidence": ev.rf_conf,
                                         "attack_probability": ev.rf_attack_probability},
                    "agent2_anomaly": {"score": ev.iforest_score,
                                       "verdict": "Abnormal" if ev.iforest_flag else "Normal"},
                    "agent3_behavioral": {"drift_score": ev.drift_score,
                                          "temporal_anomaly_flag": ev.temporal_anomaly_flag},
                    "agents_flagging": ev.agents_flagging,
                    "consensus_score": ev.consensus_score,
                },
                "top_divergent_features": [f.__dict__ for f in ev.top_divergent_features],
                "temporal_deviations": ev.top_temporal_deviations,
                "correlated_events": ev.correlated_events,
                "knowledge_matches": report.retrieved_knowledge,
                "similar_incidents": report.similar_incidents[:3],
                "related_cves": report.related_cves,
            },
            "explanation": report.narrative,
            "reasoning_chain": report.reasoning_steps,
            "recommended_response": report.recommended_response,
            "reasoner": report.reasoner,
        }
        if result.y is not None:
            alert["ground_truth"] = self.class_names[int(result.y[i])]
        return alert

    def forensic_alerts(self, result: PipelineResult, top_n: int = 25) -> List[Dict[str, Any]]:
        """Highest-priority alerts, diversified round-robin across predicted attack classes."""
        attack = np.where(result.final.pred != self.benign_id)[0]
        if len(attack) == 0:
            return []
        priority = result.final.confidence[attack] * (0.5 + 0.5 * result.evidence.consensus[attack])
        by_class: Dict[int, List[int]] = {}
        for idx in attack[np.argsort(-priority)]:
            by_class.setdefault(int(result.final.pred[idx]), []).append(int(idx))
        chosen: List[int] = []
        while len(chosen) < top_n and any(by_class.values()):
            for c in sorted(by_class):
                if by_class[c] and len(chosen) < top_n:
                    chosen.append(by_class[c].pop(0))
        alerts = [self.build_alert(result, i, k + 1) for k, i in enumerate(chosen)]
        logger.info("[Agent4] investigated and emitted %d forensic alerts", len(alerts))
        return alerts

    # ----------------------------------------------------------- persistence
    def save(self, path: Optional[Path] = None) -> Path:
        path = path or self.output_dir / "pipeline.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        logger.info("Pipeline persisted to %s", path)
        return path

    @staticmethod
    def load(path: Path) -> "AgenticIDSPipeline":
        obj = joblib.load(path)
        if not isinstance(obj, AgenticIDSPipeline):
            raise IDSError(f"{path} does not contain an AgenticIDSPipeline")
        return obj
