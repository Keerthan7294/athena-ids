"""
Evidence Correlation Engine - fuses the outputs of Agents 1-3 into one structured,
per-flow evidence record that Agent 4 investigates and Agent 5 consumes.

Unified record (core keys required by the architecture):
    {flow_id, rf_conf, iforest_score, temporal_anomaly_flag, top_divergent_features}
plus supporting telemetry (predicted signature class, drift score, correlated
alert ratios, temporal deviations, flow metadata and an agent-consensus score).
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

from config import BENIGN_LABEL, EvidenceConfig, NotFittedError
from detection_agents import (CORRELATION_FEATURES, TEMPORAL_FEATURES, AnomalyOutput, Agent3_BehavioralCorrelator,
                              BehavioralOutput, SignatureOutput)

logger = logging.getLogger("ids.evidence")


@dataclass
class DivergentFeature:
    feature: str
    z_score: float            # deviation from the benign centroid in model space
    direction: str            # "above" | "below" benign baseline
    raw_value: Optional[Any]  # original (pre-scaling) value where recoverable


@dataclass
class CorrelatedEvidence:
    flow_id: str
    rf_conf: float
    rf_label: str
    rf_attack_probability: float
    iforest_score: float
    iforest_flag: bool
    temporal_anomaly_flag: bool
    drift_score: float
    top_divergent_features: List[DivergentFeature]
    top_temporal_deviations: List[Dict[str, Any]]
    correlated_events: Dict[str, float]
    consensus_score: float
    agents_flagging: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["top_divergent_features"] = [asdict(f) for f in self.top_divergent_features]
        return d


@dataclass
class EvidenceBatch:
    """Column-oriented evidence for a batch of flows (cheap to build, materialise lazily)."""
    flow_ids: np.ndarray
    signature: SignatureOutput
    anomaly: AnomalyOutput
    behavior: BehavioralOutput
    divergent_idx: np.ndarray        # (n, k) indices into feature_names
    divergent_z: np.ndarray          # (n, k)
    consensus: np.ndarray            # (n,)
    feature_names: List[str]
    frame: pd.DataFrame
    benign_id: int

    def __len__(self) -> int:
        return len(self.flow_ids)

    def _raw_value(self, i: int, feat: str) -> Optional[Any]:
        row = self.frame.iloc[i]
        if feat in row.index:
            v = row[feat]
            if pd.isna(v):
                return None
            return round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)
        for cat in ("Service", "Protocol"):                 # one-hot columns e.g. "Service_ssh"
            if feat.startswith(cat + "_") and cat in row.index:
                return str(row[cat])
        return None

    def record(self, i: int) -> CorrelatedEvidence:
        sig, an, beh = self.signature, self.anomaly, self.behavior
        divergent = []
        for j, z in zip(self.divergent_idx[i], self.divergent_z[i]):
            name = self.feature_names[int(j)]
            divergent.append(DivergentFeature(name, round(float(z), 3), "above" if z > 0 else "below",
                                              self._raw_value(i, name)))
        zrow = beh.zscores.iloc[i]
        top_t = zrow.abs().sort_values(ascending=False).head(3)
        temporal = [{"feature": f, "description": Agent3_BehavioralCorrelator.describe(f),
                     "value": round(float(beh.signature.iloc[i][f]), 4), "robust_z": round(float(zrow[f]), 3)}
                    for f in top_t.index]
        corr = {c: round(float(beh.signature.iloc[i][c]), 4) for c in CORRELATION_FEATURES if c in beh.signature}
        flagging = []
        if sig.pred[i] != self.benign_id:
            flagging.append("Agent1_SignatureDetector")
        if an.flag[i]:
            flagging.append("Agent2_AnomalyDetector")
        if beh.temporal_flag[i]:
            flagging.append("Agent3_BehavioralCorrelator")
        meta_cols = ["Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Service"]
        row = self.frame.iloc[i]
        meta = {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in meta_cols if c in row.index}
        return CorrelatedEvidence(
            flow_id=str(self.flow_ids[i]),
            rf_conf=round(float(sig.confidence[i]), 4),
            rf_label=sig.labels[i],
            rf_attack_probability=round(float(1.0 - sig.proba[i, self.benign_id]), 4),
            iforest_score=round(float(an.score[i]), 4),
            iforest_flag=bool(an.flag[i]),
            temporal_anomaly_flag=bool(beh.temporal_flag[i]),
            drift_score=round(float(beh.drift_score[i]), 4),
            top_divergent_features=divergent,
            top_temporal_deviations=temporal,
            correlated_events=corr,
            consensus_score=round(float(self.consensus[i]), 4),
            agents_flagging=flagging,
            metadata=meta,
        )

    def __iter__(self) -> Iterator[CorrelatedEvidence]:
        for i in range(len(self)):
            yield self.record(i)

    def to_records(self, indices: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        idx = range(len(self)) if indices is None else indices
        return [self.record(i).as_dict() for i in idx]


class EvidenceCorrelationEngine:
    """Ingests Agents 1-3 outputs and merges them into unified per-flow evidence."""

    def __init__(self, feature_names: List[str], benign_id: int, config: EvidenceConfig | None = None) -> None:
        self.cfg = config or EvidenceConfig()
        self.feature_names = list(feature_names)
        self.benign_id = benign_id
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None

    def fit(self, X_benign: np.ndarray) -> "EvidenceCorrelationEngine":
        self.mu_ = X_benign.mean(axis=0)
        self.sd_ = X_benign.std(axis=0) + 0.1               # floor avoids exploding z on near-constant features
        logger.info("[Evidence] benign centroid fitted on %d flows x %d features", *X_benign.shape)
        return self

    def divergence(self, X: np.ndarray) -> np.ndarray:
        if self.mu_ is None or self.sd_ is None:
            raise NotFittedError("EvidenceCorrelationEngine is not fitted")
        return (X - self.mu_) / self.sd_

    def correlate(self, X: np.ndarray, frame: pd.DataFrame, signature: SignatureOutput,
                  anomaly: AnomalyOutput, behavior: BehavioralOutput) -> EvidenceBatch:
        n = len(X)
        if not (len(frame) == len(signature.pred) == len(anomaly.score) == len(behavior.drift_score) == n):
            raise ValueError("Agent outputs are not aligned with the input batch")
        Z = self.divergence(X)
        k = min(self.cfg.top_k_features, Z.shape[1])
        part = np.argpartition(-np.abs(Z), k - 1, axis=1)[:, :k]
        zk = np.take_along_axis(Z, part, axis=1)
        order = np.argsort(-np.abs(zk), axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        zk = np.take_along_axis(zk, order, axis=1)
        attack_p = 1.0 - signature.proba[:, self.benign_id]
        consensus = (attack_p + (anomaly.score + 1.0) / 2.0 + behavior.drift_score) / 3.0
        flow_ids = frame["Flow ID"].to_numpy() if "Flow ID" in frame.columns else np.arange(n).astype(str)
        logger.info("[Evidence] correlated %d flows | A1 attack=%d  A2 abnormal=%d  A3 temporal=%d", n,
                    int((signature.pred != self.benign_id).sum()), int(anomaly.flag.sum()),
                    int(behavior.temporal_flag.sum()))
        return EvidenceBatch(flow_ids, signature, anomaly, behavior, idx, zk, consensus,
                             self.feature_names, frame.reset_index(drop=True), self.benign_id)


def temporal_matrix(behavior: BehavioralOutput) -> np.ndarray:
    """Agent 3 temporal dynamics block for the meta-classifier."""
    sig = behavior.signature
    base = np.log1p(sig[TEMPORAL_FEATURES].clip(lower=0).to_numpy())
    corr = sig[[c for c in CORRELATION_FEATURES if c in sig]].to_numpy()
    return np.column_stack([base, corr, behavior.drift_score, behavior.temporal_flag.astype(float)])


__all__ = ["EvidenceCorrelationEngine", "EvidenceBatch", "CorrelatedEvidence", "DivergentFeature",
           "temporal_matrix", "BENIGN_LABEL"]
