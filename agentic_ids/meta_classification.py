"""
Agent 5 - Meta-classification (stacking ensemble with calibrated confidence).

Input  : [selected raw network features | Agent 1 class probabilities |
          Agent 2 anomaly score + flag | Agent 3 temporal dynamics |
          Agent 4 investigation embedding]
Model  : LightGBM or XGBoost gradient boosting (scikit-learn HistGradientBoosting
         when neither is installed), wrapped in ``CalibratedClassifierCV``.
Output : final attack class + calibrated confidence + full class distribution.

All stacked inputs used for *training* must be out-of-fold / leave-one-out
(see ``pipeline.py``) so the meta-learner never sees optimistic in-sample
base-agent outputs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from config import MetaClassifierConfig, NotFittedError
from detection_agents import CORRELATION_FEATURES, TEMPORAL_FEATURES, AnomalyOutput, SignatureOutput

logger = logging.getLogger("ids.agent5")


@dataclass
class MetaFeatureSet:
    matrix: np.ndarray
    names: List[str]
    blocks: Dict[str, slice]


def build_meta_features(X: np.ndarray, feature_names: List[str], signature: SignatureOutput, anomaly: AnomalyOutput,
                        temporal: np.ndarray, investigation: np.ndarray, class_names: List[str],
                        investigation_names: List[str]) -> MetaFeatureSet:
    """Concatenate the five evidence blocks into the stacking design matrix."""
    blocks = [
        ("raw_features", X, list(feature_names)),
        ("agent1_signature", signature.proba, [f"a1_p_{c}" for c in class_names]),
        ("agent2_anomaly", np.column_stack([anomaly.score, anomaly.flag.astype(float)]), ["a2_score", "a2_flag"]),
        ("agent3_temporal", temporal, TEMPORAL_FEATURES + CORRELATION_FEATURES + ["a3_drift", "a3_flag"]),
        ("agent4_investigation", investigation, list(investigation_names)),
    ]
    mats, names, spans, start = [], [], {}, 0
    for name, mat, cols in blocks:
        mat = np.asarray(mat, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat[:, None]
        if mat.shape[1] != len(cols):
            raise ValueError(f"Block '{name}' has {mat.shape[1]} columns but {len(cols)} names")
        mats.append(mat)
        names.extend(cols)
        spans[name] = slice(start, start + mat.shape[1])
        start += mat.shape[1]
    M = np.hstack(mats)
    if not np.isfinite(M).all():
        raise ValueError("Non-finite values in meta-feature matrix")
    return MetaFeatureSet(M, names, spans)


@dataclass
class MetaOutput:
    proba: np.ndarray
    pred: np.ndarray
    labels: List[str]
    confidence: np.ndarray


class Agent5_MetaClassifier:
    """Stacking meta-learner producing the final, calibrated attack classification."""

    name = "Agent5_MetaClassifier"

    def __init__(self, class_names: List[str], config: MetaClassifierConfig | None = None) -> None:
        self.cfg = config or MetaClassifierConfig()
        self.class_names = class_names
        self.backend = self._resolve_backend(self.cfg.backend)
        self.model_: Optional[CalibratedClassifierCV] = None
        self.feature_names_: List[str] = []

    @staticmethod
    def _resolve_backend(requested: str) -> str:
        order = {"auto": ["lightgbm", "xgboost", "hist_gb"], "lightgbm": ["lightgbm", "hist_gb"],
                 "xgboost": ["xgboost", "hist_gb"], "hist_gb": ["hist_gb"]}[requested]
        for b in order:
            if b == "hist_gb":
                return b
            try:
                __import__(b)
                return b
            except ImportError:
                logger.debug("%s not installed", b)
        return "hist_gb"

    def _base_estimator(self):
        rs = self.cfg.random_state
        if self.backend == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                  subsample=0.9, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                  class_weight="balanced", random_state=rs, n_jobs=-1, verbose=-1)
        if self.backend == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.9,
                                 colsample_bytree=0.8, reg_lambda=1.0, objective="multi:softprob",
                                 eval_metric="mlogloss", tree_method="hist", random_state=rs, n_jobs=-1)
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                              l2_regularization=1.0, class_weight="balanced",
                                              early_stopping=False, random_state=rs)

    def fit(self, meta: MetaFeatureSet, y: np.ndarray) -> "Agent5_MetaClassifier":
        self.feature_names_ = list(meta.names)
        method = self.cfg.calibration
        if method == "auto":   # isotonic needs enough positives per calibration fold; sigmoid is stabler for rare classes
            min_per_fold = np.bincount(y).astype(float)[np.bincount(y) > 0].min() / self.cfg.calibration_folds
            method = "isotonic" if min_per_fold >= 100 else "sigmoid"
        self.calibration_method_ = method
        self.model_ = CalibratedClassifierCV(self._base_estimator(), method=method, cv=self.cfg.calibration_folds)
        if self.backend == "xgboost":   # XGBoost has no class_weight - use balanced sample weights
            self.model_.fit(meta.matrix, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            self.model_.fit(meta.matrix, y)
        logger.info("[Agent5] %s stacking meta-classifier (%s calibration, %d-fold) fitted on %d x %d meta-features",
                    self.backend, method, self.cfg.calibration_folds, *meta.matrix.shape)
        return self

    def predict(self, meta: MetaFeatureSet) -> MetaOutput:
        if self.model_ is None:
            raise NotFittedError(f"{self.name} is not fitted")
        if list(meta.names) != self.feature_names_:
            raise ValueError("Meta-feature layout differs from the one used in training")
        p = self.model_.predict_proba(meta.matrix)
        proba = np.zeros((len(p), len(self.class_names)))
        proba[:, np.asarray(self.model_.classes_, dtype=int)] = p
        proba /= proba.sum(axis=1, keepdims=True)
        pred = proba.argmax(axis=1)
        return MetaOutput(proba, pred, [self.class_names[i] for i in pred], proba.max(axis=1))
