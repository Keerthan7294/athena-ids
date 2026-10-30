"""
Detection agents 1-3 of the multi-agent IDS.

* ``Agent1_SignatureDetector``  - supervised multi-class signature model (LightGBM, or a
  tuned Random Forest when LightGBM is unavailable) with leakage-safe tuning (SMOTE is
  applied inside each CV training fold only).
* ``Agent2_AnomalyDetector``    - Isolation Forest fitted on benign-only baselines; emits a
  bounded anomaly score in [-1, 1] (positive = anomalous) and a Normal/Abnormal flag.
* ``Agent3_BehavioralCorrelator`` - causal sliding-window temporal tracker over the flow
  stream (per-source / per-destination behaviour, inter-arrival burst variance,
  connection frequency per destination port) plus correlation of Agent 1/2 alerts
  within the same window; emits a temporal signature vector and a drift score.
"""
from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, ParameterSampler

from config import (AnomalyAgentConfig, BehavioralAgentConfig, NotFittedError, SignatureAgentConfig)

logger = logging.getLogger("ids.agents")

Resampler = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


# =========================================================================== #
# Agent 1 - Signature detection
# =========================================================================== #
@dataclass
class SignatureOutput:
    proba: np.ndarray          # (n, n_classes) class-probability matrix
    pred: np.ndarray           # (n,) encoded class ids
    labels: List[str]          # (n,) class names
    confidence: np.ndarray     # (n,) max class probability


class Agent1_SignatureDetector:
    """Known-attack recogniser. Output: prediction vector, class label, probability confidence."""

    name = "Agent1_SignatureDetector"

    _RF_SPACE = {
        "n_estimators": [200, 300],
        "max_depth": [None, 24, 36],
        "min_samples_leaf": [1, 2, 3],
        "max_features": ["sqrt", 0.4, 0.6],
    }
    _LGBM_SPACE = {
        "n_estimators": [250, 400, 600],
        "learning_rate": [0.03, 0.05, 0.1],
        "num_leaves": [31, 63, 127],
        "min_child_samples": [10, 20, 40],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 0.9, 1.0],
    }

    def __init__(self, n_classes: int, class_names: List[str], config: SignatureAgentConfig | None = None) -> None:
        self.cfg = config or SignatureAgentConfig()
        self.n_classes = n_classes
        self.class_names = class_names
        backend = self.cfg.backend
        if backend == "auto":
            backend = "lightgbm" if _lightgbm_available() else "random_forest"
        if backend == "lightgbm" and not _lightgbm_available():
            logger.warning("LightGBM requested but not installed - falling back to Random Forest")
            backend = "random_forest"
        self.backend = backend
        self.best_params_: Dict[str, object] = {}
        self.model_ = None

    def _make_model(self, params: Dict[str, object]):
        if self.backend == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(objective="multiclass", class_weight="balanced", random_state=self.cfg.random_state,
                                  n_jobs=-1, verbose=-1, subsample_freq=1, **params)
        return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                      random_state=self.cfg.random_state, **params)

    def _default_params(self) -> Dict[str, object]:
        if self.backend == "lightgbm":
            return {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20,
                    "subsample": 0.9, "colsample_bytree": 0.9}
        return {"n_estimators": 250, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"}

    def _full_proba(self, model, X: np.ndarray) -> np.ndarray:
        """Probability matrix aligned to all classes, even if a fold lacked one."""
        p = model.predict_proba(X)
        out = np.zeros((len(X), self.n_classes), dtype=float)
        out[:, np.asarray(model.classes_, dtype=int)] = p
        return out

    def tune(self, X: np.ndarray, y: np.ndarray, resampler: Optional[Resampler]) -> Dict[str, object]:
        """Random search with stratified CV; SMOTE runs inside each training fold only."""
        rng = np.random.default_rng(self.cfg.random_state)
        # tune on a stratified subsample to bound cost
        if len(X) > 9_000:
            keep = []
            for c in np.unique(y):
                idx = np.where(y == c)[0]
                keep.append(rng.choice(idx, size=max(1, int(len(idx) * 9_000 / len(X))) if len(idx) > 30 else len(idx), replace=False))
            sub = np.concatenate(keep)
            X, y = X[sub], y[sub]
        space = self._LGBM_SPACE if self.backend == "lightgbm" else self._RF_SPACE
        candidates = list(ParameterSampler(space, n_iter=self.cfg.tuning_iterations, random_state=self.cfg.random_state))
        candidates.insert(0, self._default_params())
        skf = StratifiedKFold(n_splits=self.cfg.cv_folds, shuffle=True, random_state=self.cfg.random_state)
        best, best_score = candidates[0], -1.0
        for params in candidates:
            scores = []
            for tr, va in skf.split(X, y):
                Xtr, ytr = resampler(X[tr], y[tr]) if resampler else (X[tr], y[tr])
                model = self._make_model(params).fit(Xtr, ytr)
                scores.append(f1_score(y[va], model.predict(X[va]), average="macro"))
            score = float(np.mean(scores))
            logger.debug("tuning %s -> macro-F1 %.4f", params, score)
            if score > best_score:
                best, best_score = params, score
        logger.info("[Agent1] %s tuning: best CV macro-F1=%.4f params=%s", self.backend, best_score, best)
        return best

    def fit(self, X: np.ndarray, y: np.ndarray, resampler: Optional[Resampler] = None) -> "Agent1_SignatureDetector":
        self.best_params_ = self.tune(X, y, resampler) if self.cfg.tune else self._default_params()
        Xr, yr = resampler(X, y) if resampler else (X, y)
        self.model_ = self._make_model(self.best_params_).fit(Xr, yr)
        logger.info("[Agent1] fitted %s on %d rows (%d after SMOTE)", self.backend, len(X), len(Xr))
        return self

    def oof_proba(self, X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]],
                  resampler: Optional[Resampler] = None) -> np.ndarray:
        """Out-of-fold probabilities for stacking (no row is scored by a model that saw it)."""
        params = self.best_params_ or self._default_params()
        oof = np.zeros((len(X), self.n_classes), dtype=float)
        for tr, va in folds:
            Xtr, ytr = resampler(X[tr], y[tr]) if resampler else (X[tr], y[tr])
            oof[va] = self._full_proba(self._make_model(params).fit(Xtr, ytr), X[va])
        return oof

    def output_from_proba(self, proba: np.ndarray) -> SignatureOutput:
        pred = proba.argmax(axis=1)
        return SignatureOutput(proba, pred, [self.class_names[i] for i in pred], proba.max(axis=1))

    def predict(self, X: np.ndarray) -> SignatureOutput:
        if self.model_ is None:
            raise NotFittedError(f"{self.name} is not fitted")
        return self.output_from_proba(self._full_proba(self.model_, X))


# =========================================================================== #
# Agent 2 - Anomaly detection
# =========================================================================== #
@dataclass
class AnomalyOutput:
    score: np.ndarray          # (n,) in [-1, 1]; > 0 means abnormal
    flag: np.ndarray           # (n,) bool, True = Abnormal
    raw: np.ndarray            # (n,) negated IsolationForest decision function

    @property
    def verdict(self) -> List[str]:
        return ["Abnormal" if f else "Normal" for f in self.flag]


class Agent2_AnomalyDetector:
    """Zero-day oriented detector trained exclusively on benign flow baselines."""

    name = "Agent2_AnomalyDetector"

    def __init__(self, config: AnomalyAgentConfig | None = None) -> None:
        self.cfg = config or AnomalyAgentConfig()
        self.model_: Optional[IsolationForest] = None
        self.scale_: float = 1.0

    def _new_model(self) -> IsolationForest:
        return IsolationForest(n_estimators=self.cfg.n_estimators, contamination=self.cfg.contamination,
                               max_samples=self.cfg.max_samples, random_state=self.cfg.random_state, n_jobs=-1)

    def fit(self, X_benign: np.ndarray) -> "Agent2_AnomalyDetector":
        if len(X_benign) < 50:
            raise ValueError("Isolation Forest baseline needs at least 50 benign flows")
        self.model_ = self._new_model().fit(X_benign)
        raw = -self.model_.decision_function(X_benign)
        self.scale_ = float(np.std(raw) * 3 + 1e-9)
        logger.info("[Agent2] Isolation Forest fitted on %d benign flows (score scale %.4f)", len(X_benign), self.scale_)
        return self

    def _from_raw(self, raw: np.ndarray) -> AnomalyOutput:
        return AnomalyOutput(np.tanh(raw / self.scale_), raw > 0, raw)

    def score(self, X: np.ndarray) -> AnomalyOutput:
        if self.model_ is None:
            raise NotFittedError(f"{self.name} is not fitted")
        return self._from_raw(-self.model_.decision_function(X))

    def oof_score(self, X: np.ndarray, y: np.ndarray, benign_id: int,
                  folds: List[Tuple[np.ndarray, np.ndarray]]) -> AnomalyOutput:
        """Out-of-fold anomaly scores: benign rows are never scored by a forest that saw them."""
        raw = np.zeros(len(X), dtype=float)
        for tr, va in folds:
            tr_b = tr[y[tr] == benign_id]
            raw[va] = -self._new_model().fit(X[tr_b]).decision_function(X[va])
        return self._from_raw(raw)


# =========================================================================== #
# Agent 3 - Behavioural / temporal correlation
# =========================================================================== #
TEMPORAL_FEATURES: List[str] = [
    "t_src_conn_count", "t_src_unique_dst_ports", "t_src_port_diversity", "t_src_unique_dsts",
    "t_src_iat_mean", "t_src_iat_cv", "t_src_mean_duration", "t_src_rst_ratio",
    "t_dst_conn_count", "t_dst_unique_srcs", "t_dst_port_freq", "t_src_dst_port_repeat",
]
CORRELATION_FEATURES: List[str] = ["t_src_alert_ratio", "t_src_anomaly_ratio"]

_TEMPORAL_DESCRIPTIONS: Dict[str, str] = {
    "t_src_conn_count": "connections opened by the source in the window",
    "t_src_unique_dst_ports": "distinct destination ports contacted by the source",
    "t_src_port_diversity": "port diversity ratio of the source",
    "t_src_unique_dsts": "distinct destination hosts contacted by the source",
    "t_src_iat_mean": "mean inter-arrival time of the source's connections",
    "t_src_iat_cv": "inter-arrival burst variance (coefficient of variation)",
    "t_src_mean_duration": "mean flow duration of the source",
    "t_src_rst_ratio": "share of the source's flows terminated by RST",
    "t_dst_conn_count": "connections received by the destination host",
    "t_dst_unique_srcs": "distinct sources hitting the destination host",
    "t_dst_port_freq": "connection frequency on the destination port",
    "t_src_dst_port_repeat": "repeated connections from the source to the same service",
}


@dataclass
class BehavioralOutput:
    signature: pd.DataFrame    # (n, d) temporal signature vector (+ alert-correlation features)
    drift_score: np.ndarray    # (n,) in [0, 1); 0.5 == decision threshold
    temporal_flag: np.ndarray  # (n,) bool
    zscores: pd.DataFrame      # robust z-scores vs. the benign behavioural baseline


class Agent3_BehavioralCorrelator:
    """Causal sliding-window behavioural tracker and cross-agent event correlator."""

    name = "Agent3_BehavioralCorrelator"
    REQUIRED = ["Timestamp", "Src IP", "Dst IP", "Dst Port", "Flow Duration", "RST Flag Count"]

    def __init__(self, config: BehavioralAgentConfig | None = None) -> None:
        self.cfg = config or BehavioralAgentConfig()
        self.median_: Optional[pd.Series] = None
        self.mad_: Optional[pd.Series] = None
        self.threshold_: float = 1.0

    @staticmethod
    def describe(feature: str) -> str:
        return _TEMPORAL_DESCRIPTIONS.get(feature, feature)

    # ----------------------------------------------------- stream featuriser
    def compute_temporal_signature(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Causal (past-only) window statistics for every flow, in timestamp order.

        Label-free by construction, so it may be run on a full capture before the
        train/test split exactly as a deployed sensor would observe the stream.
        """
        missing = [c for c in self.REQUIRED if c not in frame.columns]
        if missing:
            raise ValueError(f"{self.name} requires stream metadata columns {missing}")
        W = self.cfg.window_seconds
        order = np.argsort(frame["Timestamp"].to_numpy(dtype=float), kind="mergesort")
        ts = frame["Timestamp"].to_numpy(dtype=float)[order]
        src = frame["Src IP"].astype(str).to_numpy()[order]
        dst = frame["Dst IP"].astype(str).to_numpy()[order]
        dport = frame["Dst Port"].to_numpy()[order]
        dur = np.nan_to_num(frame["Flow Duration"].to_numpy(dtype=float)[order], nan=0.0)
        rst = (np.nan_to_num(frame["RST Flag Count"].to_numpy(dtype=float)[order]) > 0).astype(float)

        n = len(ts)
        out = np.zeros((n, len(TEMPORAL_FEATURES)), dtype=float)

        class _SrcState:
            __slots__ = ("events", "iats", "ports", "dsts", "pairs", "dur_sum", "rst_sum", "iat_sum", "iat_sq", "last_t")

            def __init__(self) -> None:
                self.events: Deque[Tuple[float, object, str, float, float]] = deque()
                self.iats: Deque[float] = deque()
                self.ports: Counter = Counter()
                self.dsts: Counter = Counter()
                self.pairs: Counter = Counter()
                self.dur_sum = self.rst_sum = self.iat_sum = self.iat_sq = 0.0
                self.last_t: Optional[float] = None

        class _DstState:
            __slots__ = ("events", "srcs", "ports")

            def __init__(self) -> None:
                self.events: Deque[Tuple[float, str, object]] = deque()
                self.srcs: Counter = Counter()
                self.ports: Counter = Counter()

        srcs: Dict[str, _SrcState] = defaultdict(_SrcState)
        dsts: Dict[str, _DstState] = defaultdict(_DstState)

        for i in range(n):
            t = ts[i]
            s = srcs[src[i]]
            while s.events and s.events[0][0] < t - W:          # expire source window
                _, p, d, du, r = s.events.popleft()
                s.ports[p] -= 1
                s.dsts[d] -= 1
                s.pairs[(d, p)] -= 1
                if s.ports[p] == 0:
                    del s.ports[p]
                if s.dsts[d] == 0:
                    del s.dsts[d]
                if s.pairs[(d, p)] == 0:
                    del s.pairs[(d, p)]
                s.dur_sum -= du
                s.rst_sum -= r
                if s.iats:
                    gap = s.iats.popleft()
                    s.iat_sum -= gap
                    s.iat_sq -= gap * gap
            if s.last_t is not None and s.events:
                gap = t - s.last_t
                s.iats.append(gap)
                s.iat_sum += gap
                s.iat_sq += gap * gap
            s.last_t = t
            s.events.append((t, dport[i], dst[i], dur[i], rst[i]))
            s.ports[dport[i]] += 1
            s.dsts[dst[i]] += 1
            s.pairs[(dst[i], dport[i])] += 1
            s.dur_sum += dur[i]
            s.rst_sum += rst[i]

            d_ = dsts[dst[i]]
            while d_.events and d_.events[0][0] < t - W:        # expire destination window
                _, so, po = d_.events.popleft()
                d_.srcs[so] -= 1
                d_.ports[po] -= 1
                if d_.srcs[so] == 0:
                    del d_.srcs[so]
                if d_.ports[po] == 0:
                    del d_.ports[po]
            d_.events.append((t, src[i], dport[i]))
            d_.srcs[src[i]] += 1
            d_.ports[dport[i]] += 1

            cnt = len(s.events)
            k = len(s.iats)
            iat_mean = s.iat_sum / k if k else W
            iat_var = max(s.iat_sq / k - iat_mean ** 2, 0.0) if k else 0.0
            out[i] = (
                cnt,
                len(s.ports),
                len(s.ports) / cnt,
                len(s.dsts),
                iat_mean,
                math.sqrt(iat_var) / (iat_mean + 1e-6) if k > 1 else 1.0,
                s.dur_sum / cnt,
                s.rst_sum / cnt,
                len(d_.events),
                len(d_.srcs),
                d_.ports[dport[i]],
                s.pairs[(dst[i], dport[i])],
            )
        sig = np.empty_like(out)
        sig[order] = out                                        # restore caller's row order
        return pd.DataFrame(sig, columns=TEMPORAL_FEATURES, index=frame.index)

    def correlate_events(self, frame: pd.DataFrame, attack_flag: np.ndarray, anomaly_flag: np.ndarray) -> pd.DataFrame:
        """Share of the source's flows in the current window flagged by Agent 1 / Agent 2.

        Ratios (not counts) are used so the feature is invariant to sampling density.
        """
        W = self.cfg.window_seconds
        order = np.argsort(frame["Timestamp"].to_numpy(dtype=float), kind="mergesort")
        ts = frame["Timestamp"].to_numpy(dtype=float)[order]
        src = frame["Src IP"].astype(str).to_numpy()[order]
        a1 = np.asarray(attack_flag, dtype=float)[order]
        a2 = np.asarray(anomaly_flag, dtype=float)[order]
        res = np.zeros((len(ts), 2), dtype=float)
        windows: Dict[str, Deque[Tuple[float, float, float]]] = defaultdict(deque)
        sums: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        for i in range(len(ts)):
            q, sm = windows[src[i]], sums[src[i]]
            while q and q[0][0] < ts[i] - W:
                _, x1, x2 = q.popleft()
                sm[0] -= x1
                sm[1] -= x2
            q.append((ts[i], a1[i], a2[i]))
            sm[0] += a1[i]
            sm[1] += a2[i]
            res[i] = (sm[0] / len(q), sm[1] / len(q))
        out = np.empty_like(res)
        out[order] = res
        return pd.DataFrame(out, columns=CORRELATION_FEATURES, index=frame.index)

    # ------------------------------------------------------- drift modelling
    @staticmethod
    def _stabilise(sig: pd.DataFrame) -> pd.DataFrame:
        return np.log1p(sig[TEMPORAL_FEATURES].clip(lower=0))

    def fit(self, benign_signature: pd.DataFrame) -> "Agent3_BehavioralCorrelator":
        z_in = self._stabilise(benign_signature)
        self.median_ = z_in.median()
        self.mad_ = (z_in - self.median_).abs().median() * 1.4826 + 0.05
        raw = self._drift_raw(self._zscores(benign_signature))
        self.threshold_ = float(np.quantile(raw, self.cfg.drift_quantile))
        logger.info("[Agent3] behavioural baseline fitted on %d benign flows (drift threshold %.3f)",
                    len(benign_signature), self.threshold_)
        return self

    def _zscores(self, sig: pd.DataFrame) -> pd.DataFrame:
        if self.median_ is None or self.mad_ is None:
            raise NotFittedError(f"{self.name} is not fitted")
        return ((self._stabilise(sig) - self.median_) / self.mad_).clip(-12, 12)

    @staticmethod
    def _drift_raw(z: pd.DataFrame) -> np.ndarray:
        return np.sqrt((z.to_numpy() ** 2).mean(axis=1))

    def transform(self, signature: pd.DataFrame) -> BehavioralOutput:
        z = self._zscores(signature)
        raw = self._drift_raw(z)
        drift = raw / (raw + self.threshold_ + 1e-9)
        return BehavioralOutput(signature, drift, raw > self.threshold_, z)
