"""
Data preparation for the 5-Agent IDS (Figure stages 1-10).

Leakage contract
----------------
* ``clean`` is stateless (row-local fixes + exact de-duplication) and therefore
  safe to run on the full capture *before* splitting. De-duplicating before the
  split also prevents identical rows from landing in both train and test.
* Everything that *learns* - IQR fences, imputers, scaler, encoder, feature
  selector, PCA and SMOTE - is fitted on the training split only.
* SMOTE is exposed as a separate ``resample`` call so that callers apply it to
  training folds only (never to validation or test data).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import BENIGN_LABEL, CANONICAL_CLASSES, RAW_LABEL_MAP, NotFittedError, PreprocessingConfig
from mock_telemetry import CATEGORICAL_FEATURES, LABEL_COLUMN, METADATA_COLUMNS, NUMERIC_FEATURES, PORT_SERVICE

logger = logging.getLogger("ids.preprocessing")

# Columns where -1 is a legitimate CICFlowMeter sentinel ("no window advertised")
_SENTINEL_NEGATIVE_OK = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
CLASS_COLUMN = "attack_class"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Variance-stabilising transform for heavy-tailed flow statistics."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def _onehot_encoder() -> OneHotEncoder:
    try:  # scikit-learn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=5)
    except TypeError:  # pragma: no cover - older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


class LabelProcessor:
    """Stage 8 - normalise raw dataset labels and map them to canonical class IDs."""

    _norm_re = re.compile(r"[^a-z0-9_\-]+")

    def __init__(self, classes: Sequence[str] = CANONICAL_CLASSES,
                 label_map: Optional[Dict[str, str]] = None) -> None:
        self.classes_: List[str] = list(classes)
        self.label_map: Dict[str, str] = dict(label_map if label_map is not None else RAW_LABEL_MAP)
        if BENIGN_LABEL not in self.classes_:
            raise ValueError(f"Taxonomy must contain the benign class '{BENIGN_LABEL}'")
        self._index: Dict[str, int] = {c: i for i, c in enumerate(self.classes_)}

    @classmethod
    def normalise(cls, raw: object) -> str:
        s = str(raw).strip().lower().replace("�", " ")
        s = cls._norm_re.sub(" ", s)
        s = re.sub(r"(^|\s)[-_]+(?=\s|$)", " ", s)        # stray dash separators: "web attack - xss"
        return re.sub(r"\s+", " ", s).strip()

    def to_canonical(self, raw: pd.Series) -> pd.Series:
        norm = raw.map(self.normalise)
        mapped = norm.map(self.label_map)
        unknown = norm[mapped.isna() & raw.notna()].unique()
        if len(unknown):
            logger.warning("Dropping %d unknown label value(s): %s", len(unknown), list(unknown)[:10])
        return mapped

    def encode(self, labels: pd.Series | Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self._index[l] for l in labels], dtype=int)
        except KeyError as exc:
            raise ValueError(f"Label {exc} is not part of the canonical taxonomy") from exc

    def decode(self, ids: np.ndarray) -> List[str]:
        return [self.classes_[int(i)] for i in ids]

    @property
    def benign_id(self) -> int:
        return self._index[BENIGN_LABEL]


class SimpleSMOTE:
    """Minimal, dependency-free SMOTE (Chawla et al., 2002) used when imbalanced-learn is absent."""

    def __init__(self, sampling_strategy: Dict[int, int], k_neighbors: int = 5, random_state: int = 42) -> None:
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.rng = np.random.default_rng(random_state)

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_parts, y_parts = [X], [y]
        for cls, target in self.sampling_strategy.items():
            Xc = X[y == cls]
            n_new = int(target) - len(Xc)
            if n_new <= 0 or len(Xc) == 0:
                continue
            if len(Xc) < 2:  # cannot interpolate - fall back to random duplication
                X_parts.append(Xc[self.rng.integers(0, len(Xc), n_new)])
            else:
                k = min(self.k_neighbors, len(Xc) - 1)
                nn = NearestNeighbors(n_neighbors=k + 1).fit(Xc)
                _, neigh = nn.kneighbors(Xc)
                base = self.rng.integers(0, len(Xc), n_new)
                pick = neigh[base, self.rng.integers(1, k + 1, n_new)]
                gap = self.rng.random((n_new, 1))
                X_parts.append(Xc[base] + gap * (Xc[pick] - Xc[base]))
            y_parts.append(np.full(n_new, cls, dtype=y.dtype))
        return np.vstack(X_parts), np.concatenate(y_parts)


@dataclass
class PreparedData:
    """Model-ready view of a data split."""
    X: np.ndarray                 # selected (and optionally PCA-projected) features
    y: Optional[np.ndarray]       # encoded class ids (None at pure inference time)
    frame: pd.DataFrame           # cleaned rows (metadata + raw features) aligned with X


# --------------------------------------------------------------------------- #
# Main preprocessor
# --------------------------------------------------------------------------- #
class NetworkDataPreprocessor:
    """Cleans, imputes, encodes, scales, filters outliers, selects features and resamples."""

    def __init__(self, config: PreprocessingConfig | None = None,
                 numeric_features: Sequence[str] = NUMERIC_FEATURES,
                 categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
                 classes: Sequence[str] = CANONICAL_CLASSES,
                 label_map: Optional[Dict[str, str]] = None) -> None:
        self.cfg = config or PreprocessingConfig()
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.labels = LabelProcessor(classes, label_map)
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.transformed_names_: List[str] = []
        self.selected_idx_: Optional[np.ndarray] = None
        self.selected_names_: List[str] = []
        self.feature_scores_: Optional[pd.DataFrame] = None
        self.pca_: Optional[PCA] = None
        self.iqr_report_: Dict[str, int] = {}

    # ---------------------------------------------------------- stage 1 + 8
    def clean(self, df: pd.DataFrame, require_labels: bool = True) -> pd.DataFrame:
        """Stateless cleaning: header fixes, type coercion, inf/invalid -> NaN, de-dup, label mapping."""
        if df.empty:
            raise ValueError("Received an empty dataframe")
        out = df.copy()
        out.columns = [str(c).strip() for c in out.columns]

        # Auto-fill missing categorical features if absent
        for c in self.categorical_features:
            if c not in out.columns:
                if c == "Service":
                    if "Dst Port" in out.columns:
                        dst_p = pd.to_numeric(out["Dst Port"], errors="coerce").fillna(80).astype(int)
                        out["Service"] = dst_p.map(lambda p: PORT_SERVICE.get(int(p), "other"))
                    else:
                        out["Service"] = "other"
                elif c == "Protocol":
                    out["Protocol"] = "TCP"
                else:
                    out[c] = "other"

        # Auto-fill missing numeric features with NaN (imputed with median later)
        missing_num = [c for c in self.numeric_features if c not in out.columns]
        if len(missing_num) == len(self.numeric_features):
            raise ValueError("Input is missing all required numeric feature columns")
        for c in missing_num:
            out[c] = np.nan

        n0 = len(out)

        for col in self.numeric_features:
            series = out[col]
            if series.dtype == object:
                series = series.replace({"Infinity": np.inf, "-Infinity": -np.inf, "inf": np.inf,
                                         "NaN": np.nan, "nan": np.nan, "": np.nan})
            series = pd.to_numeric(series, errors="coerce").astype(float)
            series = series.replace([np.inf, -np.inf], np.nan)
            if col not in _SENTINEL_NEGATIVE_OK:
                series = series.mask(series < 0)            # negative counters are invalid
            out[col] = series
        for col in self.categorical_features:
            values = out[col].to_numpy(dtype=object)
            cleaned = [np.nan if (pd.isna(v) or str(v).strip() in ("", "nan")) else str(v).strip() for v in values]
            out[col] = pd.Series(cleaned, index=out.index, dtype=object)

        n_invalid = int(out[self.numeric_features].isna().any(axis=1).sum())
        all_nan = out[self.numeric_features].isna().all(axis=1)
        out = out.loc[~all_nan]

        if require_labels:
            if LABEL_COLUMN not in out.columns:
                raise ValueError(f"Training data must contain a '{LABEL_COLUMN}' column")
            out[CLASS_COLUMN] = self.labels.to_canonical(out[LABEL_COLUMN])
            out = out.loc[out[CLASS_COLUMN].notna()]

        dedup_cols = [c for c in out.columns if c != "Flow ID"]
        before = len(out)
        out = out.drop_duplicates(subset=dedup_cols, keep="first")
        n_dups = before - len(out)
        if "Timestamp" in out.columns:
            out = out.sort_values("Timestamp", kind="mergesort")
        out = out.reset_index(drop=True)
        logger.info("Cleaning: %d -> %d rows | %d duplicates removed | %d rows with invalid/missing values "
                    "(imputed later) | %d all-empty rows dropped", n0, len(out), n_dups, n_invalid, int(all_nan.sum()))
        return out

    # --------------------------------------------------------------- stage 10
    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Stratified train/test split preserving class proportions."""
        train, test = train_test_split(df, test_size=self.cfg.test_size, stratify=df[CLASS_COLUMN],
                                       random_state=self.cfg.random_state)
        train = train.sort_values("Timestamp", kind="mergesort") if "Timestamp" in train else train
        test = test.sort_values("Timestamp", kind="mergesort") if "Timestamp" in test else test
        logger.info("Stratified split: train=%d test=%d", len(train), len(test))
        return train.reset_index(drop=True), test.reset_index(drop=True)

    # ---------------------------------------------------------------- stage 5
    def _iqr_filter(self, train: pd.DataFrame) -> pd.DataFrame:
        """Class-conditional 1.5xIQR outlier removal on the training split only.

        Fences are computed per class so that legitimately extreme attack traffic
        (e.g. DDoS packet rates) is not discarded as 'noise' relative to benign.
        """
        k = self.cfg.iqr_multiplier
        keep = np.ones(len(train), dtype=bool)
        self.iqr_report_ = {}
        values = train[self.numeric_features].to_numpy(dtype=float)
        if self.cfg.log_transform:
            values = signed_log1p(values)
        min_violations = max(3, int(0.15 * len(self.numeric_features)))
        for cls, idx in train.groupby(CLASS_COLUMN).indices.items():
            if len(idx) < self.cfg.iqr_min_class_rows:
                self.iqr_report_[cls] = 0
                continue
            v = values[idx]
            q1, q3 = np.nanpercentile(v, 25, axis=0), np.nanpercentile(v, 75, axis=0)
            iqr = q3 - q1
            informative = iqr > 1e-9                         # skip binary / constant columns
            lo, hi = q1 - k * iqr, q3 + k * iqr
            viol = ((v < lo) | (v > hi)) & informative
            score = np.nansum(viol, axis=1)
            candidates = np.where(score >= min_violations)[0]
            cap = int(self.cfg.iqr_max_drop_fraction * len(idx))
            if len(candidates) > cap:
                candidates = candidates[np.argsort(-score[candidates])[:cap]]
            keep[idx[candidates]] = False
            self.iqr_report_[cls] = int(len(candidates))
        logger.info("IQR(%.1fx) outlier filter removed %d training rows: %s", k, int((~keep).sum()), self.iqr_report_)
        return train.loc[keep].reset_index(drop=True)

    # ------------------------------------------------------- stages 2, 3, 4
    def _build_column_transformer(self) -> ColumnTransformer:
        num_steps = [("impute", SimpleImputer(strategy="median"))]
        if self.cfg.log_transform:
            num_steps.append(("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")))
        num_steps.append(("scale", StandardScaler()))
        cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _onehot_encoder())])
        return ColumnTransformer(
            [("num", Pipeline(num_steps), self.numeric_features), ("cat", cat_pipe, self.categorical_features)],
            remainder="drop", verbose_feature_names_out=False,
        )

    # ---------------------------------------------------------- stages 6, 7
    def _select_features(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.cfg.random_state)
        idx = rng.choice(len(X), size=min(len(X), 15_000), replace=False)
        rf = RandomForestClassifier(n_estimators=150, n_jobs=-1, class_weight="balanced_subsample",
                                    min_samples_leaf=2, random_state=self.cfg.random_state)
        rf.fit(X[idx], y[idx])
        rf_imp = rf.feature_importances_
        mi_idx = idx[: min(len(idx), 6_000)]
        mi = mutual_info_classif(X[mi_idx], y[mi_idx], random_state=self.cfg.random_state)
        rf_n = rf_imp / max(rf_imp.sum(), 1e-12)
        mi_n = mi / max(mi.sum(), 1e-12)
        combined = self.cfg.rf_weight * rf_n + (1 - self.cfg.rf_weight) * mi_n
        order = np.argsort(-combined)
        n_sel = min(self.cfg.n_selected_features, X.shape[1])
        self.selected_idx_ = np.sort(order[:n_sel])
        self.selected_names_ = [self.transformed_names_[i] for i in self.selected_idx_]
        self.feature_scores_ = pd.DataFrame({
            "feature": self.transformed_names_, "rf_importance": rf_n, "mutual_info": mi_n, "combined": combined,
            "selected": np.isin(np.arange(X.shape[1]), self.selected_idx_),
        }).sort_values("combined", ascending=False).reset_index(drop=True)
        logger.info("Feature selection (RF importance + MI): kept %d/%d features; top-5: %s", n_sel, X.shape[1],
                    self.feature_scores_["feature"].head(5).tolist())

    # ------------------------------------------------------------ public API
    def fit_transform_train(self, train: pd.DataFrame) -> PreparedData:
        """Fit every learned stage on the training split and return its model-ready form."""
        train = self._iqr_filter(train)
        y = self.labels.encode(train[CLASS_COLUMN])
        self.column_transformer_ = self._build_column_transformer()
        Xt = self.column_transformer_.fit_transform(train)
        self.transformed_names_ = [str(n) for n in self.column_transformer_.get_feature_names_out()]
        self._select_features(Xt, y)
        X = Xt[:, self.selected_idx_]
        if self.cfg.use_pca:
            self.pca_ = PCA(n_components=self.cfg.pca_variance, random_state=self.cfg.random_state).fit(X)
            X = self.pca_.transform(X)
            logger.info("PCA retained %d components (%.1f%% variance)", X.shape[1], 100 * self.cfg.pca_variance)
        return PreparedData(X.astype(np.float32), y, train)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.column_transformer_ is None or self.selected_idx_ is None:
            raise NotFittedError("NetworkDataPreprocessor.transform called before fit_transform_train")
        X = self.column_transformer_.transform(df)[:, self.selected_idx_]
        if self.pca_ is not None:
            X = self.pca_.transform(X)
        return X.astype(np.float32)

    def prepare(self, df: pd.DataFrame) -> PreparedData:
        """Transform an already-cleaned split (labels optional)."""
        y = self.labels.encode(df[CLASS_COLUMN]) if CLASS_COLUMN in df.columns else None
        return PreparedData(self.transform(df), y, df.reset_index(drop=True))

    @property
    def feature_names(self) -> List[str]:
        if self.pca_ is not None:
            return [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
        return list(self.selected_names_)

    # ---------------------------------------------------------------- stage 9
    def resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """SMOTE oversampling of minority classes. Call on TRAINING data/folds only."""
        counts = pd.Series(y).value_counts()
        target = int(self.cfg.smote_target_ratio * counts.max())
        strategy = {int(c): target for c, n in counts.items() if n < target}
        if not strategy:
            return X, y
        min_class_count = int(counts.min())
        k = max(1, min(self.cfg.smote_k_neighbors, min_class_count - 1))
        backend = "built-in"
        sampler = None
        if min_class_count >= 2:
            try:
                from imblearn.over_sampling import SMOTE  # type: ignore
                sampler = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=self.cfg.random_state)
                backend = "imbalanced-learn"
            except Exception:
                sampler = SimpleSMOTE(strategy, k_neighbors=k, random_state=self.cfg.random_state)
                backend = "built-in"
        else:
            sampler = SimpleSMOTE(strategy, k_neighbors=1, random_state=self.cfg.random_state)
            backend = "built-in"

        try:
            Xr, yr = sampler.fit_resample(X, y)
        except Exception:
            sampler = SimpleSMOTE(strategy, k_neighbors=1, random_state=self.cfg.random_state)
            Xr, yr = sampler.fit_resample(X, y)
            backend = "built-in-fallback"

        logger.debug("SMOTE (%s) %d -> %d rows", backend, len(y), len(yr))
        return Xr.astype(np.float32), yr
