"""Data ingestion, schema inspection, and normalization service for the 5-Agent IDS."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure agentic_ids is on sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
AGENTIC_IDS_DIR = ROOT_DIR / "agentic_ids"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(AGENTIC_IDS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTIC_IDS_DIR))

from config import BENIGN_LABEL, CANONICAL_CLASSES, RAW_LABEL_MAP, IDSError, TelemetryConfig
from datasets import SCHEMAS, DatasetSchema, _ALIASES, _PROTO_NAMES, _key
from mock_telemetry import (
    CATEGORICAL_FEATURES,
    LABEL_COLUMN,
    METADATA_COLUMNS,
    NUMERIC_FEATURES,
    PORT_SERVICE,
    MockTelemetryGenerator,
)
from tests.fixtures import make_unsw_like_csv

logger = logging.getLogger("ids.data_service")

# Candidate label column names for auto-detection
LABEL_CANDIDATES = [
    "label", "attack_cat", "attackcat", "class", "target", "attack",
    "classification", "category", "threat", "anomaly", "type"
]


def _clean_column_name(col: str) -> str:
    """Strip whitespace and quotation marks from column name."""
    return str(col).strip().replace("\"", "").replace("'", "")


def resolve_column_aliases(columns: List[str]) -> Dict[str, str]:
    """Map raw column names to canonical names using the normalized alias dictionary."""
    lookup = {alias: canon for canon, aliases in _ALIASES.items() for alias in aliases}
    rename: Dict[str, str] = {}
    taken = set()
    for col in columns:
        clean_col = _clean_column_name(col)
        canon = lookup.get(_key(clean_col))
        if canon and canon not in taken and clean_col != canon:
            rename[col] = canon
            taken.add(canon)
        elif canon:
            taken.add(canon)
    return rename


def detect_label_column(columns: List[str]) -> Optional[str]:
    """Identify the most likely target/label column among candidate headers."""
    lookup = {_key(c): c for c in columns}
    for cand in LABEL_CANDIDATES:
        if cand in lookup:
            return lookup[cand]
    # Check substring matches
    for col in columns:
        k = _key(col)
        for cand in ("label", "attack", "class"):
            if cand in k and len(k) < 25:
                return col
    return None


class DataService:
    """Handles upload parsing, schema validation, data preprocessing, and sample generation."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir or ROOT_DIR / "app" / "data_cache" / "uploads"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir = ROOT_DIR / "sample_data"
        self.sample_dir.mkdir(parents=True, exist_ok=True)

    def save_upload_stream(self, file_content: bytes, filename: str, file_id: str) -> Path:
        """Stream uploaded content to disk safely."""
        ext = Path(filename).suffix.lower()
        if ext not in (".csv", ".parquet", ".pkl", ".gz"):
            ext = ".csv"
        target_path = self.cache_dir / f"{file_id}{ext}"
        target_path.write_bytes(file_content)
        logger.info("Saved upload %s (%d bytes) to %s", filename, len(file_content), target_path)
        return target_path

    def inspect_file(self, file_path: Path) -> Dict[str, Any]:
        """Inspect headers, row counts, memory footprint, and label distribution."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} does not exist.")

        # Read sample or full metadata using polars if available for high speed
        df_sample = None
        total_rows = 0
        try:
            import polars as pl
            if file_path.suffix.lower() == ".parquet":
                lazy = pl.scan_parquet(file_path)
                total_rows = lazy.select(pl.len()).collect().item()
                df_sample = lazy.limit(500).collect().to_pandas()
            else:
                lazy = pl.scan_csv(file_path, ignore_errors=True, truncate_ragged_lines=True)
                total_rows = lazy.select(pl.len()).collect().item()
                df_sample = lazy.limit(500).collect().to_pandas()
        except Exception as exc:
            logger.debug("Polars scan failed, falling back to Pandas: %s", exc)
            if file_path.suffix.lower() == ".parquet":
                df_full = pd.read_parquet(file_path)
                total_rows = len(df_full)
                df_sample = df_full.head(500)
            elif file_path.suffix.lower() in (".pkl", ".pickle"):
                df_full = pd.read_pickle(file_path)
                total_rows = len(df_full)
                df_sample = df_full.head(500)
            else:
                # Count lines quickly
                with open(file_path, "rb") as f:
                    total_rows = sum(1 for _ in f) - 1
                df_sample = pd.read_csv(file_path, nrows=500, low_memory=False, encoding_errors="replace")

        # Clean column names
        raw_cols = list(df_sample.columns)
        clean_cols = [_clean_column_name(c) for c in raw_cols]
        rename_map = resolve_column_aliases(clean_cols)

        # Detect label column
        detected_label = detect_label_column(clean_cols)
        
        # Calculate class distribution if label column is detected
        class_dist: Dict[str, int] = {}
        if detected_label:
            try:
                # Read full label column if not huge, or sample
                if total_rows <= 100_000:
                    try:
                        import polars as pl
                        col_vals = pl.scan_csv(file_path, ignore_errors=True).select(pl.col(detected_label)).collect()[detected_label].to_pandas()
                        class_dist = col_vals.value_counts(dropna=False).head(20).to_dict()
                    except Exception:
                        col_vals = pd.read_csv(file_path, usecols=[detected_label], low_memory=False, encoding_errors="replace")[detected_label]
                        class_dist = col_vals.value_counts(dropna=False).head(20).to_dict()
                else:
                    col_vals = df_sample[detected_label]
                    class_dist = col_vals.value_counts(dropna=False).head(20).to_dict()
                # Format counts as int and strings
                class_dist = {str(k): int(v) for k, v in class_dist.items()}
            except Exception as e:
                logger.warning("Could not compute full class distribution: %s", e)
                class_dist = {str(k): int(v) for k, v in df_sample[detected_label].value_counts().head(10).to_dict().items()}

        numeric_count = sum(1 for c in df_sample.columns if pd.api.types.is_numeric_dtype(df_sample[c]))
        has_timestamp = any("timestamp" in _key(c) or "time" in _key(c) for c in clean_cols)
        has_ip = any("ip" in _key(c) or "addr" in _key(c) for c in clean_cols)
        has_port = any("port" in _key(c) for c in clean_cols)

        return {
            "filename": file_path.name,
            "size_bytes": file_path.stat().st_size,
            "row_count": total_rows,
            "column_count": len(clean_cols),
            "columns": clean_cols,
            "detected_label_column": detected_label,
            "class_distribution": class_dist,
            "numeric_columns_count": numeric_count,
            "metadata_detected": {
                "has_timestamp": has_timestamp,
                "has_ip": has_ip,
                "has_port": has_port
            },
            "canonical_mappings_found": len(rename_map)
        }

    def load_and_sanitize(
        self,
        file_path: Path,
        label_column: Optional[str] = None,
        max_rows: Optional[int] = None
    ) -> Tuple[pd.DataFrame, DatasetSchema]:
        """Load, rename canonical aliases, synthesize missing metadata, and sanitize."""
        file_path = Path(file_path)
        logger.info("Loading and sanitizing %s (label_col=%s, max_rows=%s)", file_path.name, label_column, max_rows)

        if file_path.suffix.lower() in (".pkl", ".pickle"):
            df = pd.read_pickle(file_path)
        elif file_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path, low_memory=False, encoding_errors="replace", skipinitialspace=True)

        if max_rows and max_rows > 0 and len(df) > max_rows:
            df = df.iloc[:max_rows].copy()

        # Clean column names
        df.columns = [_clean_column_name(c) for c in df.columns]
        
        # Apply alias mappings
        rename_map = resolve_column_aliases(list(df.columns))
        if rename_map:
            df = df.rename(columns=rename_map)
        df = df.loc[:, ~df.columns.duplicated()]

        # Resolve target label column
        target_col = label_column or detect_label_column(list(df.columns)) or "Label"
        if target_col in df.columns and target_col != "Label":
            df = df.rename(columns={target_col: "Label"})
        elif "Label" not in df.columns:
            # If completely absent, assign a synthetic benign label
            logger.warning("No label column found; synthesizing 'BENIGN' labels")
            df["Label"] = "BENIGN"

        # Clean non-finite representations globally
        df = df.replace(["Infinity", "-Infinity", "inf", "-inf", np.inf, -np.inf], np.nan)

        # Synthesize missing metadata if not present (ensuring Agent 3 sliding-window works)
        n = len(df)
        if "Timestamp" not in df.columns:
            logger.info("Synthesizing incremental timestamps for %d flows", n)
            base_t = 1600000000.0
            df["Timestamp"] = base_t + np.arange(n, dtype=float) * 0.05
        else:
            if not pd.api.types.is_numeric_dtype(df["Timestamp"]):
                ts = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=True, format="mixed")
                # Fallback any unparseable with sequential timestamps
                null_ts = ts.isna()
                if null_ts.any():
                    ts = ts.fillna(pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n), unit="s"))
                df["Timestamp"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()

        if "Src IP" not in df.columns:
            # Synthesize realistic client IP distribution
            src_hosts = np.random.default_rng(42).integers(2, 250, size=n)
            df["Src IP"] = [f"192.168.1.{h}" for h in src_hosts]

        if "Dst IP" not in df.columns:
            dst_hosts = np.random.default_rng(43).integers(10, 30, size=n)
            df["Dst IP"] = [f"10.0.0.{h}" for h in dst_hosts]

        if "Dst Port" not in df.columns:
            df["Dst Port"] = 80
        else:
            dst_p = pd.to_numeric(df["Dst Port"], errors="coerce")
            df["Dst Port"] = np.nan_to_num(dst_p.to_numpy(dtype=float), nan=80.0, posinf=80.0, neginf=80.0).astype(int)

        if "Src Port" not in df.columns:
            df["Src Port"] = np.random.default_rng(44).integers(1024, 65535, size=n)
        else:
            src_p = pd.to_numeric(df["Src Port"], errors="coerce")
            df["Src Port"] = np.nan_to_num(src_p.to_numpy(dtype=float), nan=49152.0, posinf=49152.0, neginf=49152.0).astype(int)

        if "Flow Duration" not in df.columns:
            df["Flow Duration"] = 1000.0

        if "RST Flag Count" not in df.columns:
            df["RST Flag Count"] = 0.0

        if "Protocol" not in df.columns:
            df["Protocol"] = "TCP"
        else:
            proto = pd.to_numeric(df["Protocol"], errors="coerce")
            if proto.notna().mean() > 0.8:
                df["Protocol"] = proto.map(lambda p: _PROTO_NAMES.get(int(p), f"IP{int(p)}") if pd.notna(p) else "TCP")
            df["Protocol"] = df["Protocol"].fillna("TCP").replace(["", "nan", "NaN"], "TCP")

        if "Service" not in df.columns:
            dst_p = pd.to_numeric(df.get("Dst Port", 80), errors="coerce").fillna(80).astype(int)
            df["Service"] = dst_p.map(lambda p: PORT_SERVICE.get(int(p), "other"))
        else:
            df["Service"] = df["Service"].fillna("other").replace(["", "nan", "NaN"], "other")

        # Ensure canonical numeric features exist (missing will be median-imputed)
        for col in NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = np.nan

        if "Flow ID" not in df.columns:
            df["Flow ID"] = [f"flow-{i:06d}" for i in range(n)]

        # Ensure all numeric columns have inf replaced with NaN
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

        # Detect or select Schema
        schema = SCHEMAS["mock-cicids"]
        # Check if the labels look like UNSW-NB15
        labels_unique = set(df["Label"].dropna().astype(str).unique())
        if any(lbl in ("Exploits", "Fuzzers", "Generic", "Analysis", "Backdoor", "Worms") for lbl in labels_unique):
            schema = SCHEMAS["cic-unsw-nb15"]

        return df, schema

    def ensure_sample_datasets(self) -> Dict[str, Path]:
        """Ensure default high-quality 5,000-flow sample datasets are generated."""
        mock_path = self.sample_dir / "mock_cicids_5k.csv"
        unsw_path = self.sample_dir / "unsw_nb15_5k.csv"

        if not mock_path.exists():
            logger.info("Generating mock CIC-IDS 5,000-flow sample at %s", mock_path)
            gen = MockTelemetryGenerator(TelemetryConfig(n_flows=5000, seed=42))
            df_mock = gen.generate()
            df_mock.to_csv(mock_path, index=False)

        if not unsw_path.exists():
            logger.info("Generating UNSW-NB15 5,000-flow sample at %s", unsw_path)
            make_unsw_like_csv(unsw_path, n_flows=5000, seed=7)

        return {
            "mock-cicids-5k": mock_path,
            "unsw-nb15-5k": unsw_path
        }


# Singleton service
data_service = DataService()
