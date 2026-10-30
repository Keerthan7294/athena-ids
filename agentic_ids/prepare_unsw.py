#!/usr/bin/env python3
"""
Memory-safe preparation of the full CIC-UNSW-NB15 ``CICFlowMeter_out.csv`` (~3.5M flows, 1.8 GB).

Why this step exists
--------------------
Loading every column of 3.5M flows at once does not fit in a free Colab runtime. Naively
downsampling benign traffic *before* Agent 3 runs would also bias its sliding-window
statistics, because benign flows would look sparser than attack flows. So:

1. Pass 1 reads only the 7 stream columns of *all* flows and computes Agent 3's causal
   temporal signature on the complete, time-ordered capture.
2. Pass 2 streams the full CSV in chunks and keeps every attack flow plus a random sample
   of benign flows. Their precomputed full-stream temporal signatures are attached, and
   numeric columns are downcast to float32.
3. The result is written as a pickle that ``main.py --input`` reads directly. The temporal
   features are reused rather than recomputed.

Usage:  python prepare_unsw.py CICFlowMeter_out.csv unsw_prepared.pkl --benign 300000
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import setup_logging
from detection_agents import TEMPORAL_FEATURES, Agent3_BehavioralCorrelator

logger = logging.getLogger("ids.prepare")
_TS_FORMATS = ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S")


def _parse_timestamps(s: pd.Series) -> pd.Series:
    for fmt in _TS_FORMATS:                       # explicit formats are ~50x faster than format="mixed"
        ts = pd.to_datetime(s, format=fmt, errors="coerce")
        if ts.notna().mean() > 0.99:
            return ts
    return pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")


def _is_benign(labels: pd.Series) -> np.ndarray:
    return labels.astype(str).str.strip().str.lower().isin(["0", "0.0", "benign", "normal"]).to_numpy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--benign", type=int, default=300_000, help="Benign flows to keep (all attacks are kept)")
    p.add_argument("--chunksize", type=int, default=400_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    setup_logging()
    t0 = time.perf_counter()

    # ---------------- pass 1: full-stream temporal signature (7 columns only)
    header = pd.read_csv(args.csv, nrows=0, skipinitialspace=True).columns
    norm = {c.strip(): c for c in header}
    need = ["Timestamp", "Src IP", "Dst IP", "Dst Port", "Flow Duration", "RST Flag Count", "Label"]
    missing = [c for c in need if c not in norm]
    if missing:
        logger.error("CSV lacks columns %s", missing)
        return 2
    stream = pd.read_csv(args.csv, usecols=[norm[c] for c in need], skipinitialspace=True, low_memory=False)
    stream.columns = [c.strip() for c in stream.columns]
    logger.info("Pass 1: read %d flows (stream columns only) in %.0fs", len(stream), time.perf_counter() - t0)
    ts = _parse_timestamps(stream["Timestamp"])
    valid = ts.notna().to_numpy()
    stream["Timestamp"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()
    for c in ("Flow Duration", "RST Flag Count", "Dst Port"):
        stream[c] = pd.to_numeric(stream[c], errors="coerce")
    benign = _is_benign(stream["Label"])
    logger.info("Label distribution: %s", stream["Label"].value_counts().to_dict())

    sig = Agent3_BehavioralCorrelator().compute_temporal_signature(stream.loc[valid])
    temporal = np.full((len(stream), len(TEMPORAL_FEATURES)), np.nan, dtype=np.float32)
    temporal[valid] = sig.to_numpy(dtype=np.float32)
    logger.info("Agent 3 temporal signatures computed on the full %d-flow stream (%.0fs elapsed)",
                int(valid.sum()), time.perf_counter() - t0)

    # choose rows: every attack + random benign sample
    rng = np.random.default_rng(args.seed)
    benign_idx = np.where(benign & valid)[0]
    keep_benign = rng.choice(benign_idx, size=min(args.benign, len(benign_idx)), replace=False)
    keep = np.zeros(len(stream), dtype=bool)
    keep[keep_benign] = True
    keep[np.where(~benign & valid)[0]] = True
    epoch = stream["Timestamp"].to_numpy()
    del stream, sig
    logger.info("Keeping %d flows (%d attack + %d benign)", int(keep.sum()), int((keep & ~benign).sum()),
                len(keep_benign))

    # ---------------- pass 2: stream full rows in chunks, keep selected ones
    parts, offset = [], 0
    for chunk in pd.read_csv(args.csv, chunksize=args.chunksize, skipinitialspace=True, low_memory=False):
        n = len(chunk)
        m = keep[offset:offset + n]
        if m.any():
            sub = chunk.loc[m].copy()
            sub.columns = [c.strip() for c in sub.columns]
            sub["Timestamp"] = epoch[offset:offset + n][m]
            sub[TEMPORAL_FEATURES] = temporal[offset:offset + n][m]
            for c in sub.columns:
                if pd.api.types.is_float_dtype(sub[c]):
                    sub[c] = sub[c].astype(np.float32)
            parts.append(sub)
        offset += n
        logger.info("Pass 2: scanned %d / %d rows", offset, len(keep))
    out = pd.concat(parts, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(args.output)
    logger.info("Wrote %d flows x %d columns to %s (%.0f MB) in %.0fs", len(out), out.shape[1], args.output,
                args.output.stat().st_size / 1e6, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
