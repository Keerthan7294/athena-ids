"""
Dataset schemas and loaders.

Supported sources
-----------------
* ``mock-cicids``   - the built-in telemetry generator (CIC-IDS2017-style taxonomy).
* ``cic-unsw-nb15`` - CIC-UNSW-NB15 (Canadian Institute for Cybersecurity re-extraction of
  UNSW-NB15 with CICFlowMeter). Use ``CICFlowMeter_out.csv``: it carries the flow
  identifiers (Src/Dst IP, ports, Timestamp) that Agent 3's sliding-window tracker
  needs. The balanced ``Data.csv`` / ``Label.csv`` pair has features only and is rejected.
  https://www.unb.ca/cic/datasets/cic-unsw-nb15.html
* ``cicids2017``    - CIC-IDS2017 / CSE-CIC-IDS2018 CICFlowMeter CSVs.

CICFlowMeter versions spell columns differently ("Total Fwd Packets" vs
"Total Fwd Packet" vs "Tot Fwd Pkts", "Init_Win_bytes_forward" vs "FWD Init Win
Bytes"...). Columns are matched on a normalised key (lower-case alphanumerics) and
renamed to the canonical names the agents' explanations use; every other numeric
CICFlowMeter feature is kept as an additional model input.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import BENIGN_LABEL, CANONICAL_CLASSES, RAW_LABEL_MAP, IDSError
from detection_agents import TEMPORAL_FEATURES
from mock_telemetry import CATEGORICAL_FEATURES, LABEL_COLUMN, NUMERIC_FEATURES, PORT_SERVICE

logger = logging.getLogger("ids.datasets")

UNSW_CLASSES: Tuple[str, ...] = ("BENIGN", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                                 "Reconnaissance", "Shellcode", "Worms")
UNSW_LABEL_MAP: Dict[str, str] = {
    "benign": "BENIGN", "normal": "BENIGN", "analysis": "Analysis", "backdoor": "Backdoor", "backdoors": "Backdoor",
    "dos": "DoS", "exploits": "Exploits", "exploit": "Exploits", "fuzzers": "Fuzzers", "fuzzer": "Fuzzers",
    "generic": "Generic", "reconnaissance": "Reconnaissance", "recon": "Reconnaissance", "shellcode": "Shellcode",
    "worms": "Worms", "worm": "Worms",
}
# Used only when the label column is numeric. Order follows the class table on the dataset page;
# VERIFY against the dataset's Readme.txt and override with --label-map if it differs.
UNSW_DEFAULT_NUMERIC_LABELS: Dict[int, str] = {i: c for i, c in enumerate(UNSW_CLASSES)}


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    classes: Tuple[str, ...]
    label_map: Dict[str, str]
    numeric_label_map: Dict[int, str] = field(default_factory=dict)
    numeric_features: Tuple[str, ...] = tuple(NUMERIC_FEATURES)
    categorical_features: Tuple[str, ...] = tuple(CATEGORICAL_FEATURES)
    benign_label: str = BENIGN_LABEL


SCHEMAS: Dict[str, DatasetSchema] = {
    "mock-cicids": DatasetSchema("mock-cicids", CANONICAL_CLASSES, RAW_LABEL_MAP),
    "cicids2017": DatasetSchema("cicids2017", CANONICAL_CLASSES, RAW_LABEL_MAP),
    "cic-unsw-nb15": DatasetSchema("cic-unsw-nb15", UNSW_CLASSES, UNSW_LABEL_MAP, UNSW_DEFAULT_NUMERIC_LABELS),
}

# canonical name -> accepted spellings (compared after normalisation)
_ALIASES: Dict[str, Sequence[str]] = {
    "Flow ID": ["flowid"],
    "Src IP": ["srcip", "sourceip", "srcaddr", "saddr"],
    "Dst IP": ["dstip", "destinationip", "dstaddr", "daddr"],
    "Src Port": ["srcport", "sourceport", "sport"],
    "Dst Port": ["dstport", "destinationport", "dport"],
    "Protocol": ["protocol", "proto"],
    "Service": ["service", "proto_service", "app", "application", "serv"],
    "Timestamp": ["timestamp", "stime", "starttime"],
    "Label": ["label", "attackcat", "class"],
    "Flow Duration": ["flowduration"],
    "Total Fwd Packets": ["totalfwdpackets", "totalfwdpacket", "totfwdpkts", "fwdpackets"],
    "Total Backward Packets": ["totalbackwardpackets", "totalbwdpackets", "totalbwdpacket", "totbwdpkts"],
    "Total Length of Fwd Packets": ["totallengthoffwdpackets", "totallengthoffwdpacket", "totlenfwdpkts",
                                    "fwdpacketslengthtotal"],
    "Total Length of Bwd Packets": ["totallengthofbwdpackets", "totallengthofbwdpacket", "totlenbwdpkts",
                                    "bwdpacketslengthtotal"],
    "Fwd Packet Length Mean": ["fwdpacketlengthmean", "fwdpktlenmean"],
    "Bwd Packet Length Mean": ["bwdpacketlengthmean", "bwdpktlenmean"],
    "Flow Bytes/s": ["flowbytess", "flowbytss"],
    "Flow Packets/s": ["flowpacketss", "flowpktss"],
    "Flow IAT Mean": ["flowiatmean"],
    "Flow IAT Std": ["flowiatstd"],
    "SYN Flag Count": ["synflagcount", "synflagcnt"],
    "ACK Flag Count": ["ackflagcount", "ackflagcnt"],
    "RST Flag Count": ["rstflagcount", "rstflagcnt"],
    "PSH Flag Count": ["pshflagcount", "pshflagcnt"],
    "FIN Flag Count": ["finflagcount", "finflagcnt"],
    "Init_Win_bytes_forward": ["initwinbytesforward", "fwdinitwinbytes", "initfwdwinbyts", "initfwdwinbytes"],
    "Init_Win_bytes_backward": ["initwinbytesbackward", "bwdinitwinbytes", "initbwdwinbyts", "initbwdwinbytes"],
    "Average Packet Size": ["averagepacketsize", "avgpacketsize", "pktsizeavg"],
    "Down/Up Ratio": ["downupratio"],
    "Active Mean": ["activemean"],
    "Idle Mean": ["idlemean"],
}
_PROTO_NAMES = {6: "TCP", 17: "UDP", 1: "ICMP", 0: "HOPOPT"}
_METADATA = ("Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Timestamp")
_NEVER_FEATURES = {"dstport", "srcport", "protocol", "timestamp", "flowid", "label", "attackcat", "class"}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    schema: DatasetSchema


def _resolve_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {alias: canon for canon, aliases in _ALIASES.items() for alias in aliases}
    rename, taken = {}, set()
    for col in df.columns:
        canon = lookup.get(_key(col))
        if canon and canon not in taken and col != canon:
            rename[col] = canon
            taken.add(canon)
        elif canon:
            taken.add(canon)
    if rename:
        logger.info("Normalised %d CICFlowMeter column names (e.g. %s)", len(rename), list(rename.items())[:3])
    df = df.rename(columns=rename)
    return df.loc[:, ~df.columns.duplicated()]


def _map_numeric_labels(df: pd.DataFrame, schema: DatasetSchema, override: Optional[Dict[int, str]]) -> pd.DataFrame:
    mapping = override or schema.numeric_label_map
    if not mapping:
        raise IDSError(f"Numeric labels found but schema '{schema.name}' defines no numeric label map")
    if not override:
        logger.warning("Label column is numeric - assuming mapping %s. Verify against the dataset Readme.txt "
                       "and pass --label-map if it differs.", mapping)
    df[LABEL_COLUMN] = pd.to_numeric(df[LABEL_COLUMN], errors="coerce").map(mapping)
    return df


def load_cicflowmeter_csv(paths: Sequence[Path], schema: DatasetSchema,
                          label_map_override: Optional[Dict[int, str]] = None) -> LoadedDataset:
    """Load one or more CICFlowMeter CSVs and adapt them to the pipeline schema."""
    frames = []
    for p in paths:
        if not Path(p).exists():
            raise IDSError(f"Input file not found: {p}")
        if Path(p).suffix in (".pkl", ".pickle"):           # output of prepare_unsw.py
            frames.append(pd.read_pickle(p))
        else:
            frames.append(pd.read_csv(p, low_memory=False, encoding_errors="replace", skipinitialspace=True))
        logger.info("Read %d rows x %d cols from %s", *frames[-1].shape, Path(p).name)
    df = _resolve_columns(pd.concat(frames, ignore_index=True))

    if LABEL_COLUMN not in df.columns:
        raise IDSError("No label column found (expected 'Label' or 'attack_cat'). For CIC-UNSW-NB15 the balanced "
                       "Data.csv keeps labels in Label.csv - use CICFlowMeter_out.csv instead.")
    missing_meta = [c for c in ("Src IP", "Dst IP", "Dst Port", "Timestamp") if c not in df.columns]
    if missing_meta:
        raise IDSError(f"Input lacks flow identifiers {missing_meta} required by Agent 3 (behavioural correlator). "
                       "For CIC-UNSW-NB15 use CICFlowMeter_out.csv, not Data.csv.")
    if pd.api.types.is_numeric_dtype(df[LABEL_COLUMN]):
        df = _map_numeric_labels(df, schema, label_map_override)

    # timestamps -> epoch seconds
    if not pd.api.types.is_numeric_dtype(df["Timestamp"]):
        ts = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=True, format="mixed")
        bad = int(ts.isna().sum())
        if bad:
            logger.warning("Dropping %d rows with unparseable timestamps", bad)
        df = df.loc[ts.notna()].copy()
        df["Timestamp"] = (ts[ts.notna()] - pd.Timestamp("1970-01-01")).dt.total_seconds()
    df["Dst Port"] = pd.to_numeric(df["Dst Port"], errors="coerce").fillna(-1).astype(int)
    if "Src Port" not in df.columns:
        df["Src Port"] = -1
    if "Flow ID" not in df.columns:
        df["Flow ID"] = [f"flow-{i}" for i in range(len(df))]
    if "Protocol" in df.columns:
        proto = pd.to_numeric(df["Protocol"], errors="coerce")
        if proto.notna().mean() > 0.9:
            df["Protocol"] = proto.map(lambda p: _PROTO_NAMES.get(int(p), f"IP{int(p)}") if pd.notna(p) else np.nan)
    else:
        df["Protocol"] = np.nan
    if "Service" not in df.columns:
        df["Service"] = df["Dst Port"].map(lambda p: PORT_SERVICE.get(int(p), "other"))

    # model inputs: canonical features that exist + every other informative numeric column
    core = [c for c in NUMERIC_FEATURES if c in df.columns]
    absent = [c for c in NUMERIC_FEATURES if c not in df.columns]
    for c in absent:
        df[c] = np.nan
    if absent:
        logger.warning("Canonical features absent from input (dropped by the imputer): %s", absent)
    reserved = set(_METADATA) | {LABEL_COLUMN, "Protocol", "Service"} | set(NUMERIC_FEATURES) | set(TEMPORAL_FEATURES)
    extras = []
    for c in df.columns:
        if c in reserved or _key(c) in _NEVER_FEATURES:
            continue
        col = pd.to_numeric(df[c].replace({"Infinity": np.inf, "inf": np.inf}), errors="coerce")
        if col.notna().mean() > 0.95 and col.replace([np.inf, -np.inf], np.nan).nunique(dropna=True) > 1:
            df[c] = col
            extras.append(c)
    numeric = tuple(core + absent + extras)
    logger.info("Schema '%s': %d numeric features (%d canonical, %d additional CICFlowMeter features)",
                schema.name, len(numeric), len(core), len(extras))
    return LoadedDataset(df, replace(schema, numeric_features=numeric))


def load_label_map(path: Optional[Path]) -> Optional[Dict[int, str]]:
    """JSON file like {"0": "Benign", "1": "Analysis", ...} (values are raw label names)."""
    if path is None:
        return None
    raw = json.loads(Path(path).read_text())
    return {int(k): str(v) for k, v in raw.items()}


def cap_rows(frame: pd.DataFrame, class_col: str, max_rows: int, seed: int = 42) -> pd.DataFrame:
    """Water-filling stratified cap: rare classes are kept whole, large classes are downsampled."""
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame
    counts = frame[class_col].value_counts().sort_values()
    budget, quotas = max_rows, {}
    for i, (cls, n) in enumerate(counts.items()):
        share = budget // (len(counts) - i)
        quotas[cls] = int(min(n, share))
        budget -= quotas[cls]
    parts = [g.sample(n=quotas[c], random_state=seed) if len(g) > quotas[c] else g
             for c, g in frame.groupby(class_col, sort=False)]
    out = pd.concat(parts).sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
    logger.info("Capped dataset %d -> %d rows: %s", len(frame), len(out), quotas)
    return out
