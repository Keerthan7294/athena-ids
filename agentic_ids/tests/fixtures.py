"""Builds a CIC-UNSW-NB15-shaped CICFlowMeter_out.csv from mock telemetry (schema/plumbing tests only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TelemetryConfig  # noqa: E402
from data_preprocessing import LabelProcessor  # noqa: E402
from mock_telemetry import MockTelemetryGenerator  # noqa: E402

# mock class -> UNSW-NB15 class name (arbitrary pairing; semantics are NOT meant to match)
_TO_UNSW = {"BENIGN": "Benign", "DoS": "DoS", "DDoS": "Generic", "PortScan": "Reconnaissance",
            "BruteForce": "Analysis", "WebAttack": "Exploits", "Infiltration": "Worms", "Botnet": "Backdoor"}
# CICFlowMeter-v4 spellings of the canonical columns
_V4_NAMES = {"Total Fwd Packets": "Total Fwd Packet", "Total Backward Packets": "Total Bwd packets",
             "Total Length of Fwd Packets": "Total Length of Fwd Packet",
             "Total Length of Bwd Packets": "Total Length of Bwd Packet",
             "Init_Win_bytes_forward": "FWD Init Win Bytes", "Init_Win_bytes_backward": "Bwd Init Win Bytes",
             "Src IP": "Src IP", "Dst IP": "Dst IP"}


def make_unsw_like_csv(path: Path, n_flows: int = 6000, numeric_labels: bool = False, seed: int = 3) -> Path:
    df = MockTelemetryGenerator(TelemetryConfig(n_flows=n_flows, seed=seed)).generate()
    df.columns = [c.strip() for c in df.columns]
    canon = LabelProcessor().to_canonical(df["Label"])
    df = df.loc[canon.notna()].copy()
    df["Label"] = canon[canon.notna()].map(_TO_UNSW)
    if numeric_labels:
        order = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
                 "Shellcode", "Worms"]
        df["Label"] = df["Label"].map({c: i for i, c in enumerate(order)})
    rng = np.random.default_rng(seed)
    df["Protocol"] = df["Protocol"].map({"TCP": 6, "UDP": 17, "ICMP": 1})
    base = pd.Timestamp("2015-01-22 09:00:00")
    df["Timestamp"] = (base + pd.to_timedelta(df["Timestamp"], unit="s")).dt.strftime("%d/%m/%Y %I:%M:%S %p")
    df = df.drop(columns=["Service"])
    # extra CICFlowMeter features present in the real export
    df["Fwd Packet Length Max"] = df["Fwd Packet Length Mean"] * rng.uniform(1.0, 2.5, len(df))
    df["Bwd IAT Mean"] = df["Flow IAT Mean"] * rng.uniform(0.5, 1.5, len(df))
    df["CWR Flag Count"] = 0
    df = df.rename(columns=_V4_NAMES)
    df.to_csv(path, index=False)
    return path
