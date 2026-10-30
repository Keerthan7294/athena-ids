"""
Central configuration, canonical taxonomy and logging for the 5-Agent IDS.

Every tunable used anywhere in the system lives here so that experiments are
reproducible from a single object (``SystemConfig``) that is also persisted
next to the trained artefacts.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Canonical attack taxonomy
# --------------------------------------------------------------------------- #
BENIGN_LABEL: str = "BENIGN"

CANONICAL_CLASSES: Tuple[str, ...] = (
    "BENIGN",
    "DoS",
    "DDoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Infiltration",
    "Botnet",
)

# Raw label strings seen in CIC-IDS2017 / CSE-CIC-IDS2018 / CIC-IoT style
# datasets, mapped (case-insensitively, after normalisation) to canonical classes.
RAW_LABEL_MAP: Dict[str, str] = {
    "benign": "BENIGN",
    "normal": "BENIGN",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "dos-hulk": "DoS",
    "dos-slowloris": "DoS",
    "heartbleed": "DoS",
    "ddos": "DDoS",
    "ddos-loic-http": "DDoS",
    "ddos-loic-udp": "DDoS",
    "ddos-hoic": "DDoS",
    "ddos-syn_flood": "DDoS",
    "ddos-udp_flood": "DDoS",
    "ddos-icmp_flood": "DDoS",
    "portscan": "PortScan",
    "recon-portscan": "PortScan",
    "recon-hostdiscovery": "PortScan",
    "ftp-patator": "BruteForce",
    "ssh-patator": "BruteForce",
    "ftp-bruteforce": "BruteForce",
    "ssh-bruteforce": "BruteForce",
    "dictionarybruteforce": "BruteForce",
    "web attack brute force": "WebAttack",
    "web attack xss": "WebAttack",
    "web attack sql injection": "WebAttack",
    "sqlinjection": "WebAttack",
    "xss": "WebAttack",
    "commandinjection": "WebAttack",
    "infiltration": "Infiltration",
    "infilteration": "Infiltration",  # sic - spelling used in CSE-CIC-IDS2018
    "bot": "Botnet",
    "botnet": "Botnet",
    "mirai-greeth_flood": "Botnet",
}


# --------------------------------------------------------------------------- #
# Config dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class TelemetryConfig:
    n_flows: int = 24_000
    duration_seconds: float = 3_600.0
    seed: int = 7
    # class mix of attack *flows* (benign fills the remainder)
    attack_mix: Dict[str, float] = field(default_factory=lambda: {
        "DoS": 0.085,
        "DDoS": 0.110,
        "PortScan": 0.075,
        "BruteForce": 0.045,
        "WebAttack": 0.025,
        "Infiltration": 0.006,
        "Botnet": 0.020,
    })
    dirty_fraction: float = 0.01          # rows with NaN / inf / negative corruption
    duplicate_fraction: float = 0.01      # exact duplicate rows
    label_noise: float = 0.004            # mislabeled rows (realistic annotation noise)
    hard_benign_fraction: float = 0.15    # benign traffic that mimics attacks (backups, monitoring, automation, crawlers)


@dataclass
class PreprocessingConfig:
    test_size: float = 0.20
    iqr_multiplier: float = 1.5
    iqr_max_drop_fraction: float = 0.10   # never drop more than this share of any class
    iqr_min_class_rows: int = 40          # classes smaller than this are not filtered
    log_transform: bool = True            # signed log1p before scaling (heavy-tailed flow stats)
    n_selected_features: int = 22
    rf_weight: float = 0.5                # weight of RF importance vs mutual information
    use_pca: bool = False
    pca_variance: float = 0.98
    smote_k_neighbors: int = 5
    smote_target_ratio: float = 0.35      # minority classes resampled up to ratio * majority
    random_state: int = 42


@dataclass
class SignatureAgentConfig:
    backend: str = "auto"                 # auto | lightgbm | random_forest
    tune: bool = True
    tuning_iterations: int = 6
    cv_folds: int = 3
    random_state: int = 42


@dataclass
class AnomalyAgentConfig:
    n_estimators: int = 300
    contamination: float = 0.02
    max_samples: str | int = "auto"
    random_state: int = 42


@dataclass
class BehavioralAgentConfig:
    window_seconds: float = 60.0
    drift_quantile: float = 0.985         # benign quantile used as temporal-anomaly threshold


@dataclass
class EvidenceConfig:
    top_k_features: int = 5


@dataclass
class InvestigationConfig:
    kb_top_k: int = 3
    memory_top_k: int = 7
    memory_max_incidents: int = 20_000
    vector_backend: str = "auto"          # auto | faiss | numpy
    embedding_backend: str = "tfidf"      # tfidf | huggingface
    hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Optional LLM reasoning through LangChain. "none" uses the deterministic
    # structured chain-of-thought reasoner (fully offline, reproducible).
    llm_provider: str = field(default_factory=lambda: os.getenv("IDS_LLM_PROVIDER", "none"))
    llm_model: str = field(default_factory=lambda: os.getenv("IDS_LLM_MODEL", ""))
    stix_bundle_path: Optional[str] = field(default_factory=lambda: os.getenv("IDS_ATTACK_STIX"))


@dataclass
class MetaClassifierConfig:
    backend: str = "auto"                 # auto | lightgbm | xgboost | hist_gb
    calibration: str = "auto"             # auto | isotonic | sigmoid
    calibration_folds: int = 3
    oof_folds: int = 5
    random_state: int = 42


@dataclass
class SystemConfig:
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    signature: SignatureAgentConfig = field(default_factory=SignatureAgentConfig)
    anomaly: AnomalyAgentConfig = field(default_factory=AnomalyAgentConfig)
    behavioral: BehavioralAgentConfig = field(default_factory=BehavioralAgentConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    investigation: InvestigationConfig = field(default_factory=InvestigationConfig)
    meta: MetaClassifierConfig = field(default_factory=MetaClassifierConfig)
    output_dir: str = "artifacts"
    n_report_alerts: int = 25

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str))


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"


def setup_logging(level: int = logging.INFO, log_file: Optional[Path] = None) -> None:
    """Configure root logging once (idempotent)."""
    root = logging.getLogger()
    if getattr(root, "_ids_configured", False):
        return
    root.setLevel(level)
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    for h in handlers:
        h.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(h)
    # quieten noisy third-party loggers
    for noisy in ("matplotlib", "faiss", "httpx", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._ids_configured = True  # type: ignore[attr-defined]


class IDSError(RuntimeError):
    """Base exception for pipeline-level failures."""


class NotFittedError(IDSError):
    """Raised when an agent/component is used before ``fit``."""
