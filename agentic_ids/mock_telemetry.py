"""
Realistic mock network telemetry generator (CICFlowMeter-style flow records).

The generator simulates an enterprise /24 network over a configurable time
horizon with background benign traffic plus *campaign-structured* attacks:

* DoS        - single external attacker, HTTP flood (Hulk) and slow-rate (slowloris)
* DDoS       - hundreds of bot sources flooding one web server (SYN/UDP floods)
* PortScan   - one source sweeping many destination ports with SYN/RST flows
* BruteForce - high-frequency SSH/FTP authentication sessions to one server
* WebAttack  - SQLi / XSS / web brute-force payloads against the web server
* Infiltration - rare, long-lived internal lateral-movement / exfiltration flows
* Botnet     - infected hosts beaconing periodically to a C2 server

Raw labels use the dataset-native strings (e.g. ``"DoS Hulk"``,
``"Web Attack � XSS"``, ``"SSH-Patator"``) so that the label-processing
stage has real work to do, and the output is deliberately *dirty*: NaN/inf
values, ``"Infinity"`` strings, negative counters, duplicate rows, padded column
names and a small amount of annotation noise.
"""
from __future__ import annotations

import ipaddress
import logging
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from config import BENIGN_LABEL, TelemetryConfig

logger = logging.getLogger("ids.telemetry")

# Column names follow CICFlowMeter conventions. Some carry a leading space, exactly
# as in the public CIC CSVs, to exercise header normalisation.
NUMERIC_FEATURES: List[str] = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "SYN Flag Count",
    "ACK Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "FIN Flag Count",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Average Packet Size",
    "Down/Up Ratio",
    "Active Mean",
    "Idle Mean",
]
CATEGORICAL_FEATURES: List[str] = ["Protocol", "Service"]
METADATA_COLUMNS: List[str] = ["Flow ID", "Timestamp", "Src IP", "Src Port", "Dst IP", "Dst Port"]
LABEL_COLUMN = "Label"

PORT_SERVICE = {
    80: "http", 443: "https", 22: "ssh", 21: "ftp", 53: "dns", 445: "smb",
    3389: "rdp", 123: "ntp", 8080: "http-alt", 25: "smtp",
}

_RAW_LABEL_VARIANTS: Dict[str, List[str]] = {
    "BENIGN": ["BENIGN"],
    "DoS": ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"],
    "DDoS": ["DDoS", "DDoS-LOIC-HTTP", "DDOS-HOIC"],
    "PortScan": ["PortScan"],
    "BruteForce": ["SSH-Patator", "FTP-Patator"],
    "WebAttack": ["Web Attack � Brute Force", "Web Attack – XSS", "Web Attack - Sql Injection"],
    "Infiltration": ["Infiltration", "Infilteration"],
    "Botnet": ["Bot"],
}


@dataclass
class _FlowBlock:
    """Container for the base quantities of a batch of flows of one class."""
    label: str
    ts: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    dport: np.ndarray
    proto: np.ndarray
    duration_us: np.ndarray
    fwd_pkts: np.ndarray
    bwd_pkts: np.ndarray
    fwd_len: np.ndarray
    bwd_len: np.ndarray
    syn: np.ndarray
    ack: np.ndarray
    rst: np.ndarray
    psh: np.ndarray
    fin: np.ndarray
    win_fwd: np.ndarray
    win_bwd: np.ndarray
    iat_cv: np.ndarray
    idle_frac: np.ndarray
    raw_labels: np.ndarray


class MockTelemetryGenerator:
    """Generates a self-contained, labelled flow dataset for end-to-end validation."""

    INTERNAL_NET = ipaddress.ip_network("192.168.10.0/24")
    WEB_SERVER = "192.168.10.50"
    AUTH_SERVER = "192.168.10.51"
    C2_SERVER = "205.174.165.73"
    EXTERNAL_ATTACKER = "172.16.0.1"

    def __init__(self, config: TelemetryConfig | None = None) -> None:
        self.cfg = config or TelemetryConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._internal_hosts = [str(h) for h in list(self.INTERNAL_NET.hosts())[1:120]]
        self._external_hosts = [f"{a}.{b}.{c}.{d}" for a, b, c, d in
                                self.rng.integers([23, 1, 1, 1], [223, 255, 255, 254], size=(400, 4))]
        self._bots = [f"{a}.{b}.{c}.{d}" for a, b, c, d in
                      self.rng.integers([31, 1, 1, 1], [200, 255, 255, 254], size=(260, 4))]

    # ------------------------------------------------------------------ utils
    def _ln(self, n: int, median: float, sigma: float) -> np.ndarray:
        """Log-normal draw parameterised by its median."""
        return self.rng.lognormal(np.log(max(median, 1e-9)), sigma, size=n)

    def _campaign_times(self, n: int, n_campaigns: int, span: float, jitter: str = "uniform") -> np.ndarray:
        """Timestamps grouped into ``n_campaigns`` bursts of length ``span`` seconds."""
        horizon = self.cfg.duration_seconds
        starts = self.rng.uniform(0.02 * horizon, horizon - span - 1.0, size=n_campaigns)
        which = self.rng.integers(0, n_campaigns, size=n)
        offs = self.rng.uniform(0, span, size=n) if jitter == "uniform" else self.rng.exponential(span / 4, size=n).clip(0, span)
        return np.sort(starts[which] + offs)

    def _pick(self, pool: List[str], n: int) -> np.ndarray:
        return np.asarray(pool, dtype=object)[self.rng.integers(0, len(pool), size=n)]

    def _labels(self, cls: str, n: int, weights: List[float] | None = None) -> np.ndarray:
        variants = _RAW_LABEL_VARIANTS[cls]
        p = np.asarray(weights, dtype=float) / np.sum(weights) if weights else None
        return np.asarray(variants, dtype=object)[self.rng.choice(len(variants), size=n, p=p)]

    def _flags(self, n: int, p: float) -> np.ndarray:
        return (self.rng.random(n) < p).astype(float)

    # ------------------------------------------------------- class generators
    def _benign(self, n: int) -> _FlowBlock:
        r = self.rng
        services = np.array([80, 443, 53, 22, 445, 21, 3389, 123, 8080, 25])
        p = np.array([0.22, 0.38, 0.17, 0.04, 0.06, 0.02, 0.02, 0.03, 0.04, 0.02])
        dport = services[r.choice(len(services), size=n, p=p)]
        proto = np.where(np.isin(dport, [53, 123]), "UDP", "TCP").astype(object)
        icmp = r.random(n) < 0.01
        proto[icmp] = "ICMP"
        src = self._pick(self._internal_hosts, n)
        internal_dst = np.isin(dport, [445, 3389, 22])
        dst = np.where(internal_dst, self._pick(self._internal_hosts[:30], n), self._pick(self._external_hosts, n))
        dst = np.where(dport == 80, np.where(r.random(n) < 0.35, self.WEB_SERVER, dst), dst)
        dur = self._ln(n, 900_000, 2.0)
        dur[proto == "UDP"] = self._ln(int((proto == "UDP").sum()), 30_000, 1.2)
        fwd = np.maximum(1, np.round(self._ln(n, 9, 1.0)))
        bwd = np.maximum(0, np.round(fwd * self._ln(n, 1.2, 0.6)))
        fwd_len = self._ln(n, 160, 0.9)
        bwd_len = self._ln(n, 620, 1.1)
        bwd_len[dport == 53] = self._ln(int((dport == 53).sum()), 140, 0.4)
        tcp = proto == "TCP"
        return _FlowBlock(
            BENIGN_LABEL, r.uniform(0, self.cfg.duration_seconds, n), src, dst, dport, proto,
            dur, fwd, bwd, fwd_len, bwd_len,
            np.where(tcp, 1.0, 0.0) * self._flags(n, 0.9), np.where(tcp, 1.0, 0.0) * self._flags(n, 0.95),
            self._flags(n, 0.04), np.where(tcp, 1.0, 0.0) * self._flags(n, 0.55), np.where(tcp, 1.0, 0.0) * self._flags(n, 0.7),
            np.where(tcp, r.choice([8192, 29200, 64240, 65535], n), -1).astype(float),
            np.where(tcp, r.choice([28960, 65160, 64240, 5792], n), -1).astype(float),
            self._ln(n, 1.1, 0.5), r.beta(2, 5, n),
            self._labels("BENIGN", n),
        )

    def _benign_hard(self, n: int) -> List[_FlowBlock]:
        """Legitimate traffic that *looks* suspicious - the source of real-world false positives.

        bulk transfers (~exfiltration), monitoring sweeps (~scans / beacons), admin SSH
        automation (~brute force) and crawler bursts (~DoS).
        """
        r = self.rng
        n1, n2, n3 = int(0.3 * n), int(0.25 * n), int(0.2 * n)
        n4 = n - n1 - n2 - n3
        blocks: List[_FlowBlock] = []
        # (a) bulk backups / downloads
        tcp = np.ones(n1)
        blocks.append(_FlowBlock(
            BENIGN_LABEL, r.uniform(0, self.cfg.duration_seconds, n1), self._pick(self._internal_hosts, n1),
            np.where(r.random(n1) < 0.5, self._pick(self._internal_hosts[5:30], n1), self._pick(self._external_hosts, n1)),
            r.choice([443, 445, 22], n1, p=[0.6, 0.3, 0.1]), np.full(n1, "TCP", dtype=object),
            self._ln(n1, 45_000_000, 0.9), np.round(self._ln(n1, 160, 0.9)), np.round(self._ln(n1, 150, 0.9)),
            self._ln(n1, 700, 0.6), self._ln(n1, 1000, 0.5),
            tcp, tcp, self._flags(n1, 0.05), self._flags(n1, 0.85), self._flags(n1, 0.6),
            r.choice([8192, 64240, 65535], n1).astype(float), r.choice([64240, 65535], n1).astype(float),
            self._ln(n1, 1.6, 0.5), r.beta(3, 4, n1), self._labels("BENIGN", n1)))
        # (b) monitoring sweeps (Nagios-like) every ~5 minutes over many hosts/ports
        sweep_starts = np.arange(r.uniform(0, 60), self.cfg.duration_seconds, 300.0)
        ts = sweep_starts[r.integers(0, len(sweep_starts), n2)] + r.uniform(0, 8, n2)
        blocks.append(_FlowBlock(
            BENIGN_LABEL, ts, np.full(n2, "192.168.10.2", dtype=object), self._pick(self._internal_hosts[30:70], n2),
            r.choice([22, 80, 443, 445, 3389, 161, 5666], n2), np.full(n2, "TCP", dtype=object),
            self._ln(n2, 4_000, 1.2), np.round(self._ln(n2, 2, 0.4)).clip(1, None), np.round(self._ln(n2, 2, 0.5)),
            self._ln(n2, 20, 0.8), self._ln(n2, 60, 1.0),
            self._flags(n2, 0.99), self._flags(n2, 0.8), self._flags(n2, 0.45), self._flags(n2, 0.3), self._flags(n2, 0.5),
            r.choice([29200, 64240], n2).astype(float), r.choice([0, 28960, 65160], n2).astype(float),
            self._ln(n2, 0.4, 0.5), r.beta(1, 10, n2), self._labels("BENIGN", n2)))
        # (c) configuration-management SSH automation from an admin host
        ts = np.sort(r.uniform(0, self.cfg.duration_seconds, n3))
        blocks.append(_FlowBlock(
            BENIGN_LABEL, ts, np.full(n3, "192.168.10.3", dtype=object), np.full(n3, self.AUTH_SERVER, dtype=object),
            np.full(n3, 22), np.full(n3, "TCP", dtype=object),
            self._ln(n3, 2_200_000, 0.6), np.round(self._ln(n3, 22, 0.4)), np.round(self._ln(n3, 30, 0.4)),
            self._ln(n3, 85, 0.35), self._ln(n3, 140, 0.4),
            np.ones(n3), np.ones(n3), self._flags(n3, 0.04), self._flags(n3, 0.95), self._flags(n3, 0.9),
            np.full(n3, 64240.0), np.full(n3, 247.0),
            self._ln(n3, 0.9, 0.4), r.beta(2, 5, n3), self._labels("BENIGN", n3)))
        # (d) search-engine crawler bursts against the public web server
        blocks.append(_FlowBlock(
            BENIGN_LABEL, self._campaign_times(n4, 4, 180), self._pick(self._external_hosts[10:16], n4),
            np.full(n4, self.WEB_SERVER, dtype=object), np.full(n4, 80), np.full(n4, "TCP", dtype=object),
            self._ln(n4, 60_000, 1.2), np.round(self._ln(n4, 10, 0.6)).clip(1, None), np.round(self._ln(n4, 12, 0.6)),
            self._ln(n4, 320, 0.5), self._ln(n4, 1000, 0.7),
            np.ones(n4), np.ones(n4), self._flags(n4, 0.05), self._flags(n4, 0.8), self._flags(n4, 0.8),
            np.full(n4, 29200.0), np.full(n4, 28960.0),
            self._ln(n4, 1.4, 0.4), r.beta(2, 6, n4), self._labels("BENIGN", n4)))
        return blocks

    def _dos(self, n: int) -> _FlowBlock:
        r = self.rng
        slow = r.random(n) < 0.3                     # slowloris / slowhttptest share
        ts = self._campaign_times(n, 2, 420)
        src = np.where(r.random(n) < 0.85, self.EXTERNAL_ATTACKER, self._pick(self._external_hosts[:4], n)).astype(object)
        dur = np.where(slow, self._ln(n, 95_000_000, 0.4), self._ln(n, 4_500, 1.0))
        fwd = np.where(slow, np.round(self._ln(n, 6, 0.4)), np.round(self._ln(n, 45, 0.7)))
        bwd = np.where(slow, np.round(self._ln(n, 2, 0.5)), np.round(self._ln(n, 3, 0.8)))
        fwd_len = np.where(slow, self._ln(n, 40, 0.4), self._ln(n, 380, 0.5))
        bwd_len = np.where(slow, self._ln(n, 0.5, 0.5), self._ln(n, 1100, 0.7))
        return _FlowBlock(
            "DoS", ts, src, np.full(n, self.WEB_SERVER, dtype=object), np.full(n, 80), np.full(n, "TCP", dtype=object),
            dur, np.maximum(fwd, 1), np.maximum(bwd, 0), fwd_len, bwd_len,
            self._flags(n, 0.98), self._flags(n, 0.97), self._flags(n, 0.15), self._flags(n, 0.6), self._flags(n, 0.25),
            r.choice([29200, 8192], n).astype(float), np.full(n, 28960.0),
            np.where(slow, self._ln(n, 0.25, 0.3), self._ln(n, 2.4, 0.4)), np.where(slow, r.beta(8, 2, n), r.beta(1, 8, n)),
            np.where(slow, self._labels("DoS", n, [0, 0, 1, 1]), self._labels("DoS", n, [3, 1, 0, 0])),
        )

    def _ddos(self, n: int) -> _FlowBlock:
        r = self.rng
        ts = self._campaign_times(n, 2, 240, jitter="burst")
        udp = r.random(n) < 0.35
        dur = self._ln(n, 1_800, 1.1)
        fwd = np.round(self._ln(n, 60, 0.8))
        return _FlowBlock(
            "DDoS", ts, self._pick(self._bots, n), np.full(n, self.WEB_SERVER, dtype=object),
            np.where(udp, r.integers(1024, 65535, n), 80), np.where(udp, "UDP", "TCP").astype(object),
            dur, np.maximum(fwd, 1), np.round(self._ln(n, 0.6, 1.0)),
            self._ln(n, 70, 0.5), self._ln(n, 30, 1.0),
            np.where(udp, 0, self._flags(n, 0.99)), np.where(udp, 0, self._flags(n, 0.3)), self._flags(n, 0.05),
            self._flags(n, 0.05), self._flags(n, 0.02),
            np.where(udp, -1, r.choice([256, 512, 1024], n)).astype(float), np.where(udp, -1, 0).astype(float),
            self._ln(n, 0.6, 0.6), r.beta(1, 12, n),
            self._labels("DDoS", n, [4, 2, 1]),
        )

    def _portscan(self, n: int) -> _FlowBlock:
        r = self.rng
        ts = self._campaign_times(n, 3, 150)
        slow = r.random(n) < 0.2                      # low-and-slow scans spread over the whole capture
        ts[slow] = r.uniform(0, self.cfg.duration_seconds, int(slow.sum()))
        dport = r.integers(1, 10_000, n)
        common = r.random(n) < 0.25
        dport[common] = r.choice([21, 22, 23, 25, 53, 80, 110, 139, 443, 445, 3306, 3389, 8080], int(common.sum()))
        targets = self._internal_hosts[40:56]
        return _FlowBlock(
            "PortScan", ts, np.where(r.random(n) < 0.9, self.EXTERNAL_ATTACKER, "192.168.10.199").astype(object),
            self._pick(targets, n), dport, np.full(n, "TCP", dtype=object),
            self._ln(n, 60, 1.0), np.round(self._ln(n, 1.2, 0.3)).clip(1, 3), np.round(self._ln(n, 0.8, 0.5)).clip(0, 2),
            self._ln(n, 1.0, 0.6), self._ln(n, 1.5, 0.8),
            self._flags(n, 0.99), self._flags(n, 0.35), self._flags(n, 0.85), self._flags(n, 0.02), self._flags(n, 0.03),
            r.choice([1024, 2048, 29200], n).astype(float), r.choice([0, -1, 65160], n).astype(float),
            self._ln(n, 0.3, 0.5), r.beta(1, 15, n),
            self._labels("PortScan", n),
        )

    def _bruteforce(self, n: int) -> _FlowBlock:
        r = self.rng
        ssh = r.random(n) < 0.55
        ts = self._campaign_times(n, 2, 600)
        return _FlowBlock(
            "BruteForce", ts, np.where(r.random(n) < 0.9, self.EXTERNAL_ATTACKER, self._pick(self._external_hosts[:3], n)).astype(object),
            np.full(n, self.AUTH_SERVER, dtype=object), np.where(ssh, 22, 21), np.full(n, "TCP", dtype=object),
            np.where(ssh, self._ln(n, 2_800_000, 0.35), self._ln(n, 4_200_000, 0.35)),
            np.round(np.where(ssh, self._ln(n, 16, 0.25), self._ln(n, 11, 0.25))),
            np.round(np.where(ssh, self._ln(n, 24, 0.25), self._ln(n, 14, 0.25))),
            np.where(ssh, self._ln(n, 72, 0.2), self._ln(n, 14, 0.25)), np.where(ssh, self._ln(n, 90, 0.2), self._ln(n, 36, 0.25)),
            self._flags(n, 0.99), self._flags(n, 0.99), self._flags(n, 0.05), self._flags(n, 0.95), self._flags(n, 0.9),
            np.full(n, 29200.0), np.where(ssh, 247.0, 227.0),
            self._ln(n, 0.7, 0.25), r.beta(2, 6, n),
            np.where(ssh, "SSH-Patator", "FTP-Patator").astype(object),
        )

    def _webattack(self, n: int) -> _FlowBlock:
        r = self.rng
        ts = self._campaign_times(n, 3, 300)
        return _FlowBlock(
            "WebAttack", ts, np.where(r.random(n) < 0.95, self.EXTERNAL_ATTACKER, self._pick(self._external_hosts[:2], n)).astype(object),
            np.full(n, self.WEB_SERVER, dtype=object), np.full(n, 80), np.full(n, "TCP", dtype=object),
            self._ln(n, 5_500_000, 0.9), np.round(self._ln(n, 7, 0.5)).clip(2, None), np.round(self._ln(n, 5, 0.5)),
            self._ln(n, 420, 0.6), self._ln(n, 900, 0.8),
            self._flags(n, 0.99), self._flags(n, 0.99), self._flags(n, 0.08), self._flags(n, 0.97), self._flags(n, 0.6),
            np.full(n, 29200.0), np.full(n, 235.0),
            self._ln(n, 1.6, 0.4), r.beta(3, 4, n),
            self._labels("WebAttack", n, [5, 2, 1]),
        )

    def _infiltration(self, n: int) -> _FlowBlock:
        r = self.rng
        ts = self._campaign_times(n, 2, 900)
        dport = r.choice([445, 3389, 443, 4444], n, p=[0.4, 0.2, 0.25, 0.15])
        return _FlowBlock(
            "Infiltration", ts, np.where(r.random(n) < 0.8, "192.168.10.8", "192.168.10.25").astype(object),
            np.where(dport == 443, self.C2_SERVER, self._pick(self._internal_hosts[5:30], n)).astype(object),
            dport, np.full(n, "TCP", dtype=object),
            self._ln(n, 40_000_000, 1.1), np.round(self._ln(n, 220, 0.9)), np.round(self._ln(n, 180, 0.9)),
            self._ln(n, 900, 0.5), self._ln(n, 1100, 0.6),
            self._flags(n, 0.95), self._flags(n, 0.99), self._flags(n, 0.1), self._flags(n, 0.9), self._flags(n, 0.5),
            r.choice([8192, 64240], n).astype(float), r.choice([64240, 65535], n).astype(float),
            self._ln(n, 2.0, 0.5), r.beta(4, 3, n),
            self._labels("Infiltration", n, [3, 1]),
        )

    def _botnet(self, n: int) -> _FlowBlock:
        r = self.rng
        infected = ["192.168.10.5", "192.168.10.9", "192.168.10.14", "192.168.10.15", "192.168.10.17"]
        per = int(np.ceil(n / len(infected)))
        ts_list, src_list = [], []
        for host in infected:                       # periodic beaconing, ~30s period with tiny jitter
            start = r.uniform(0, self.cfg.duration_seconds * 0.3)
            period = r.uniform(24, 36)
            t = start + period * np.arange(per) + r.normal(0, 0.6, per)
            ts_list.append(t)
            src_list.extend([host] * per)
        ts = np.concatenate(ts_list)[:n]
        src = np.asarray(src_list[:n], dtype=object)
        order = np.argsort(ts)
        ts, src = np.clip(ts[order], 0, self.cfg.duration_seconds), src[order]
        return _FlowBlock(
            "Botnet", ts, src, np.full(n, self.C2_SERVER, dtype=object), np.full(n, 8080), np.full(n, "TCP", dtype=object),
            self._ln(n, 65_000, 0.4), np.round(self._ln(n, 4, 0.2)), np.round(self._ln(n, 3, 0.2)),
            self._ln(n, 210, 0.2), self._ln(n, 128, 0.25),
            self._flags(n, 0.99), self._flags(n, 0.99), self._flags(n, 0.02), self._flags(n, 0.95), self._flags(n, 0.95),
            np.full(n, 8192.0), np.full(n, 64240.0),
            self._ln(n, 0.5, 0.3), r.beta(2, 8, n),
            self._labels("Botnet", n),
        )

    # -------------------------------------------------------------- assembly
    def _to_frame(self, b: _FlowBlock) -> pd.DataFrame:
        n = len(b.ts)
        r = self.rng
        fwd_pkts = np.maximum(b.fwd_pkts, 1.0)
        bwd_pkts = np.maximum(b.bwd_pkts, 0.0)
        total_pkts = fwd_pkts + bwd_pkts
        tot_fwd = fwd_pkts * b.fwd_len
        tot_bwd = bwd_pkts * b.bwd_len
        dur = np.round(b.duration_us)
        dur_s = dur / 1e6
        with np.errstate(divide="ignore", invalid="ignore"):
            bytes_s = (tot_fwd + tot_bwd) / dur_s          # inf when duration==0 (as in CICFlowMeter)
            pkts_s = total_pkts / dur_s
        iat_mean = dur / np.maximum(total_pkts - 1, 1)
        iat_std = iat_mean * b.iat_cv
        active = dur * (1 - b.idle_frac) / np.maximum(1, np.round(total_pkts / 10))
        idle = dur * b.idle_frac
        sport = r.integers(1024, 65535, n)
        frame = pd.DataFrame({
            "Flow ID": [f"{s}-{d}-{sp}-{dp}-{p}" for s, d, sp, dp, p in zip(b.src, b.dst, sport, b.dport, b.proto)],
            "Timestamp": b.ts,
            "Src IP": b.src, "Src Port": sport, "Dst IP": b.dst, "Dst Port": b.dport.astype(int),
            "Protocol": b.proto,
            "Service": [PORT_SERVICE.get(int(p), "other") for p in b.dport],
            "Flow Duration": dur,
            "Total Fwd Packets": fwd_pkts,
            "Total Backward Packets": bwd_pkts,
            "Total Length of Fwd Packets": np.round(tot_fwd),
            "Total Length of Bwd Packets": np.round(tot_bwd),
            "Fwd Packet Length Mean": b.fwd_len,
            "Bwd Packet Length Mean": np.where(bwd_pkts > 0, b.bwd_len, 0.0),
            "Flow Bytes/s": bytes_s,
            "Flow Packets/s": pkts_s,
            "Flow IAT Mean": iat_mean,
            "Flow IAT Std": iat_std,
            "SYN Flag Count": b.syn,
            "ACK Flag Count": b.ack,
            "RST Flag Count": b.rst,
            "PSH Flag Count": b.psh,
            "FIN Flag Count": b.fin,
            "Init_Win_bytes_forward": b.win_fwd,
            "Init_Win_bytes_backward": b.win_bwd,
            "Average Packet Size": (tot_fwd + tot_bwd) / np.maximum(total_pkts, 1),
            "Down/Up Ratio": np.round(bwd_pkts / fwd_pkts, 3),
            "Active Mean": active,
            "Idle Mean": idle,
            LABEL_COLUMN: b.raw_labels,
        })
        frame["_true_class"] = b.label
        return frame

    def _corrupt(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inject the data-quality problems routinely found in public IDS CSVs."""
        r = self.rng
        n = len(df)
        df = df.copy()
        n_dirty = int(self.cfg.dirty_fraction * n)
        idx = r.choice(n, size=n_dirty, replace=False)
        thirds = np.array_split(idx, 3)
        # (1) NaN gaps in random numeric fields
        for i in thirds[0]:
            col = NUMERIC_FEATURES[r.integers(0, len(NUMERIC_FEATURES))]
            df.at[i, col] = np.nan
        # (2) zero-duration flows -> inf rates, and literal "Infinity" strings
        df.loc[thirds[1], "Flow Duration"] = 0.0
        df.loc[thirds[1], "Flow Bytes/s"] = np.inf
        df["Flow Packets/s"] = df["Flow Packets/s"].astype(object)
        df.loc[thirds[1], "Flow Packets/s"] = "Infinity"
        # (3) negative counters (sensor overflow / parser bugs)
        df.loc[thirds[2], "Flow IAT Mean"] = -1.0
        # missing categorical values
        miss_cat = r.choice(n, size=max(1, n_dirty // 4), replace=False)
        df.loc[miss_cat, "Service"] = np.nan
        # annotation noise: flip a small share of labels to another class' raw label
        n_noise = int(self.cfg.label_noise * n)
        noise_idx = r.choice(n, size=n_noise, replace=False)
        pool = [v for vs in _RAW_LABEL_VARIANTS.values() for v in vs]
        df.loc[noise_idx, LABEL_COLUMN] = r.choice(pool, size=n_noise)
        # exact duplicate records
        n_dup = int(self.cfg.duplicate_fraction * n)
        df = pd.concat([df, df.iloc[r.choice(n, size=n_dup, replace=False)]], ignore_index=True)
        # padded headers as in CIC CSV exports
        df = df.rename(columns={c: f" {c}" for c in ["Flow Duration", "Total Fwd Packets", "Flow IAT Std", "Label"]})
        return df

    def generate(self) -> pd.DataFrame:
        """Return a dirty, time-ordered flow table (one row per flow)."""
        n = self.cfg.n_flows
        builders: Dict[str, Callable[[int], _FlowBlock]] = {
            "DoS": self._dos, "DDoS": self._ddos, "PortScan": self._portscan, "BruteForce": self._bruteforce,
            "WebAttack": self._webattack, "Infiltration": self._infiltration, "Botnet": self._botnet,
        }
        blocks: List[pd.DataFrame] = []
        n_attack = 0
        for cls, frac in self.cfg.attack_mix.items():
            k = max(30, int(frac * n))
            n_attack += k
            blocks.append(self._to_frame(builders[cls](k)))
        n_benign = n - n_attack
        n_hard = int(self.cfg.hard_benign_fraction * n_benign)
        blocks.append(self._to_frame(self._benign(n_benign - n_hard)))
        blocks.extend(self._to_frame(b) for b in self._benign_hard(n_hard))
        df = pd.concat(blocks, ignore_index=True)
        df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
        df["Timestamp"] = df["Timestamp"].round(6)
        df = self._corrupt(df).drop(columns=["_true_class"])
        logger.info("Generated %d raw flow records (%d attack flows before corruption)", len(df), n_attack)
        return df
