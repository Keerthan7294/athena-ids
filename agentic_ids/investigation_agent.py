"""
Agent 4 - Investigation & Coordination (LLM + RAG + Persistent Memory).

Responsibilities
----------------
1. **RAG** - a local vector index (FAISS when installed, exact NumPy cosine
   otherwise) over MITRE ATT&CK techniques and CVE advisories. Evidence is
   verbalised into a behavioural query and matched against the corpus.
   Embeddings implement LangChain's ``Embeddings`` interface (TF-IDF by default,
   fully offline; HuggingFace sentence-transformers optionally).
2. **Persistent incident memory** - cosine-similarity retrieval over historical
   incident tuples ``(features, label, resolution)``, persisted to disk.
3. **Structured chain-of-thought synthesis** - returns
   (a) the ATT&CK technique ID, (b) an incident-similarity score and
   (c) an explanation narrative with explicit reasoning steps. When an LLM
   provider is configured (``IDS_LLM_PROVIDER`` = anthropic | openai | ollama)
   the synthesis runs through a LangChain prompt -> chat-model chain and is
   validated against retrieved evidence; otherwise a deterministic structured
   reasoner produces the same schema.
4. **Embedding representation** - a dense vector (technique relevance scores +
   similarity-weighted historical label distribution + similarity statistics)
   consumed by Agent 5.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from config import BENIGN_LABEL, InvestigationConfig, NotFittedError
from detection_agents import TEMPORAL_FEATURES
from evidence_correlation import CorrelatedEvidence, EvidenceBatch
from knowledge_base import (CLASS_TECHNIQUE_PRIOR, GENERIC_RESOLUTIONS, RESOLUTION_PLAYBOOK, KnowledgeDocument,
                             ThreatKnowledgeBase)

logger = logging.getLogger("ids.agent4")

try:  # LangChain is optional; the interface is honoured either way.
    from langchain_core.embeddings import Embeddings as _LCEmbeddings  # type: ignore
    _HAS_LANGCHAIN = True
except ImportError:  # pragma: no cover - exercised when langchain is absent
    class _LCEmbeddings:  # type: ignore[no-redef]
        """Stand-in with the same contract as ``langchain_core.embeddings.Embeddings``."""
    _HAS_LANGCHAIN = False


# =========================================================================== #
# Embeddings
# =========================================================================== #
class TfidfEmbeddings(_LCEmbeddings):
    """Offline, deterministic dense embeddings (L2-normalised TF-IDF, uni+bi-grams)."""

    def __init__(self, corpus: Sequence[str]) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                          stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\.\-]+\b")
        self.vectorizer.fit(list(corpus))
        self.dim = len(self.vectorizer.vocabulary_)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.vectorizer.transform(list(texts)).toarray().astype(np.float32)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0].tolist()

    def embed_matrix(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)


class HFEmbeddingsAdapter:
    """Wraps LangChain's HuggingFaceEmbeddings with the ``embed_matrix`` fast path."""

    def __init__(self, model_name: str) -> None:
        from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
        self.inner = HuggingFaceEmbeddings(model_name=model_name)
        self.dim = len(self.inner.embed_query("probe"))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.inner.embed_query(text)

    def embed_matrix(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.inner.embed_documents(list(texts)), dtype=np.float32)


# =========================================================================== #
# Vector index (FAISS or NumPy)
# =========================================================================== #
def _l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class VectorIndex:
    """Cosine-similarity index. FAISS ``IndexFlatIP`` on normalised vectors when available."""

    def __init__(self, dim: int, backend: str = "auto") -> None:
        self.dim = dim
        self._faiss = None
        if backend in ("auto", "faiss"):
            try:
                import faiss  # type: ignore
                self._faiss = faiss.IndexFlatIP(dim)
            except ImportError:
                if backend == "faiss":
                    logger.warning("faiss requested but not installed - using exact NumPy index")
        self.backend = "faiss" if self._faiss is not None else "numpy"
        self._matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return self._matrix.shape[0]

    # FAISS indices are not picklable: persist the matrix and rebuild on load.
    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_faiss"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.backend == "faiss":
            try:
                import faiss  # type: ignore
                self._faiss = faiss.IndexFlatIP(self.dim)
                if len(self._matrix):
                    self._faiss.add(self._matrix)
            except ImportError:
                logger.warning("faiss unavailable on load - VectorIndex falls back to NumPy")
                self.backend = "numpy"

    def add(self, vectors: np.ndarray) -> None:
        v = _l2n(vectors)
        if v.shape[1] != self.dim:
            raise ValueError(f"Vector dim {v.shape[1]} != index dim {self.dim}")
        self._matrix = np.vstack([self._matrix, v])
        if self._faiss is not None:
            self._faiss.add(v)

    def search(self, queries: np.ndarray, k: int, batch_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        if len(self) == 0:
            raise NotFittedError("VectorIndex is empty")
        k = min(k, len(self))
        q = _l2n(queries)
        if self._faiss is not None:
            sims, idx = self._faiss.search(q, k)
            return sims, idx.astype(int)
        sims_out = np.empty((len(q), k), dtype=np.float32)
        idx_out = np.empty((len(q), k), dtype=int)
        for s in range(0, len(q), batch_size):
            S = q[s:s + batch_size] @ self._matrix.T
            part = np.argpartition(-S, k - 1, axis=1)[:, :k]
            ps = np.take_along_axis(S, part, axis=1)
            o = np.argsort(-ps, axis=1)
            idx_out[s:s + batch_size] = np.take_along_axis(part, o, axis=1)
            sims_out[s:s + batch_size] = np.take_along_axis(ps, o, axis=1)
        return sims_out, idx_out


# =========================================================================== #
# Persistent incident memory
# =========================================================================== #
@dataclass
class HistoricalIncident:
    incident_id: str
    label: str
    resolution: str
    similarity: float


class IncidentMemory:
    """Long-term memory of incident tuples ``(features, label, resolution)`` with cosine retrieval."""

    def __init__(self, dim: int, class_names: List[str], backend: str = "auto") -> None:
        self.dim = dim
        self.class_names = class_names
        self.backend = backend
        self.index = VectorIndex(dim, backend)
        self.labels = np.zeros(0, dtype=int)
        self.resolutions: List[str] = []
        self.ids: List[str] = []

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, vectors: np.ndarray, labels: np.ndarray, resolutions: List[str], ids: List[str]) -> None:
        if not (len(vectors) == len(labels) == len(resolutions) == len(ids)):
            raise ValueError("Incident tuple components must be aligned")
        self.index.add(vectors)
        self.labels = np.concatenate([self.labels, np.asarray(labels, dtype=int)])
        self.resolutions.extend(resolutions)
        self.ids.extend(ids)

    def search(self, vectors: np.ndarray, k: int, exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Top-k neighbours. ``exclude[i]`` is a memory row to drop for query i (leave-one-out)."""
        if exclude is None:
            return self.index.search(vectors, k)
        sims, idx = self.index.search(vectors, k + 1)
        keep = idx != np.asarray(exclude)[:, None]
        # drop the self-match if present, else drop the last (k+1-th) neighbour
        drop_last = keep.all(axis=1)
        keep[drop_last, -1] = False
        return sims[keep].reshape(len(vectors), -1), idx[keep].reshape(len(vectors), -1)

    def incidents(self, sims: np.ndarray, idx: np.ndarray) -> List[HistoricalIncident]:
        return [HistoricalIncident(self.ids[j], self.class_names[self.labels[j]], self.resolutions[j], round(float(s), 4))
                for s, j in zip(sims, idx)]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.index._matrix)
        meta = {"dim": self.dim, "class_names": self.class_names, "labels": self.labels.tolist(),
                "resolutions": self.resolutions, "ids": self.ids}
        (directory / "incidents.json").write_text(json.dumps(meta))
        logger.info("[Agent4] persisted %d incidents to %s", len(self), directory)

    @classmethod
    def load(cls, directory: Path, backend: str = "auto") -> "IncidentMemory":
        meta = json.loads((directory / "incidents.json").read_text())
        mem = cls(meta["dim"], meta["class_names"], backend)
        mem.add(np.load(directory / "vectors.npy"), np.asarray(meta["labels"]), meta["resolutions"], meta["ids"])
        return mem


# =========================================================================== #
# Evidence verbaliser (evidence -> retrieval query)
# =========================================================================== #
_FEATURE_PHRASES: Dict[str, Tuple[str, str]] = {   # feature -> (phrase if above baseline, phrase if below)
    "Flow Packets/s": ("high packet rate flood volumetric traffic", "low packet rate slow"),
    "Flow Bytes/s": ("high byte rate bandwidth exhaustion", "low byte rate slow rate connection"),
    "Flow Duration": ("long-lived persistent connection slow long sessions", "very short flows probes"),
    "Total Fwd Packets": ("many forward packets", "single packet probes"),
    "Total Backward Packets": ("bidirectional traffic large responses", "no response rejected connections"),
    "Total Length of Fwd Packets": ("large request payload", "tiny packets"),
    "Total Length of Bwd Packets": ("large data transfer exfiltration", "tiny packets no response"),
    "Fwd Packet Length Mean": ("large request payload injection", "tiny packets"),
    "Bwd Packet Length Mean": ("large responses", "tiny packets"),
    "Flow IAT Mean": ("idle keep-alive slow rate connection", "high packet rate burst"),
    "Flow IAT Std": ("irregular timing bursts", "regular timing"),
    "SYN Flag Count": ("syn flood half-open connections syn probes", "established sessions"),
    "ACK Flag Count": ("established sessions", "half-open connections syn flood"),
    "RST Flag Count": ("connection resets rejected probes closed ports", "graceful close"),
    "PSH Flag Count": ("interactive data push", "no payload"),
    "FIN Flag Count": ("graceful close", "abrupt termination"),
    "Init_Win_bytes_forward": ("large tcp window", "small tcp window scanning tool"),
    "Init_Win_bytes_backward": ("server window advertised", "no response rejected connections"),
    "Average Packet Size": ("large packets data transfer", "tiny packets"),
    "Down/Up Ratio": ("large responses", "one-way traffic flood"),
    "Active Mean": ("long active periods", "short active periods"),
    "Idle Mean": ("idle keep-alive slow rate connection", "continuous traffic"),
}
_SERVICE_PHRASES: Dict[str, str] = {
    "ssh": "authentication service ssh ftp login", "ftp": "authentication service ssh ftp login",
    "smb": "remote services smb rdp lateral movement port 445", "rdp": "remote services smb rdp lateral movement port 3389",
    "http": "http port 80 web service", "https": "outbound https", "http-alt": "non-standard port command and control",
    "dns": "dns udp", "ntp": "udp ntp", "other": "uncommon port",
}
_TEMPORAL_PHRASES: Dict[str, Tuple[str, str]] = {
    "t_src_conn_count": ("high connection frequency burst", "isolated connection"),
    "t_src_unique_dst_ports": ("many distinct destination ports scanned service discovery", "single service"),
    "t_src_port_diversity": ("many distinct destination ports scanned", "repeated connection attempts same service"),
    "t_src_unique_dsts": ("many distinct destination hosts contacted by the source", "single destination host"),
    "t_src_iat_mean": ("sparse connections over time", "high connection frequency burst"),
    "t_src_iat_cv": ("irregular bursts", "periodic beaconing regular interval regular timing"),
    "t_src_mean_duration": ("long sessions", "very short flows"),
    "t_src_rst_ratio": ("rejected connections closed ports", "accepted connections"),
    "t_dst_conn_count": ("destination receiving flood of connections", "quiet destination"),
    "t_dst_unique_srcs": ("many distributed sources botnet distributed denial", "single source"),
    "t_dst_port_freq": ("destination receiving flood of connections on one port", "rarely used service"),
    "t_src_dst_port_repeat": ("repeated connection attempts same service password guessing", "single attempt"),
}
_CLASS_PHRASES: Dict[str, str] = {
    "BENIGN": "normal business traffic", "DoS": "denial of service resource exhaustion single source",
    "DDoS": "distributed denial of service flood botnet", "PortScan": "port scanning service discovery",
    "BruteForce": "brute force password guessing", "WebAttack": "web application injection exploit",
    "Infiltration": "lateral movement exfiltration internal compromise", "Botnet": "botnet command and control beaconing",
    "Analysis": "probing analysis port scan spam html penetration", "Backdoor": "backdoor remote access channel",
    "Exploits": "exploit vulnerable service payload", "Fuzzers": "fuzzing malformed randomised input crash",
    "Generic": "attack against block cipher encryption", "Reconnaissance": "reconnaissance scanning information gathering",
    "Shellcode": "shellcode payload execution", "Worms": "worm self-propagation lateral movement",
}


class EvidenceVerbaliser:
    """Turns numeric evidence into a behavioural description usable as a retrieval query."""

    def __init__(self, feature_names: List[str], class_names: List[str], z_threshold: float = 1.5,
                 tz_threshold: float = 2.0) -> None:
        self.feature_names = feature_names
        self.class_names = class_names
        self.z_threshold = z_threshold
        self.tz_threshold = tz_threshold

    def _feature_phrase(self, name: str, z: float) -> Optional[str]:
        if abs(z) < self.z_threshold:
            return None
        if name in _FEATURE_PHRASES:
            return _FEATURE_PHRASES[name][0 if z > 0 else 1]
        for cat in ("Service_", "Protocol_"):
            if name.startswith(cat) and z > 0:
                val = name[len(cat):].lower()
                return _SERVICE_PHRASES.get(val, f"{val} traffic")
        return None

    def verbalise_batch(self, batch: EvidenceBatch) -> List[str]:
        tz = batch.behavior.zscores[TEMPORAL_FEATURES].to_numpy()
        top_t = np.argsort(-np.abs(tz), axis=1)[:, :3]
        services = batch.frame["Service"].astype(str).str.lower().to_numpy() if "Service" in batch.frame else None
        texts: List[str] = []
        for i in range(len(batch)):
            parts: List[str] = []
            for j, z in zip(batch.divergent_idx[i], batch.divergent_z[i]):
                ph = self._feature_phrase(self.feature_names[int(j)], float(z))
                if ph:
                    parts.append(ph)
            for j in top_t[i]:
                z = tz[i, j]
                if abs(z) >= self.tz_threshold:
                    parts.append(_TEMPORAL_PHRASES[TEMPORAL_FEATURES[j]][0 if z > 0 else 1])
            if services is not None and services[i] in _SERVICE_PHRASES:
                parts.append(_SERVICE_PHRASES[services[i]])
            if batch.anomaly.flag[i]:
                parts.append("anomalous deviation from benign baseline")
            hint = batch.signature.labels[i]
            if batch.signature.confidence[i] >= 0.5:
                parts.append(_CLASS_PHRASES.get(hint, hint))
            texts.append(". ".join(parts) if parts else "normal business traffic")
        return texts


# =========================================================================== #
# Investigation report + reasoners
# =========================================================================== #
@dataclass
class InvestigationReport:
    flow_id: str
    technique_id: str
    technique_name: str
    tactic: str
    technique_confidence: float
    incident_similarity: float
    hypothesis_class: str
    narrative: str
    reasoning_steps: List[str]
    retrieved_knowledge: List[Dict[str, Any]]
    similar_incidents: List[Dict[str, Any]]
    related_cves: List[Dict[str, str]]
    recommended_response: str
    reasoner: str = "structured-cot"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class _InvestigationContext:
    evidence: CorrelatedEvidence
    query: str
    retrieved: List[Tuple[KnowledgeDocument, float]]
    incidents: List[HistoricalIncident]
    class_proba: Dict[str, float]
    memory_distribution: Dict[str, float]
    technique_similarity: Dict[str, float] = field(default_factory=dict)


class StructuredCoTReasoner:
    """Deterministic structured chain-of-thought: observe -> retrieve -> recall -> reconcile -> conclude."""

    W_RAG, W_CLASS, W_MEMORY = 0.40, 0.40, 0.20

    def __init__(self, kb: ThreatKnowledgeBase) -> None:
        self.kb = kb

    def _rank_techniques(self, ctx: _InvestigationContext, hypothesis: str) -> List[Tuple[str, float]]:
        """Rank ATT&CK techniques consistent with the hypothesised class.

        Candidates are restricted to the techniques mapped to the hypothesis class, so the
        reported technique can never contradict the final classification (e.g. a Backdoor
        alert mapped to a DoS technique). Retrieval similarity only orders those candidates.
        Classes without a mapping fall back to retrieval + probability-weighted priors.
        """
        sims = ctx.technique_similarity
        prior = CLASS_TECHNIQUE_PRIOR.get(hypothesis, {})
        if prior:
            cand_max = max((sims.get(t, 0.0) for t in prior), default=0.0) or 1.0
            mem_w = ctx.memory_distribution.get(hypothesis, 0.0)
            scores = [(t, (0.55 * w + 0.45 * sims.get(t, 0.0) / cand_max) * (0.8 + 0.2 * mem_w))
                      for t, w in prior.items()]
            return sorted(scores, key=lambda x: -x[1])
        rag_max = max(sims.values(), default=0.0) or 1.0
        candidates = {d.doc_id for d in self.kb.techniques}
        scores = []
        for tid in candidates:
            class_support = sum(p * CLASS_TECHNIQUE_PRIOR.get(c, {}).get(tid, 0.0) for c, p in ctx.class_proba.items())
            score = self.W_RAG * sims.get(tid, 0.0) / rag_max + self.W_CLASS * class_support
            scores.append((tid, score))
        return sorted(scores, key=lambda x: -x[1])

    def synthesise(self, ctx: _InvestigationContext) -> InvestigationReport:
        ev = ctx.evidence
        md = ev.metadata
        hypothesis = max(ctx.class_proba, key=ctx.class_proba.get)
        p_h = ctx.class_proba[hypothesis]
        top_inc = ctx.incidents[0] if ctx.incidents else None
        inc_sim = top_inc.similarity if top_inc else 0.0
        agree = sum(1 for i in ctx.incidents if i.label == hypothesis)

        # Step 1 - observations
        div = ", ".join(f"{f.feature} {f.direction} baseline (z={f.z_score:+.1f})" for f in ev.top_divergent_features[:3])
        temp = ", ".join(f"{t['description']} (z={t['robust_z']:+.1f})" for t in ev.top_temporal_deviations[:2])
        step1 = (f"Observation: flow {md.get('Src IP')}:{md.get('Src Port')} -> {md.get('Dst IP')}:{md.get('Dst Port')}"
                 f"/{md.get('Protocol')} ({md.get('Service')}). Signature agent: {ev.rf_label} (p={ev.rf_conf:.2f}); "
                 f"anomaly agent: {'Abnormal' if ev.iforest_flag else 'Normal'} (score={ev.iforest_score:+.2f}); "
                 f"behavioural agent: drift={ev.drift_score:.2f}{' [temporal anomaly]' if ev.temporal_anomaly_flag else ''}. "
                 f"Divergent features: {div or 'none'}. Temporal deviations: {temp or 'none'}.")
        # Step 2 - knowledge retrieval
        kn = ", ".join(f"{d.doc_id} {d.title} ({s:.2f})" for d, s in ctx.retrieved[:3])
        step2 = f"Knowledge retrieval (ATT&CK/CVE) for query '{ctx.query[:140]}': {kn or 'no relevant documents'}."
        # Step 3 - memory
        if top_inc:
            step3 = (f"Incident memory: {agree}/{len(ctx.incidents)} nearest historical incidents are {hypothesis}; "
                     f"closest {top_inc.incident_id} ({top_inc.label}, cosine={inc_sim:.3f}) was resolved by: "
                     f"{top_inc.resolution}")
        else:
            step3 = "Incident memory: no historical precedent available."
        # Step 4 - cross-agent consistency
        n_flag = len(ev.agents_flagging)
        conflicts = []
        if hypothesis != BENIGN_LABEL and not ev.iforest_flag:
            conflicts.append("anomaly agent sees the flow as within benign volume envelope (consistent with a "
                             "low-and-slow or signature-only pattern)")
        if hypothesis == BENIGN_LABEL and n_flag:
            conflicts.append(f"{', '.join(ev.agents_flagging)} raised flags not supported by the classifier")
        if ev.rf_label != hypothesis:
            conflicts.append(f"signature agent proposed {ev.rf_label}, overridden by fused evidence")
        step4 = (f"Cross-agent consistency: {n_flag}/3 detection agents flagged the flow"
                 + (f"; conflicts: {'; '.join(conflicts)}." if conflicts else "; no conflicts."))

        if hypothesis == BENIGN_LABEL:
            tid, tname, tactic, tconf = "N/A", "No adversary technique (benign)", "N/A", float(p_h)
        else:
            ranked = self._rank_techniques(ctx, hypothesis)
            tid, tconf = ranked[0]
            doc = self.kb.get(tid)
            tname, tactic = (doc.title, doc.tactic) if doc else (tid, "Unknown")
        cves = [{"cve_id": d.doc_id, "title": d.title} for d in self.kb.cves_for_class(hypothesis)
                if any(d.doc_id == r.doc_id for r, _ in ctx.retrieved)] or \
               [{"cve_id": d.doc_id, "title": d.title} for d in self.kb.cves_for_class(hypothesis)[:2]]
        step5 = (f"Conclusion: {hypothesis} (p={p_h:.2f})" +
                 (f" mapped to ATT&CK {tid} {tname} [{tactic}]." if tid != "N/A" else " - no ATT&CK mapping required."))

        if hypothesis == BENIGN_LABEL:
            narrative = (f"Why BENIGN? The flow stays within learned benign behaviour (anomaly score "
                         f"{ev.iforest_score:+.2f}, drift {ev.drift_score:.2f}) and its nearest historical incidents "
                         f"were closed as benign (similarity {inc_sim:.2f}).")
        else:
            drivers = [f.feature for f in ev.top_divergent_features[:2]] + \
                      [t["description"] for t in ev.top_temporal_deviations[:1]]
            if top_inc is None:
                precedent = "no comparable historical incident is on record"
            elif top_inc.label == hypothesis:
                precedent = (f"the closest historical incident ({top_inc.label}, similarity {inc_sim:.2f}) "
                             f"supports the assessment")
            else:
                precedent = (f"historical precedent is mixed: the closest past incident was {top_inc.label} "
                             f"(similarity {inc_sim:.2f}) and {agree}/{len(ctx.incidents)} nearest incidents "
                             f"were {hypothesis}")
            narrative = (f"Why {hypothesis}? {', '.join(drivers)} deviate strongly from the benign baseline, "
                         f"consistent with the network indicators of {tid} {tname}. {n_flag} of 3 detection agents "
                         f"flagged the flow{' (signature match)' if ev.rf_label == hypothesis else ''}, and "
                         f"{precedent}.")
        response = top_inc.resolution if (top_inc and top_inc.label == hypothesis) else \
            RESOLUTION_PLAYBOOK.get(hypothesis, GENERIC_RESOLUTIONS)[0]
        return InvestigationReport(
            flow_id=ev.flow_id, technique_id=tid, technique_name=tname, tactic=tactic,
            technique_confidence=round(float(min(tconf, 1.0)), 4), incident_similarity=round(float(inc_sim), 4),
            hypothesis_class=hypothesis, narrative=narrative, reasoning_steps=[step1, step2, step3, step4, step5],
            retrieved_knowledge=[{"doc_id": d.doc_id, "title": d.title, "kind": d.kind, "score": round(float(s), 4)}
                                 for d, s in ctx.retrieved],
            similar_incidents=[asdict(i) for i in ctx.incidents],
            related_cves=cves, recommended_response=response,
        )


_COT_SYSTEM = """You are a SOC Tier-3 investigator inside a multi-agent intrusion detection system.
Reason step by step using ONLY the supplied evidence, retrieved knowledge and historical incidents:
1. Observation - summarise the decisive telemetry.
2. Knowledge - which retrieved ATT&CK techniques/CVEs match the indicators and why.
3. Memory - what similar past incidents and their resolutions imply.
4. Consistency - reconcile agreement/conflict between detection agents.
5. Conclusion - final hypothesis and ATT&CK technique.
Return ONLY a JSON object with keys: technique_id (must be one of the candidate technique IDs or "N/A" for benign),
reasoning_steps (array of 5 strings), narrative (2-3 sentences beginning with "Why <class>?"),
recommended_response (one sentence)."""

_COT_HUMAN = """Hypothesis class probabilities: {class_proba}
Correlated evidence (JSON): {evidence}
Retrieved knowledge: {knowledge}
Candidate ATT&CK techniques: {candidates}
Similar historical incidents: {incidents}"""


class LangChainLLMReasoner:
    """LLM-backed chain-of-thought synthesis via LangChain (prompt | chat model | JSON parse)."""

    _DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini", "ollama": "llama3.1"}

    def __init__(self, provider: str, model: str, kb: ThreatKnowledgeBase, fallback: StructuredCoTReasoner) -> None:
        from langchain_core.prompts import ChatPromptTemplate  # type: ignore
        self.kb = kb
        self.fallback = fallback
        model = model or self._DEFAULT_MODELS.get(provider, "")
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # type: ignore
            llm = ChatAnthropic(model=model, temperature=0, max_tokens=1200)
        elif provider == "openai":
            from langchain_openai import ChatOpenAI  # type: ignore
            llm = ChatOpenAI(model=model, temperature=0)
        elif provider == "ollama":
            from langchain_community.chat_models import ChatOllama  # type: ignore
            llm = ChatOllama(model=model, temperature=0)
        else:
            raise ValueError(f"Unsupported LLM provider '{provider}'")
        self.chain = ChatPromptTemplate.from_messages([("system", _COT_SYSTEM), ("human", _COT_HUMAN)]) | llm
        self.name = f"langchain:{provider}:{model}"

    @staticmethod
    def _parse(text: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("LLM response contained no JSON object")
        return json.loads(match.group(0))

    def synthesise(self, ctx: _InvestigationContext) -> InvestigationReport:
        base = self.fallback.synthesise(ctx)          # grounded scores, retrieval and memory are never LLM-generated
        hypothesis = base.hypothesis_class
        candidates = list(CLASS_TECHNIQUE_PRIOR.get(hypothesis, {})) + \
            [d.doc_id for d, _ in ctx.retrieved if d.kind == "attack-technique"]
        try:
            msg = self.chain.invoke({
                "class_proba": json.dumps({k: round(v, 3) for k, v in ctx.class_proba.items()}),
                "evidence": json.dumps(ctx.evidence.as_dict(), default=str),
                "knowledge": json.dumps(base.retrieved_knowledge),
                "candidates": json.dumps(sorted(set(candidates))),
                "incidents": json.dumps(base.similar_incidents[:5]),
            })
            out = self._parse(getattr(msg, "content", str(msg)))
            tid = str(out.get("technique_id", base.technique_id))
            if tid != "N/A" and tid not in candidates:
                raise ValueError(f"LLM proposed ungrounded technique {tid}")
            doc = self.kb.get(tid)
            steps = [str(s) for s in out.get("reasoning_steps", [])][:5] or base.reasoning_steps
            base.technique_id = tid
            if doc:
                base.technique_name, base.tactic = doc.title, doc.tactic
            base.reasoning_steps = steps
            base.narrative = str(out.get("narrative") or base.narrative)
            base.recommended_response = str(out.get("recommended_response") or base.recommended_response)
            base.reasoner = self.name
        except Exception as exc:  # network errors, malformed JSON, ungrounded output
            logger.warning("[Agent4] LLM synthesis failed (%s) - using structured reasoner", exc)
        return base


# =========================================================================== #
# Agent 4
# =========================================================================== #
class Agent4_InvestigationCoordinator:
    """RAG + persistent memory + structured CoT investigator."""

    name = "Agent4_InvestigationCoordinator"

    def __init__(self, class_names: List[str], benign_id: int, feature_names: List[str],
                 config: InvestigationConfig | None = None, memory_dir: Optional[Path] = None) -> None:
        self.cfg = config or InvestigationConfig()
        self.class_names = class_names
        self.benign_id = benign_id
        self.feature_names = feature_names
        self.memory_dir = memory_dir
        self.kb = ThreatKnowledgeBase()
        if self.cfg.stix_bundle_path:
            self.kb.extend_from_stix(self.cfg.stix_bundle_path)
        self.verbaliser = EvidenceVerbaliser(feature_names, class_names)
        self.embedder = self._build_embedder()
        kb_vectors = self.embedder.embed_matrix([d.content for d in self.kb.documents])
        self.kb_index = VectorIndex(kb_vectors.shape[1], self.cfg.vector_backend)
        self.kb_index.add(kb_vectors)
        # fixed-dimension RAG feature block: the curated techniques referenced by the class prior
        self.feature_techniques: List[str] = sorted({t for c in class_names for t in CLASS_TECHNIQUE_PRIOR.get(c, {})
                                                     if self.kb.get(t) is not None})
        self._tech_rows = np.array([self.kb.documents.index(self.kb.get(t)) for t in self.feature_techniques])
        self.memory_scaler_: Optional[StandardScaler] = None
        self.memory: Optional[IncidentMemory] = None
        self.reasoner = self._build_reasoner()
        logger.info("[Agent4] knowledge base: %d docs (%d techniques, %d CVEs) | vector backend=%s | "
                    "embeddings=%s | reasoner=%s | langchain=%s", len(self.kb), len(self.kb.techniques),
                    len(self.kb.cves), self.kb_index.backend, type(self.embedder).__name__,
                    getattr(self.reasoner, "name", "structured-cot"), _HAS_LANGCHAIN)

    # LLM clients hold network sessions: drop the reasoner when pickling and rebuild it on load.
    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["reasoner"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.reasoner = self._build_reasoner()

    # ----------------------------------------------------------- builders
    def _build_embedder(self):
        if self.cfg.embedding_backend == "huggingface":
            try:
                return HFEmbeddingsAdapter(self.cfg.hf_model_name)
            except Exception as exc:
                logger.warning("[Agent4] HuggingFace embeddings unavailable (%s) - using TF-IDF", exc)
        lexicon = [p for pair in list(_FEATURE_PHRASES.values()) + list(_TEMPORAL_PHRASES.values()) for p in pair]
        lexicon += list(_SERVICE_PHRASES.values()) + list(_CLASS_PHRASES.values())
        return TfidfEmbeddings([d.content for d in self.kb.documents] + lexicon)

    def _build_reasoner(self):
        structured = StructuredCoTReasoner(self.kb)
        provider = (self.cfg.llm_provider or "none").lower()
        if provider in ("", "none"):
            return structured
        try:
            return LangChainLLMReasoner(provider, self.cfg.llm_model, self.kb, structured)
        except Exception as exc:
            logger.warning("[Agent4] LLM provider '%s' unavailable (%s) - using structured reasoner", provider, exc)
            return structured

    # ------------------------------------------------------------- memory
    def _memory_space(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        if self.memory_scaler_ is None:
            raise NotFittedError("Incident memory not initialised")
        return np.hstack([X, self.memory_scaler_.transform(T)]).astype(np.float32)

    def fit_memory(self, X: np.ndarray, T: np.ndarray, y: np.ndarray, incident_ids: List[str]) -> "Agent4_InvestigationCoordinator":
        """Seed persistent memory with historical (closed) incidents from the training split."""
        self.memory_scaler_ = StandardScaler().fit(T)
        rng = np.random.default_rng(0)
        n = len(X)
        keep = np.arange(n) if n <= self.cfg.memory_max_incidents else \
            np.sort(rng.choice(n, self.cfg.memory_max_incidents, replace=False))
        self._memory_rows = np.full(n, -1)
        self._memory_rows[keep] = np.arange(len(keep))
        vectors = self._memory_space(X[keep], T[keep])
        resolutions = [RESOLUTION_PLAYBOOK.get(self.class_names[c], GENERIC_RESOLUTIONS)[int(rng.integers(0, 2))]
                       for c in y[keep]]
        self.memory = IncidentMemory(vectors.shape[1], self.class_names, self.cfg.vector_backend)
        self.memory.add(vectors, y[keep], resolutions, [f"INC-{i}" for i in np.asarray(incident_ids)[keep]])
        if self.memory_dir is not None:
            self.memory.save(self.memory_dir)
        logger.info("[Agent4] incident memory seeded with %d historical incidents (backend=%s)",
                    len(self.memory), self.memory.index.backend)
        return self

    def commit_incident(self, x: np.ndarray, t: np.ndarray, label: str, resolution: str, incident_id: str) -> None:
        """Write a confirmed incident back to persistent memory (online learning)."""
        if self.memory is None:
            raise NotFittedError("Incident memory not initialised")
        self.memory.add(self._memory_space(x[None, :], t[None, :]), np.array([self.class_names.index(label)]),
                        [resolution], [incident_id])
        if self.memory_dir is not None:
            self.memory.save(self.memory_dir)

    # --------------------------------------------------- batch embeddings
    @property
    def embedding_feature_names(self) -> List[str]:
        return ([f"a4_rag_{t}" for t in self.feature_techniques] + [f"a4_mem_{c}" for c in self.class_names]
                + ["a4_mem_max_sim", "a4_mem_mean_sim"])

    def embed(self, batch: EvidenceBatch, X: np.ndarray, T: np.ndarray, leave_one_out: bool = False) -> np.ndarray:
        """Agent-4 embedding representation for Agent 5.

        ``leave_one_out=True`` is used for training rows: each flow's own memory entry is
        excluded so its historical-label features never contain its own label.
        """
        if self.memory is None:
            raise NotFittedError("Agent 4 memory is not fitted")
        queries = self.verbaliser.verbalise_batch(batch)
        # verbalised evidence is highly repetitive: embed + retrieve each distinct query once
        uniq, inverse = np.unique(np.asarray(queries, dtype=object).astype(str), return_inverse=True)
        Q = self.embedder.embed_matrix(list(uniq))
        sims, idx = self.kb_index.search(Q, k=len(self.kb))
        full = np.zeros((len(Q), len(self.kb)), dtype=np.float32)
        np.put_along_axis(full, idx, sims, axis=1)
        rag = full[inverse.ravel()][:, self._tech_rows]
        n = len(queries)

        k = self.cfg.memory_top_k
        exclude = self._memory_rows if leave_one_out else None
        msims, midx = self.memory.search(self._memory_space(X, T), k, exclude=exclude)
        w = np.clip(msims, 0, None) + 1e-6
        dist = np.zeros((n, len(self.class_names)), dtype=np.float32)
        labels = self.memory.labels[midx]
        for c in range(len(self.class_names)):
            dist[:, c] = (w * (labels == c)).sum(axis=1) / w.sum(axis=1)
        out = np.column_stack([rag, dist, msims[:, 0], msims.mean(axis=1)]).astype(np.float32)
        logger.info("[Agent4] embedded %d flows (%d distinct evidence queries) -> %d-d investigation representation%s",
                    n, len(uniq), out.shape[1],
                    " (leave-one-out memory)" if leave_one_out else "")
        return out

    # ------------------------------------------------------ investigation
    def investigate(self, batch: EvidenceBatch, i: int, x: np.ndarray, t: np.ndarray,
                    class_proba: Optional[np.ndarray] = None) -> InvestigationReport:
        """Full RAG + memory + CoT investigation of one correlated-evidence record."""
        if self.memory is None:
            raise NotFittedError("Agent 4 memory is not fitted")
        evidence = batch.record(i)
        query = self.verbaliser.verbalise_batch(_slice_batch(batch, i))[0]
        sims, idx = self.kb_index.search(self.embedder.embed_matrix([query]), k=len(self.kb))
        all_sims = {self.kb.documents[j].doc_id: float(s) for s, j in zip(sims[0], idx[0])}
        retrieved = [(self.kb.documents[j], float(s)) for s, j in zip(sims[0], idx[0]) if s > 0][: self.cfg.kb_top_k + 2]
        msims, midx = self.memory.search(self._memory_space(x[None, :], t[None, :]), self.cfg.memory_top_k)
        incidents = self.memory.incidents(msims[0], midx[0])
        w = np.clip(msims[0], 0, None) + 1e-6
        mem_dist = {c: float(w[self.memory.labels[midx[0]] == k].sum() / w.sum()) for k, c in enumerate(self.class_names)}
        proba = class_proba if class_proba is not None else batch.signature.proba[i]
        ctx = _InvestigationContext(evidence, query, retrieved, incidents,
                                    {c: float(p) for c, p in zip(self.class_names, proba)}, mem_dist, all_sims)
        return self.reasoner.synthesise(ctx)


def _slice_batch(batch: EvidenceBatch, i: int) -> EvidenceBatch:
    """Single-row view of an EvidenceBatch (for per-alert verbalisation)."""
    from detection_agents import AnomalyOutput, BehavioralOutput, SignatureOutput
    s, a, b = batch.signature, batch.anomaly, batch.behavior
    sl = slice(i, i + 1)
    return EvidenceBatch(
        batch.flow_ids[sl],
        SignatureOutput(s.proba[sl], s.pred[sl], s.labels[i:i + 1], s.confidence[sl]),
        AnomalyOutput(a.score[sl], a.flag[sl], a.raw[sl]),
        BehavioralOutput(b.signature.iloc[sl], b.drift_score[sl], b.temporal_flag[sl], b.zscores.iloc[sl]),
        batch.divergent_idx[sl], batch.divergent_z[sl], batch.consensus[sl], batch.feature_names,
        batch.frame.iloc[sl], batch.benign_id,
    )
