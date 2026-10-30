"""Unit + integration tests.  Run:  python -m unittest discover -s tests -v"""
from __future__ import annotations

import logging
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from config import IDSError, SystemConfig, TelemetryConfig  # noqa: E402
from data_preprocessing import CLASS_COLUMN, LabelProcessor, NetworkDataPreprocessor, SimpleSMOTE  # noqa: E402
from datasets import SCHEMAS, cap_rows, load_cicflowmeter_csv  # noqa: E402
from detection_agents import Agent3_BehavioralCorrelator  # noqa: E402
from fixtures import make_unsw_like_csv  # noqa: E402
from investigation_agent import IncidentMemory  # noqa: E402
from mock_telemetry import MockTelemetryGenerator  # noqa: E402
from pipeline import AgenticIDSPipeline  # noqa: E402

logging.disable(logging.WARNING)


class TestPreprocessing(unittest.TestCase):
    def test_label_normalisation(self):
        lp = LabelProcessor()
        raw = pd.Series(["Web Attack � Brute Force", "Web Attack - Sql Injection", " BENIGN", "DoS Hulk",
                         "Infilteration", "FTP-Patator", "something-unknown"])
        mapped = lp.to_canonical(raw).tolist()
        self.assertEqual(mapped[:6], ["WebAttack", "WebAttack", "BENIGN", "DoS", "Infiltration", "BruteForce"])
        self.assertTrue(pd.isna(mapped[6]))

    def test_clean_removes_inf_negative_and_duplicates(self):
        df = MockTelemetryGenerator(TelemetryConfig(n_flows=2000, seed=1)).generate()
        clean = NetworkDataPreprocessor().clean(df)
        num = clean[NetworkDataPreprocessor().numeric_features]
        self.assertFalse(np.isinf(num.to_numpy(dtype=float)).any())
        self.assertFalse((clean["Flow IAT Mean"] < 0).any())
        self.assertEqual(clean.drop(columns=["Flow ID"]).duplicated().sum(), 0)
        self.assertTrue(clean["Timestamp"].is_monotonic_increasing)

    def test_simple_smote(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 1, (200, 4)), rng.normal(5, 1, (10, 4))])
        y = np.array([0] * 200 + [1] * 10)
        Xr, yr = SimpleSMOTE({1: 80}, k_neighbors=3).fit_resample(X, y)
        self.assertEqual((yr == 1).sum(), 80)
        self.assertEqual((yr == 0).sum(), 200)
        synth = Xr[210:]
        self.assertTrue((synth.min(0) >= X[200:].min(0) - 1e-9).all() and (synth.max(0) <= X[200:].max(0) + 1e-9).all())


class TestAgents(unittest.TestCase):
    def test_agent3_is_causal(self):
        """A flow's temporal signature must not change when future flows are appended."""
        df = MockTelemetryGenerator(TelemetryConfig(n_flows=1500, seed=2)).generate()
        df.columns = [c.strip() for c in df.columns]
        df = df.sort_values("Timestamp").reset_index(drop=True)
        a3 = Agent3_BehavioralCorrelator()
        head = df.iloc[:800]
        s_head = a3.compute_temporal_signature(head)
        s_full = a3.compute_temporal_signature(df).iloc[:800]
        np.testing.assert_allclose(s_head.to_numpy(), s_full.to_numpy())

    def test_memory_leave_one_out(self):
        rng = np.random.default_rng(0)
        V = rng.normal(size=(50, 6)).astype(np.float32)
        mem = IncidentMemory(6, ["BENIGN", "DoS"], backend="numpy")
        mem.add(V, rng.integers(0, 2, 50), ["r"] * 50, [str(i) for i in range(50)])
        sims, idx = mem.search(V, k=5, exclude=np.arange(50))
        self.assertEqual(idx.shape, (50, 5))
        self.assertFalse((idx == np.arange(50)[:, None]).any())
        _, idx_self = mem.search(V, k=1)
        np.testing.assert_array_equal(idx_self[:, 0], np.arange(50))


class TestDatasets(unittest.TestCase):
    def test_unsw_loader_numeric_labels_and_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_unsw_like_csv(Path(d) / "CICFlowMeter_out.csv", n_flows=1500, numeric_labels=True)
            ds = load_cicflowmeter_csv([p], SCHEMAS["cic-unsw-nb15"])
        self.assertIn("Total Fwd Packets", ds.frame.columns)
        self.assertIn("Init_Win_bytes_forward", ds.frame.columns)
        self.assertIn("Fwd Packet Length Max", ds.schema.numeric_features)
        self.assertNotIn("CWR Flag Count", ds.schema.numeric_features)        # constant column dropped
        self.assertTrue(pd.api.types.is_numeric_dtype(ds.frame["Timestamp"]))
        self.assertEqual(set(ds.frame["Protocol"].dropna()), {"TCP", "UDP", "ICMP"})
        canon = LabelProcessor(SCHEMAS["cic-unsw-nb15"].classes, SCHEMAS["cic-unsw-nb15"].label_map) \
            .to_canonical(ds.frame["Label"])
        self.assertFalse(canon.isna().any())

    def test_loader_rejects_feature_only_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Data.csv"
            pd.DataFrame({"Flow Duration": [1, 2], "Label": [0, 1]}).to_csv(p, index=False)
            with self.assertRaises(IDSError):
                load_cicflowmeter_csv([p], SCHEMAS["cic-unsw-nb15"])

    def test_cap_rows_keeps_rare_classes(self):
        df = pd.DataFrame({"Timestamp": np.arange(1100.0), CLASS_COLUMN: ["A"] * 1000 + ["B"] * 90 + ["C"] * 10})
        out = cap_rows(df, CLASS_COLUMN, 300)
        counts = out[CLASS_COLUMN].value_counts()
        self.assertEqual(len(out), 300)
        self.assertEqual(counts["C"], 10)
        self.assertEqual(counts["B"], 90)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = SystemConfig()
        cfg.output_dir = cls.tmp.name
        cfg.signature.tune = False
        cfg.meta.oof_folds = 3
        cfg.anomaly.n_estimators = 100
        raw = MockTelemetryGenerator(TelemetryConfig(n_flows=4000, seed=11)).generate()
        cls.pipe = AgenticIDSPipeline(cfg)
        stream = cls.pipe.enrich_stream(cls.pipe.preprocessor.clean(raw))
        cls.train, cls.test = cls.pipe.preprocessor.split(stream)
        cls.pipe.fit(cls.train)
        cls.result = cls.pipe.run(cls.test)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_are_well_formed(self):
        r = self.result
        n = len(self.test)
        self.assertEqual(r.final.proba.shape, (n, len(self.pipe.class_names)))
        np.testing.assert_allclose(r.final.proba.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue(((r.anomaly.score >= -1) & (r.anomaly.score <= 1)).all())
        self.assertTrue(((r.behavior.drift_score >= 0) & (r.behavior.drift_score < 1)).all())
        rec = r.evidence.record(0).as_dict()
        for key in ("flow_id", "rf_conf", "iforest_score", "temporal_anomaly_flag", "top_divergent_features"):
            self.assertIn(key, rec)
        acc = (r.final.pred == r.y).mean()
        self.assertGreater(acc, 0.9)

    def test_forensic_alert_schema(self):
        alerts = self.pipe.forensic_alerts(self.result, top_n=4)
        self.assertTrue(alerts)
        a = alerts[0]
        for key in ("attack_type", "confidence_score", "root_cause_forensic_evidence", "mitre_attack",
                    "incident_similarity", "explanation", "reasoning_chain"):
            self.assertIn(key, a)
        self.assertRegex(a["mitre_attack"]["technique_id"], r"^T\d{4}(\.\d{3})?$")
        self.assertEqual(len(a["reasoning_chain"]), 5)

    def test_save_load_roundtrip(self):
        path = self.pipe.save(Path(self.tmp.name) / "p.joblib")
        loaded = AgenticIDSPipeline.load(path)
        sub = self.test.iloc[:300]
        np.testing.assert_allclose(loaded.run(sub).final.proba, self.pipe.run(sub).final.proba, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
