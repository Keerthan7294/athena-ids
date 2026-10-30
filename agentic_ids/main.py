#!/usr/bin/env python3
"""
Entry point: train, evaluate and demonstrate the 5-Agent Intrusion Detection system.

Examples
--------
    python main.py                                   # self-contained run on mock telemetry
    python main.py --n-flows 8000 --no-tune          # quick smoke run
    python main.py --dataset cic-unsw-nb15 --input CICFlowMeter_out.csv --max-rows 150000
    python main.py --dataset cicids2017 --input Monday.csv Tuesday.csv ...
    IDS_LLM_PROVIDER=anthropic python main.py        # LLM-backed Agent 4 reasoning via LangChain
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from config import IDSError, SystemConfig, setup_logging
from data_preprocessing import CLASS_COLUMN
from evaluation import (comparison_table, evaluate_binary_detector, evaluate_multiclass, per_class_recall_table,
                        plot_confusion_matrix, plot_roc_curves)
from datasets import SCHEMAS, cap_rows, load_cicflowmeter_csv, load_label_map
from mock_telemetry import MockTelemetryGenerator
from detection_agents import TEMPORAL_FEATURES
from pipeline import AgenticIDSPipeline

logger = logging.getLogger("ids.main")

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-Agent Agentic AI Intrusion Detection & Classification")
    p.add_argument("--dataset", choices=sorted(SCHEMAS), default=None,
                   help="Dataset schema (default: mock-cicids, or cic-unsw-nb15 when --input is given)")
    p.add_argument("--input", type=Path, nargs="+", default=None, help="CICFlowMeter CSV file(s)")
    p.add_argument("--label-map", type=Path, default=None,
                   help='JSON mapping for numeric labels, e.g. {"0": "Benign", "1": "Analysis"}')
    p.add_argument("--max-rows", type=int, default=None,
                   help="Stratified cap applied after temporal enrichment; rare classes are kept whole "
                        "(default 150000 for --input datasets, 0 = use every flow)")
    p.add_argument("--n-flows", type=int, default=None, help="Number of mock flows to generate")
    p.add_argument("--seed", type=int, default=None, help="Mock telemetry seed")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--no-tune", action="store_true", help="Skip Agent 1 hyper-parameter search")
    p.add_argument("--safe-backends", action="store_true",
                   help="Force scikit-learn models (Random Forest + HistGradientBoosting) even if LightGBM is installed")
    p.add_argument("--alerts", type=int, default=None, help="Number of forensic alerts to emit")
    p.add_argument("--pca", action="store_true", help="Enable optional PCA after feature selection")
    p.add_argument("--llm-provider", choices=["none", "anthropic", "openai", "ollama"], default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> SystemConfig:
    cfg = SystemConfig()
    cfg.output_dir = str(args.output_dir)
    if args.n_flows:
        cfg.telemetry.n_flows = args.n_flows
    if args.seed is not None:
        cfg.telemetry.seed = args.seed
    if args.no_tune:
        cfg.signature.tune = False
    if args.safe_backends:
        cfg.signature.backend = "random_forest"
        cfg.meta.backend = "hist_gb"
    if args.alerts:
        cfg.n_report_alerts = args.alerts
    if args.pca:
        cfg.preprocessing.use_pca = True
    if args.llm_provider:
        cfg.investigation.llm_provider = args.llm_provider
    return cfg


def _print_alert(alert: Dict[str, Any]) -> None:
    rc = alert["root_cause_forensic_evidence"]
    lines = [
        "=" * 92,
        f" FINAL FORENSIC ALERT {alert['alert_id']}   severity={alert['severity']}   ({alert['timestamp']})",
        "=" * 92,
        f" Attack Type      : {alert['attack_type']}" + (f"   [ground truth: {alert['ground_truth']}]"
                                                         if "ground_truth" in alert else ""),
        f" Confidence Score : {alert['confidence_score']:.2%}   others: " +
        ", ".join(f"{o['class']} {o['probability']:.1%}" for o in alert["other_class_probabilities"]),
        f" Flow             : {alert['source']['ip']}:{alert['source']['port']} -> {alert['destination']['ip']}:"
        f"{alert['destination']['port']}/{alert['destination']['protocol']} ({alert['destination']['service']})",
        f" MITRE ATT&CK     : {alert['mitre_attack']['technique_id']} {alert['mitre_attack']['technique_name']} "
        f"[{alert['mitre_attack']['tactic']}]",
        f" Incident match   : similarity {alert['incident_similarity']:.3f}",
        " Root-cause evidence:",
    ]
    for f in rc["top_divergent_features"][:3]:
        lines.append(f"   - {f['feature']}: {f['raw_value']} ({f['direction']} benign baseline, z={f['z_score']:+.2f})")
    for t in rc["temporal_deviations"][:2]:
        lines.append(f"   - {t['description']}: {t['value']} (robust z={t['robust_z']:+.2f})")
    lines.append(f"   - agents flagging: {', '.join(rc['agent_findings']['agents_flagging']) or 'none'}")
    lines.append(f" Explanation      : {alert['explanation']}")
    lines.append(f" Response         : {alert['recommended_response']}")
    print("\n".join(lines))


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO, out / "run.log")
    np.random.seed(cfg.preprocessing.random_state)
    t_start = time.perf_counter()

    try:
        dataset = args.dataset or ("cic-unsw-nb15" if args.input else "mock-cicids")
        if args.input:
            if dataset == "mock-cicids":
                raise IDSError("--input requires a real dataset schema, e.g. --dataset cic-unsw-nb15")
            loaded = load_cicflowmeter_csv(args.input, SCHEMAS[dataset], load_label_map(args.label_map))
            raw, schema = loaded.frame, loaded.schema
        else:
            if dataset != "mock-cicids":
                raise IDSError(f"--dataset {dataset} needs --input <CSV files>")
            raw, schema = MockTelemetryGenerator(cfg.telemetry).generate(), SCHEMAS["mock-cicids"]
        logger.info("Dataset: %s | classes: %s", schema.name, list(schema.classes))
        pipeline = AgenticIDSPipeline(cfg, schema)

        clean = pipeline.preprocessor.clean(raw)
        del raw
        if all(c in clean.columns for c in TEMPORAL_FEATURES) and clean[TEMPORAL_FEATURES].notna().all().all():
            logger.info("Using precomputed full-stream temporal signatures (prepare_unsw.py)")
            stream = clean
        else:
            stream = pipeline.enrich_stream(clean)               # causal, label-free sensor stage (full capture)
        max_rows = args.max_rows if args.max_rows is not None else (150_000 if args.input else 0)
        if max_rows:
            stream = cap_rows(stream, CLASS_COLUMN, max_rows, cfg.preprocessing.random_state)
        present = stream[CLASS_COLUMN].value_counts()
        too_small = present[present < 10].index.tolist()
        if too_small:
            logger.warning("Dropping classes with <10 flows (cannot be stratified/cross-validated): %s", too_small)
            stream = stream.loc[~stream[CLASS_COLUMN].isin(too_small)].reset_index(drop=True)
        train, test = pipeline.preprocessor.split(stream)
        logger.info("Test class distribution: %s", test[CLASS_COLUMN].value_counts().to_dict())

        pipeline.fit(train)
        result = pipeline.run(test)
        y = result.y
        names, benign = pipeline.class_names, pipeline.benign_id

        # ------------------------------------------------------ evaluation
        multiclass = {
            "Agent1_SignatureDetector": evaluate_multiclass(y, result.signature.proba, names, benign),
            "Agent5_MetaClassifier (final)": evaluate_multiclass(y, result.final.proba, names, benign),
        }
        binary = {
            "Agent2_AnomalyDetector": evaluate_binary_detector(y, result.anomaly.flag, result.anomaly.score, benign),
            "Agent3_BehavioralCorrelator": evaluate_binary_detector(y, result.behavior.temporal_flag,
                                                                    result.behavior.drift_score, benign),
        }
        final = multiclass["Agent5_MetaClassifier (final)"]
        plot_confusion_matrix(final, out / "confusion_matrix.png", "Agent 5 final classification - confusion matrix")
        plot_roc_curves(y, result.final.proba, names, out / "roc_curves.png", "Agent 5 one-vs-rest ROC curves")

        alerts = pipeline.forensic_alerts(result, cfg.n_report_alerts)
        metrics = {
            "dataset": schema.name,
            "data": {"clean_rows": int(len(clean)), "modelled_rows": int(len(stream)), "train_rows": int(len(train)),
                     "test_rows": int(len(test)), "iqr_removed": pipeline.preprocessor.iqr_report_},
            "selected_features": pipeline.preprocessor.feature_names,
            "agent1_backend": pipeline.agent1.backend, "agent1_params": pipeline.agent1.best_params_,
            "agent5_backend": pipeline.agent5.backend,
            "vector_backend": pipeline.agent4.kb_index.backend,
            "inference_latency_ms_per_flow": round(result.latency_ms_per_flow, 4),
            "multiclass": {k: {kk: vv for kk, vv in v.items() if kk != "classification_report"}
                           for k, v in multiclass.items()},
            "binary_detectors": binary,
        }
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
        (out / "classification_report.txt").write_text(
            "\n\n".join(f"== {k} ==\n{v['classification_report']}" for k, v in multiclass.items()))
        (out / "forensic_alerts.json").write_text(json.dumps(alerts, indent=2, default=str))
        pipeline.preprocessor.feature_scores_.to_csv(out / "feature_selection.csv", index=False)
        cfg.to_json(out / "config.json")
        pipeline.save(out / "pipeline.joblib")

        summary = ["## Component comparison (test split)", comparison_table(multiclass), "",
                   "## Per-class recall", per_class_recall_table(multiclass), "",
                   "## Binary detectors (attack vs benign)",
                   "| Agent | Precision | Recall | F1 | FPR | ROC-AUC |", "|---|---|---|---|---|---|"]
        for k, v in binary.items():
            summary.append(f"| {k} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | "
                           f"{v['false_positive_rate']:.4%} | {v['roc_auc']:.4f} |")
        (out / "summary.md").write_text("\n".join(summary) + "\n")

        print("\n" + "\n".join(summary))
        print(f"\nFinal Macro-F1={final['macro_f1']:.4f}  ROC-AUC={final['roc_auc_macro_ovr']:.4f}  "
              f"FPR={final['binary_attack_vs_benign']['false_positive_rate']:.4%}  "
              f"ECE={final['expected_calibration_error']:.4f}\n")
        for alert in alerts[:2]:
            _print_alert(alert)
        logger.info("Done in %.1fs - artefacts written to %s", time.perf_counter() - t_start, out.resolve())
        return 0
    except IDSError as exc:
        logger.error("Pipeline error: %s", exc)
        return 2
    except Exception:
        logger.exception("Unhandled failure")
        return 1


if __name__ == "__main__":
    sys.exit(main())
