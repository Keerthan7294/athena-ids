#!/usr/bin/env python3
"""
Rebuild forensic alerts from an already-trained pipeline (no retraining).

Re-creates exactly the same test split as main.py: same cleaning, same stratified cap
and same seeds. It then runs the saved pipeline forward and writes fresh
``forensic_alerts.json`` using the current Agent 4 reasoning code.

Usage:
    python regenerate_alerts.py --pipeline RESULTS/pipeline.joblib --input unsw_prepared.pkl \
        --dataset cic-unsw-nb15 --max-rows 150000 --alerts 25 --output RESULTS/forensic_alerts.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from config import setup_logging
from data_preprocessing import CLASS_COLUMN
from datasets import SCHEMAS, cap_rows, load_cicflowmeter_csv
from detection_agents import TEMPORAL_FEATURES
from pipeline import AgenticIDSPipeline

logger = logging.getLogger("ids.regenerate")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--dataset", choices=sorted(SCHEMAS), default="cic-unsw-nb15")
    p.add_argument("--max-rows", type=int, default=150_000)
    p.add_argument("--alerts", type=int, default=25)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    setup_logging()

    pipe = AgenticIDSPipeline.load(args.pipeline)
    loaded = load_cicflowmeter_csv(args.input, SCHEMAS[args.dataset])
    clean = pipe.preprocessor.clean(loaded.frame)
    if all(c in clean.columns for c in TEMPORAL_FEATURES) and clean[TEMPORAL_FEATURES].notna().all().all():
        stream = clean
    else:
        stream = pipe.enrich_stream(clean)
    if args.max_rows:
        stream = cap_rows(stream, CLASS_COLUMN, args.max_rows, pipe.cfg.preprocessing.random_state)
    counts = stream[CLASS_COLUMN].value_counts()
    stream = stream.loc[~stream[CLASS_COLUMN].isin(counts[counts < 10].index)].reset_index(drop=True)
    _, test = pipe.preprocessor.split(stream)

    result = pipe.run(test)
    alerts = pipe.forensic_alerts(result, args.alerts)
    args.output.write_text(json.dumps(alerts, indent=2, default=str))
    for a in alerts:
        print(f"{a['alert_id']}  {a['attack_type']:<15} conf={a['confidence_score']:.2%}  "
              f"{a['mitre_attack']['technique_id']:<10} {a['mitre_attack']['technique_name']}"
              + (f"   [truth: {a['ground_truth']}]" if "ground_truth" in a else ""))
    logger.info("Wrote %d alerts to %s", len(alerts), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
