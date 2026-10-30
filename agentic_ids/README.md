# Agentic AI for Intrusion Detection & Classification — 5-Agent Architecture

A runnable, end-to-end implementation of the multi-agent IDS architecture:

```
Raw flows ─► NetworkDataPreprocessor ─► Agent 1 Signature (RF / LightGBM)
                                     ├► Agent 2 Anomaly (Isolation Forest, benign baseline)
                                     └► Agent 3 Behavioural (causal sliding-window tracker)
          ─► EvidenceCorrelationEngine ─► Agent 4 Investigation (RAG over ATT&CK/CVE + incident memory + CoT)
          ─► Agent 5 Meta-classifier (calibrated stacking) ─► Final Forensic Alert
```

| Module | Contents |
|---|---|
| `config.py` | All hyper-parameters (`SystemConfig`), mock-data taxonomy, logging |
| `datasets.py` | Dataset schemas (`mock-cicids`, `cic-unsw-nb15`, `cicids2017`), CICFlowMeter column-alias resolution, stratified row cap |
| `mock_telemetry.py` | Synthetic CICFlowMeter-style flows: campaign-structured attacks, look-alike benign traffic, and deliberately dirty data |
| `data_preprocessing.py` | `NetworkDataPreprocessor`: cleaning, median/mode imputation, one-hot, standard scaling, class-conditional 1.5×IQR filter, RF-importance + mutual-information selection, optional PCA, SMOTE |
| `detection_agents.py` | `Agent1_SignatureDetector`, `Agent2_AnomalyDetector`, `Agent3_BehavioralCorrelator` |
| `evidence_correlation.py` | `EvidenceCorrelationEngine`: one unified record per flow `{flow_id, rf_conf, iforest_score, temporal_anomaly_flag, top_divergent_features, …}` |
| `knowledge_base.py` | Curated ATT&CK techniques and CVEs, class→technique priors, response playbooks, and a loader for the full ATT&CK STIX bundle |
| `investigation_agent.py` | `Agent4_InvestigationCoordinator`: LangChain-compatible embeddings, FAISS/NumPy vector index, persistent `IncidentMemory`, structured chain-of-thought reasoning, an optional LangChain LLM reasoner, and the 29-d embedding passed to Agent 5 |
| `meta_classification.py` | `Agent5_MetaClassifier`: stacking over [raw features + A1 proba + A2 score + A3 dynamics + A4 embedding], LightGBM, XGBoost or HistGB, with `CalibratedClassifierCV` |
| `pipeline.py` | `AgenticIDSPipeline`: leakage-safe training, forward pass, forensic alert builder, save/load |
| `evaluation.py` | Macro-F1, per-class recall/FPR, binary FPR/detection rate, confusion matrix, ROC-AUC, Brier, ECE, and plots |
| `main.py` | CLI entry point |
| `tests/` | 11 unit and integration tests (`python -m unittest discover -s tests -v`) |

## Quick start

```bash
pip install -r requirements.txt          # only the "core" block is mandatory
python main.py                           # self-contained run on 24k mock flows (~4 min on 2 CPUs)
python main.py --n-flows 8000 --no-tune  # ~1 min smoke run
python -m unittest discover -s tests -v
```

## CIC-UNSW-NB15

**Full 3.5M-flow `CICFlowMeter_out.csv`** (1.8 GB): run `prepare_unsw.py` first. It computes Agent 3's temporal signatures on the
*complete* stream using only 7 columns, then keeps every attack flow plus a benign sample and writes a compact pickle:

```bash
python prepare_unsw.py CICFlowMeter_out.csv unsw_prepared.pkl --benign 300000
python main.py --dataset cic-unsw-nb15 --input unsw_prepared.pkl --max-rows 60000 --no-tune   # fast first run
```
Add `--safe-backends` to force the scikit-learn models if the LightGBM path gives trouble.


Download from https://www.unb.ca/cic/datasets/cic-unsw-nb15.html and use **`CICFlowMeter_out.csv`**.
Do not use the balanced `Data.csv`: it has no Src/Dst IP, port or Timestamp columns, and Agent 3 needs them.
The loader rejects it with an explanatory error.

```bash
python main.py --dataset cic-unsw-nb15 --input CICFlowMeter_out.csv            # capped at 150k flows
python main.py --dataset cic-unsw-nb15 --input CICFlowMeter_out.csv --max-rows 0   # every flow
```

* **Taxonomy:** BENIGN, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms. Each class has ATT&CK priors, CVEs, playbooks and a severity.
* **Labels:** string labels are mapped automatically. If the label column is numeric, the loader assumes the class order from the dataset page and logs a warning. Check that order against `Readme.txt`, and if it differs pass `--label-map map.json`, for example `{"0":"Benign","1":"Analysis",…}`.
* **Column names:** CICFlowMeter spellings (`Total Fwd Packet`, `FWD Init Win Bytes`, `Tot Fwd Pkts`, …) are mapped to canonical names. Every other informative numeric CICFlowMeter column is kept as a model input.
* **`--max-rows`:** a water-filling stratified cap applied *after* temporal enrichment, so Agent 3 still sees the full stream. Rare classes (Worms, Analysis, Backdoor) are kept whole and Benign is downsampled. Rates such as FPR remain valid, but test-set class proportions are no longer the natural ones.

## Leakage contract

1. `clean()` is stateless: row-local fixes plus exact de-duplication. It runs before the split, and de-duplicating at this point stops the same row landing in both train and test.
2. Agent 3's window features are **causal** (past flows only) and **label-free**, so they are computed on the full time-ordered capture, as a deployed sensor would see it. A test checks this.
3. Everything that learns (IQR fences, imputers, scaler, encoder, selector, PCA, SMOTE, all agents) is fitted on the training split only. SMOTE runs **inside each CV training fold**.
4. The stack is trained on out-of-fold inputs:
   * A1 probabilities are out-of-fold.
   * A2 scores are out-of-fold: the Isolation Forest is refit on the other folds' benign flows.
   * A3's alert-correlation ratios use those out-of-fold flags.
   * A4 memory features use **leave-one-out** retrieval, so a flow never retrieves its own label. A test checks this.

## Outputs (`artifacts/`)

`metrics.json`, `summary.md`, `classification_report.txt`, `confusion_matrix.png`, `roc_curves.png`, `forensic_alerts.json`, `feature_selection.csv`, `config.json`, `incident_memory/` (the persisted incident tuples), `pipeline.joblib`, `run.log`.

Each forensic alert contains:
* the attack type, calibrated confidence and the other class probabilities, plus a severity;
* the ATT&CK technique;
* the incident-similarity score;
* the root-cause evidence: the agents' findings, the top divergent features with raw values and z-scores, temporal deviations, correlated events, knowledge matches, similar past incidents and related CVEs;
* a "Why <class>?" narrative, the 5-step reasoning chain and a recommended response.

## Agent 4: LLM / RAG options

* **Default:** fully offline and deterministic. TF-IDF embeddings implement LangChain's `Embeddings` interface, and a structured CoT reasoner runs observe → retrieve → recall → reconcile → conclude.
* **LLM reasoning:** set `IDS_LLM_PROVIDER=anthropic|openai|ollama` (and optionally `IDS_LLM_MODEL`). The run then goes through a LangChain `ChatPromptTemplate | chat model` chain.
  * The LLM may only pick techniques from the retrieved or prior candidates.
  * Similarity scores and retrieved evidence always come from the vector stores, never from the LLM.
  * Any failure falls back to the structured reasoner.
* **Full ATT&CK:** set `IDS_ATTACK_STIX=/path/enterprise-attack.json` to load the full ATT&CK Enterprise STIX bundle.

## Reference results (mock telemetry, 24k flows, seed 7, sklearn-only backends)

| Component | Macro-F1 | ROC-AUC | Attack-vs-benign FPR |
|---|---|---|---|
| Agent 1 alone | 0.920 | 0.992 | 1.35 % |
| **Agent 5 final (stacked)** | **0.970** | 0.991 | **0.23 %** |

These numbers come from **synthetic** data and only show that the pipeline works and that stacking adds value. They are not benchmark results.

## Results on CIC-UNSW-NB15 (Colab, 150k-flow stratified cap, `--safe-backends`, tuned Agent 1)

Test split: 30,000 flows. Every attack flow is kept; normal flows are downsampled before the split.

| Component | Accuracy | Macro-F1 | ROC-AUC (macro) | Attack-vs-benign FPR | ECE |
|---|---|---|---|---|---|
| Agent 1 alone | 0.798 | 0.535 | 0.949 | 2.52 % | 0.032 |
| **Agent 5 final** | **0.910** | **0.732** | **0.968** | **1.42 %** | **0.014** |

Weakest classes: DoS (0.23 recall), Worms (0.39) and Backdoor (0.52). In UNSW-NB15 these overlap heavily with Exploits at the flow level.

To rebuild alerts from a saved model without retraining, run `regenerate_alerts.py`.
