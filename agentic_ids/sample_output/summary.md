## Component comparison (test split)
| Component | Accuracy | Macro-F1 | Macro-Recall | ROC-AUC (macro) | Attack-vs-Benign FPR | ECE |
|---|---|---|---|---|---|---|
| Agent1_SignatureDetector | 0.9846 | 0.9199 | 0.9384 | 0.9918 | 1.3527% | 0.0047 |
| Agent5_MetaClassifier (final) | 0.9942 | 0.9701 | 0.9636 | 0.9907 | 0.2309% | 0.0011 |

## Per-class recall
| Class | Agent1_SignatureDetector recall | Agent5_MetaClassifier (final) recall | Final FPR (OvR) | Support |
|---|---|---|---|---|
| BENIGN | 0.9865 | 0.9977 | 0.8479% | 3031 |
| DoS | 0.9757 | 0.9830 | 0.0911% | 411 |
| DDoS | 0.9962 | 0.9962 | 0.0469% | 532 |
| PortScan | 0.9917 | 0.9944 | 0.0450% | 360 |
| BruteForce | 0.9862 | 1.0000 | 0.0000% | 217 |
| WebAttack | 0.9918 | 0.9918 | 0.0000% | 122 |
| Infiltration | 0.6000 | 0.7667 | 0.0839% | 30 |
| Botnet | 0.9794 | 0.9794 | 0.0213% | 97 |

## Binary detectors (attack vs benign)
| Agent | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|
| Agent2_AnomalyDetector | 0.9287 | 0.6925 | 0.7934 | 3.1013% | 0.9214 |
| Agent3_BehavioralCorrelator | 0.9352 | 0.4324 | 0.5914 | 1.7486% | 0.9264 |
