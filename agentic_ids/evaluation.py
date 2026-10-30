"""
Evaluation harness: Macro-F1, per-class recall, false-positive rates, confusion
matrix, ROC-AUC, calibration quality (Brier, ECE) and plots.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger("ids.evaluation")


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate_multiclass(y_true: np.ndarray, proba: np.ndarray, class_names: List[str], benign_id: int) -> Dict[str, Any]:
    """Complete multi-class IDS metric suite."""
    n_classes = len(class_names)
    y_pred = proba.argmax(axis=1)
    # report only classes that occur in the evaluated split or in the predictions
    labels = np.union1d(np.unique(y_true), np.unique(y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class: Dict[str, Dict[str, float]] = {}
    for k, c in enumerate(labels):
        fp = cm[:, k].sum() - cm[k, k]
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        per_class[class_names[c]] = {
            "precision": round(float(prec[k]), 4), "recall": round(float(rec[k]), 4), "f1": round(float(f1[k]), 4),
            "fpr": round(float(fp / max(fp + tn, 1)), 6), "support": int(sup[k]),
        }

    # binary view: any attack vs benign
    true_attack = y_true != benign_id
    pred_attack = y_pred != benign_id
    benign_total = int((~true_attack).sum())
    fp_bin = int((pred_attack & ~true_attack).sum())
    binary = {
        "false_positive_rate": round(fp_bin / max(benign_total, 1), 6),
        "detection_rate": round(float((pred_attack & true_attack).sum() / max(true_attack.sum(), 1)), 6),
        "false_negative_rate": round(float((~pred_attack & true_attack).sum() / max(true_attack.sum(), 1)), 6),
        "roc_auc": round(float(roc_auc_score(true_attack, 1.0 - proba[:, benign_id])), 6)
        if 0 < true_attack.sum() < len(true_attack) else None,
    }

    present = np.unique(y_true)
    try:
        Y = label_binarize(y_true, classes=np.arange(n_classes))
        aucs = {class_names[c]: float(roc_auc_score(Y[:, c], proba[:, c])) for c in present
                if 0 < Y[:, c].sum() < len(Y)}
        roc_macro = float(np.mean(list(aucs.values()))) if aucs else None
    except ValueError as exc:
        logger.warning("ROC-AUC could not be computed: %s", exc)
        aucs, roc_macro = {}, None
    for c, v in aucs.items():
        per_class[c]["roc_auc"] = round(v, 4)

    onehot = np.eye(n_classes)[y_true]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "macro_recall": round(float(np.mean(rec[np.isin(labels, present)])), 6),
        "roc_auc_macro_ovr": round(roc_macro, 6) if roc_macro is not None else None,
        "brier_score": round(float(np.mean(np.sum((proba - onehot) ** 2, axis=1))), 6),
        "expected_calibration_error": round(expected_calibration_error(proba, y_true), 6),
        "binary_attack_vs_benign": binary,
        "per_class": per_class,
        "confusion_matrix": {"labels": [class_names[c] for c in labels], "matrix": cm.tolist()},
        "classification_report": classification_report(y_true, y_pred, labels=labels,
                                                       target_names=[class_names[c] for c in labels],
                                                       digits=4, zero_division=0),
    }


def evaluate_binary_detector(y_true: np.ndarray, flag: np.ndarray, score: np.ndarray, benign_id: int) -> Dict[str, Any]:
    """Metrics for a binary (normal vs abnormal) detector such as Agent 2 or Agent 3."""
    attack = y_true != benign_id
    tp = int((flag & attack).sum())
    fp = int((flag & ~attack).sum())
    fn = int((~flag & attack).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 6),
        "false_positive_rate": round(fp / max((~attack).sum(), 1), 6),
        "roc_auc": round(float(roc_auc_score(attack, score)), 6) if 0 < attack.sum() < len(attack) else None,
    }


def plot_confusion_matrix(metrics: Dict[str, Any], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = metrics["confusion_matrix"]["labels"]
    cm = np.asarray(metrics["confusion_matrix"]["matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if norm[i, j] > 0.55 else "#1f2937")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised recall")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, proba: np.ndarray, class_names: List[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    cmap = plt.get_cmap("tab10")
    for c, name in enumerate(class_names):
        positives = (y_true == c)
        if 0 < positives.sum() < len(y_true):
            fpr, tpr, _ = roc_curve(positives, proba[:, c])
            ax.plot(fpr, tpr, lw=1.6, color=cmap(c % 10),
                    label=f"{name} (AUC={roc_auc_score(positives, proba[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=1)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("False positive rate (symlog)")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Markdown table comparing multi-class components."""
    rows = ["| Component | Accuracy | Macro-F1 | Macro-Recall | ROC-AUC (macro) | Attack-vs-Benign FPR | ECE |",
            "|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        rows.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['macro_recall']:.4f} | "
                    f"{(m['roc_auc_macro_ovr'] or float('nan')):.4f} | "
                    f"{m['binary_attack_vs_benign']['false_positive_rate']:.4%} | {m['expected_calibration_error']:.4f} |")
    return "\n".join(rows)


def per_class_recall_table(results: Dict[str, Dict[str, Any]], class_names: Optional[List[str]] = None) -> str:
    names = list(results)
    classes = class_names or list(next(iter(results.values()))["per_class"])
    rows = ["| Class | " + " | ".join(f"{n} recall" for n in names) + " | Final FPR (OvR) | Support |",
            "|---|" + "---|" * (len(names) + 2)]
    last = names[-1]
    for c in classes:
        if any(c not in results[n]["per_class"] for n in names):
            continue
        vals = " | ".join(f"{results[n]['per_class'][c]['recall']:.4f}" for n in names)
        rows.append(f"| {c} | {vals} | {results[last]['per_class'][c]['fpr']:.4%} | "
                    f"{results[last]['per_class'][c]['support']} |")
    return "\n".join(rows)
