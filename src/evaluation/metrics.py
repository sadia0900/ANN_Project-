"""Unified evaluation metrics and patient-level bootstrap confidence intervals.

Follows Section 10 of the CS320 ECG project proposal:
- Primary metrics: Macro-F1 and Balanced Accuracy
- Supporting metrics: Per-class precision/recall/F1, One-vs-Rest PR-AUC,
  Confusion Matrix (counts and row-normalized), Accuracy (secondary only)
- Uncertainty: Patient-level bootstrap resampling (by case_id) to respect
  within-patient correlation across windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute primary and per-class evaluation metrics from predicted probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2:
        raise ValueError("y_prob must be a 2D array of shape (N, K).")
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have the same number of samples.")

    num_classes = y_prob.shape[1]
    labels = list(range(num_classes))
    if class_names is None:
        names = [f"Class_{i}" for i in labels]
    else:
        if len(class_names) != num_classes:
            raise ValueError("Length of class_names must match y_prob.shape[1].")
        names = list(class_names)

    y_pred = np.argmax(y_prob, axis=1)

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class: Dict[str, Dict[str, Any]] = {}
    valid_pr_aucs: List[float] = []
    for idx, cname in enumerate(names):
        y_bin = (y_true == idx).astype(np.int64)
        n_pos = int(np.sum(y_bin))
        if 0 < n_pos < len(y_true):
            pr_auc: Optional[float] = float(average_precision_score(y_bin, y_prob[:, idx]))
            valid_pr_aucs.append(pr_auc)
        else:
            pr_auc = None

        per_class[cname] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_per_cls[idx]),
            "pr_auc": pr_auc,
            "support": int(support[idx]),
        }

    macro_pr_auc = float(np.mean(valid_pr_aucs)) if valid_pr_aucs else None

    cm_counts = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_counts, dtype=np.float64),
        where=row_sums > 0,
    )

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "accuracy": acc,
        "macro_pr_auc": macro_pr_auc,
        "per_class": per_class,
        "confusion_matrix_counts": cm_counts.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "class_names": names,
    }


def patient_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    case_ids: Sequence[Any],
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float]]:
    """Compute patient-level bootstrap 95% confidence intervals (resampling by case_id)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    case_arr = np.asarray(case_ids)

    if not (len(y_true) == len(y_prob) == len(case_arr)):
        raise ValueError("y_true, y_prob, and case_ids must have the same length.")

    num_classes = y_prob.shape[1]
    labels = list(range(num_classes))
    y_pred = np.argmax(y_prob, axis=1)

    unique_cases = np.unique(case_arr)
    case_to_indices: Dict[Any, np.ndarray] = {
        cid: np.where(case_arr == cid)[0] for cid in unique_cases
    }

    rng = np.random.default_rng(seed)
    macro_f1_vals = np.empty(n_bootstrap, dtype=np.float64)
    bal_acc_vals = np.empty(n_bootstrap, dtype=np.float64)
    acc_vals = np.empty(n_bootstrap, dtype=np.float64)

    n_cases = len(unique_cases)
    for b in range(n_bootstrap):
        sampled_cases = rng.choice(unique_cases, size=n_cases, replace=True)
        idx = np.concatenate([case_to_indices[cid] for cid in sampled_cases])
        yt = y_true[idx]
        yp = y_pred[idx]

        macro_f1_vals[b] = f1_score(yt, yp, labels=labels, average="macro", zero_division=0)
        present_cls = np.unique(yt)
        recalls = [
            float(np.mean(yp[yt == c] == c)) for c in present_cls
        ]
        bal_acc_vals[b] = float(np.mean(recalls)) if recalls else 0.0
        acc_vals[b] = accuracy_score(yt, yp)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    def summarize(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci_low": float(np.percentile(arr, low_q)),
            "ci_high": float(np.percentile(arr, high_q)),
        }

    return {
        "n_cases": int(n_cases),
        "n_bootstrap": int(n_bootstrap),
        "macro_f1": summarize(macro_f1_vals),
        "balanced_accuracy": summarize(bal_acc_vals),
        "accuracy": summarize(acc_vals),
    }


def save_confusion_matrix_plot(
    cm_counts: Sequence[Sequence[int]],
    cm_normalized: Sequence[Sequence[float]],
    class_names: Sequence[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a confusion matrix heatmap showing both counts and row-normalized rates."""
    counts = np.asarray(cm_counts, dtype=np.int64)
    norm = np.asarray(cm_normalized, dtype=np.float64)
    n = len(class_names)

    fig, ax = plt.subplots(figsize=(max(6, n * 1.15), max(5, n * 0.95)))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True rhythm",
        xlabel="Predicted rhythm",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    for i in range(n):
        for j in range(n):
            color = "white" if norm[i, j] > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{counts[i, j]}\n({norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
