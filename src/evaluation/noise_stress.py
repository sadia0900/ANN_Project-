"""Experiment E8: Controlled SNR noise stress test on unseen test windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import compute_classification_metrics


def add_awgn_at_snr(signals: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add zero-mean Gaussian noise to achieve a target per-window SNR (in dB)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(signals, dtype=np.float32)
    sig_power = np.mean(arr ** 2, axis=-1, keepdims=True)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_std = np.sqrt(np.maximum(sig_power / snr_linear, 1e-12))
    noise = rng.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * noise_std
    return (arr + noise).astype(np.float32)


@torch.no_grad()
def evaluate_snr_stress_test(
    model: nn.Module,
    test_signals: np.ndarray,
    test_labels: np.ndarray,
    class_names: Sequence[str],
    mu: Optional[float] = None,
    sd: Optional[float] = None,
    snr_levels_db: Sequence[float] = (20.0, 10.0, 5.0, 0.0),
    batch_size: int = 64,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Evaluate model on clean test windows and controlled noisy test windows at fixed SNRs."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    clean = np.asarray(test_signals, dtype=np.float32)
    if clean.ndim == 2:
        clean = clean[:, np.newaxis, :]

    if mu is not None and sd is not None:
        clean_norm = (clean - mu) / sd
    else:
        mean = clean.mean(axis=-1, keepdims=True)
        std = clean.std(axis=-1, keepdims=True)
        clean_norm = (clean - mean) / (std + 1e-6)

    def _run_eval(sig_arr: np.ndarray) -> Dict[str, Any]:
        ds = TensorDataset(torch.from_numpy(sig_arr), torch.from_numpy(np.asarray(test_labels, dtype=np.int64)))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        probs_list: List[np.ndarray] = []
        for xb, _ in loader:
            logits = model(xb.to(device))
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
        probs = np.concatenate(probs_list, axis=0)
        return compute_classification_metrics(test_labels, probs, class_names=class_names)

    clean_metrics = _run_eval(clean_norm)
    snr_results: List[Dict[str, Any]] = [
        {
            "snr_db": "clean",
            "macro_f1": clean_metrics["macro_f1"],
            "balanced_accuracy": clean_metrics["balanced_accuracy"],
            "accuracy": clean_metrics["accuracy"],
        }
    ]

    sorted_snrs = sorted([float(s) for s in snr_levels_db], reverse=True)
    for snr in sorted_snrs:
        noisy = add_awgn_at_snr(clean_norm, snr_db=snr, seed=seed + int(abs(snr) * 10))
        m = _run_eval(noisy)
        snr_results.append(
            {
                "snr_db": snr,
                "macro_f1": m["macro_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
            }
        )

    numeric_pts = [r for r in snr_results if r["snr_db"] != "clean"]
    if len(numeric_pts) >= 2:
        xs = np.array([float(r["snr_db"]) for r in numeric_pts], dtype=np.float64)
        ys = np.array([float(r["macro_f1"]) for r in numeric_pts], dtype=np.float64)
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        span = max(xs[-1] - xs[0], 1e-6)
        area = float(np.trapezoid(ys, xs) / span) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs) / span)
    else:
        area = float(numeric_pts[0]["macro_f1"]) if numeric_pts else float(clean_metrics["macro_f1"])

    return {
        "clean_macro_f1": clean_metrics["macro_f1"],
        "snr_curve": snr_results,
        "degradation_area_macro_f1": area,
    }


def save_snr_degradation_plot(
    curves_by_model: Dict[str, List[Dict[str, Any]]],
    output_path: str | Path,
    title: str = "Experiment E8: Macro-F1 vs. SNR",
) -> Path:
    """Plot Macro-F1 degradation curves across SNR levels."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for model_label, rows in curves_by_model.items():
        numeric = [r for r in rows if r["snr_db"] != "clean"]
        numeric.sort(key=lambda r: float(r["snr_db"]), reverse=True)
        snrs = [float(r["snr_db"]) for r in numeric]
        f1s = [float(r["macro_f1"]) for r in numeric]
        ax.plot(snrs, f1s, marker="o", linewidth=2.0, label=model_label)

    ax.invert_xaxis()
    ax.set_xlabel("SNR (dB) [High -> Low]")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
