"""Calibration analysis (Experiment E7): 10-bin ECE, reliability diagrams, and temperature scaling.

Follows Section 8.3 & Section 10 of the proposal:
- Expected Calibration Error (ECE) measured with 10 equal-width confidence bins.
- A single scalar temperature parameter T is fitted strictly on validation patients
  by minimizing negative log-likelihood (NLL), then applied once to test patients.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) across equal-width confidence bins."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2 or len(y_true) != len(y_prob):
        raise ValueError("y_prob must have shape (N, K) matching len(y_true).")
    if len(y_true) == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accuracies: List[float] = []
    bin_confidences: List[float] = []
    bin_counts: List[int] = []

    ece = 0.0
    mce = 0.0
    n_total = float(len(y_true))

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        bin_counts.append(count)
        if count > 0:
            acc_b = float(np.mean(correctness[in_bin]))
            conf_b = float(np.mean(confidences[in_bin]))
            gap = abs(acc_b - conf_b)
            ece += (count / n_total) * gap
            mce = max(mce, gap)
            bin_accuracies.append(acc_b)
            bin_confidences.append(conf_b)
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append(float((low + high) / 2.0))

    return {
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": int(n_bins),
        "bin_edges": bin_edges.tolist(),
        "bin_accuracies": bin_accuracies,
        "bin_confidences": bin_confidences,
        "bin_counts": bin_counts,
    }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted strictly on validation logits."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise ValueError("init_temperature must be positive.")
        self.log_temperature = nn.Parameter(torch.tensor([np.log(init_temperature)], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(min=0.05, max=20.0).item())

    def scale_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by the learned positive scalar temperature T."""
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(
        self,
        val_logits: np.ndarray | torch.Tensor,
        val_labels: np.ndarray | torch.Tensor,
        max_iter: int = 100,
    ) -> Dict[str, float]:
        """Fit temperature T on validation logits/labels by minimizing NLL."""
        logits_t = torch.as_tensor(val_logits, dtype=torch.float32).detach()
        labels_t = torch.as_tensor(val_labels, dtype=torch.long).detach()
        nll_criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            nll_before = float(nll_criterion(logits_t, labels_t).item())

        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = nll_criterion(self.scale_logits(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            nll_after = float(nll_criterion(self.scale_logits(logits_t), labels_t).item())

        return {
            "temperature": self.temperature,
            "val_nll_before": nll_before,
            "val_nll_after": nll_after,
        }

    @torch.no_grad()
    def predict_probs(self, logits: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return temperature-scaled softmax probabilities."""
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        scaled = self.scale_logits(logits_t)
        return F.softmax(scaled, dim=1).cpu().numpy()


def save_reliability_diagram(
    ece_before: Dict[str, Any],
    output_path: str | Path,
    ece_after: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    title: str = "Reliability Diagram (10 Confidence Bins)",
) -> Path:
    """Save a 1-panel or 2-panel (Before vs. After Temperature Scaling) reliability diagram."""
    panels = [("Uncalibrated", ece_before)]
    if ece_after is not None:
        t_label = f" (T={temperature:.3f})" if temperature is not None else ""
        panels.append((f"Temperature Scaled{t_label}", ece_after))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.8), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, (panel_title, ece_data) in zip(axes, panels):
        edges = np.asarray(ece_data["bin_edges"], dtype=np.float64)
        accs = np.asarray(ece_data["bin_accuracies"], dtype=np.float64)
        confs = np.asarray(ece_data["bin_confidences"], dtype=np.float64)
        counts = np.asarray(ece_data["bin_counts"], dtype=np.int64)
        width = edges[1] - edges[0]
        centers = edges[:-1] + width / 2.0

        non_empty = counts > 0
        ax.plot([0, 1], [0, 1], "--", color="#444444", linewidth=1.2, label="Perfect calibration")
        ax.bar(
            centers[non_empty],
            accs[non_empty],
            width=width * 0.88,
            color="#2b6cb0",
            alpha=0.82,
            edgecolor="#1a365d",
            label="Observed accuracy",
        )
        # Gap bars between confidence and accuracy
        for c_center, acc_val, conf_val, flag in zip(centers, accs, confs, non_empty):
            if flag:
                bottom = min(acc_val, conf_val)
                height = abs(conf_val - acc_val)
                if height > 1e-6:
                    ax.bar(
                        c_center,
                        height,
                        bottom=bottom,
                        width=width * 0.88,
                        color="#e53e3e",
                        alpha=0.28,
                        edgecolor="#c53030",
                        hatch="//",
                    )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Predicted confidence")
        ax.set_title(f"{panel_title}\nECE = {ece_data['ece']:.4f} | MCE = {ece_data['mce']:.4f}")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Observed accuracy")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
