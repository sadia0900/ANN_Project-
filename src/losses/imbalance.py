"""Loss functions for handling ECG rhythm class imbalance (Experiment E3).

Includes standard unweighted Cross-Entropy, training-fold Class-Weighted
Cross-Entropy, and Multi-Class Focal Loss (Lin et al., 2017).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
    mode: str = "inverse",
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute per-class weights strictly from training-fold labels.

    Args:
        train_labels: 1D array of integer class labels from the training split only.
        num_classes: Total number of rhythm classes K.
        mode: 'inverse' (N / (K * count_c)), 'inverse_sqrt', or 'effective'.
        beta: Smoothing parameter for 'effective' number of samples weighting.
    """
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float64)

    if not np.any(present):
        return torch.ones(num_classes, dtype=torch.float32)

    if mode == "inverse":
        total = counts.sum()
        n_present = float(np.sum(present))
        weights[present] = total / (n_present * counts[present])
    elif mode == "inverse_sqrt":
        total = counts.sum()
        weights[present] = np.sqrt(total / counts[present])
    elif mode == "effective":
        eff_num = 1.0 - np.power(beta, counts[present])
        weights[present] = (1.0 - beta) / np.maximum(eff_num, 1e-12)
    else:
        raise ValueError(f"Unsupported weight mode '{mode}'. Choose 'inverse', 'inverse_sqrt', or 'effective'.")

    # Normalize so the average weight across present classes equals 1.0
    weights[present] = weights[present] / np.mean(weights[present])
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss: -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative.")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'.")

        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float().clone())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss from raw unnormalized logits (B, K) and targets (B,)."""
        log_probs = F.log_softmax(logits, dim=1)
        targets = targets.long()
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(min=1e-8, max=1.0)

        focal_factor = (1.0 - pt) ** self.gamma
        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(dim=0, index=targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    loss_name: str,
    train_labels: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
    gamma: float = 2.0,
    weight_mode: str = "inverse",
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Factory for E3 class-imbalance loss ablation ('ce', 'weighted_ce', 'focal', 'weighted_focal')."""
    name = loss_name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss()

    if name in ("weighted_ce", "weighted_focal"):
        if train_labels is None or num_classes is None:
            raise ValueError(f"train_labels and num_classes are required for '{loss_name}'.")
        weights = compute_class_weights(train_labels, num_classes=num_classes, mode=weight_mode)
        if device is not None:
            weights = weights.to(device)
        if name == "weighted_ce":
            return nn.CrossEntropyLoss(weight=weights)
        return FocalLoss(alpha=weights, gamma=gamma)

    if name == "focal":
        return FocalLoss(alpha=None, gamma=gamma)

    raise ValueError(f"Unknown loss_name '{loss_name}'. Expected 'ce', 'weighted_ce', 'focal', or 'weighted_focal'.")
