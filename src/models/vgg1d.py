"""1D VGG-Style Convolutional Neural Network for ECG Rhythm Classification.

Implements the VGG design philosophy from CS320 Week 13 (Simonyan & Zisserman, 2014):
uniform depth achieved by stacking small kernel=3 convolutions with ReLU nonlinearities
and periodic max-pooling downsampling, adapted to 1D single-lead ECG windows.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn


class VGG1DCNN(nn.Module):
    """1D VGG-style CNN with stacked kernel-3 convolutions and Global Average Pooling."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        stage_channels: Sequence[int] = (32, 64, 128, 256),
        convs_per_stage: Sequence[int] = (2, 2, 2, 2),
        pool_kernel: int = 2,
        dropout: float = 0.3,
        hidden_dim: int = 64,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if len(stage_channels) != len(convs_per_stage):
            raise ValueError("stage_channels and convs_per_stage must have the same length.")

        layers = []
        curr_ch = in_channels
        for out_ch, n_convs in zip(stage_channels, convs_per_stage):
            for _ in range(n_convs):
                layers.append(nn.Conv1d(curr_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=not use_batchnorm))
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(out_ch))
                layers.append(nn.ReLU(inplace=True))
                curr_ch = out_ch
            layers.append(nn.MaxPool1d(kernel_size=pool_kernel, stride=pool_kernel))

        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(curr_ch, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Random Kaiming initialization (no pretrained weights)."""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for input ECG tensor of shape (B, C, L)."""
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compare_stacked_3x3_vs_large_kernel(
    channels: int,
    large_kernel_size: int = 7,
) -> Dict[str, float]:
    """Compare stacked 1D k=3 layers against a single large kernel of equal receptive field.

    In 1D with stride 1 and no dilation, n stacked k=3 layers have receptive field 1 + 2*n.
    Setting 1 + 2*n = large_kernel_size gives n = (large_kernel_size - 1) // 2.
    Note: Unlike 2D (where 3*(3^2) = 27 < 7^2 = 49), in 1D stacking n k=3 layers uses
    3*n*C^2 weights vs large_kernel_size*C^2 weights, trading a modest weight increase for
    n intervening ReLU nonlinearities.
    """
    if large_kernel_size < 3 or large_kernel_size % 2 == 0:
        raise ValueError("large_kernel_size must be an odd integer >= 3.")

    n_layers = (large_kernel_size - 1) // 2
    large_weights = large_kernel_size * (channels ** 2)
    stacked_weights = n_layers * 3 * (channels ** 2)
    weight_ratio = stacked_weights / large_weights
    receptive_field = 1 + 2 * n_layers

    return {
        "n_stacked_k3_layers": float(n_layers),
        "receptive_field": float(receptive_field),
        "large_kernel_weights": float(large_weights),
        "stacked_k3_weights": float(stacked_weights),
        "weight_ratio_stacked_over_large": float(weight_ratio),
    }


def compute_cumulative_receptive_field(
    layers: Sequence[Tuple[int, int, int]],
) -> int:
    """Compute cumulative 1D receptive field R_L = 1 + sum((K_l - 1) * d_l * prod_{j<l} S_j).

    Each item in `layers` is (kernel_size, stride, dilation).
    """
    rf = 1
    stride_product = 1
    for kernel_size, stride, dilation in layers:
        rf += (kernel_size - 1) * dilation * stride_product
        stride_product *= stride
    return rf
