"""Waveform augmentations. Every function takes one window of shape (1, L) and returns (1, L).

They run on the raw amplitude, before normalization, so that amplitude scaling has an effect.
Augmentation is training-only. The validation and test sets are never augmented.
"""
from __future__ import annotations

import torch


def time_shift(x: torch.Tensor, max_shift: int = 250) -> torch.Tensor:
    """Shift the window left or right by a random number of samples (at most 0.5 s at 500 Hz).

    I zero-pad instead of using torch.roll. A circular roll would glue the end of the window
    onto its start, creating an artificial jump that is not in real ECG.
    """
    L = x.shape[-1]
    s = int(torch.randint(-max_shift, max_shift + 1, (1,)))
    out = torch.zeros_like(x)
    if s >= 0:
        out[..., s:] = x[..., :L - s]
    else:
        out[..., :L + s] = x[..., -s:]
    return out


def amplitude_scale(x: torch.Tensor, low: float = 0.8, high: float = 1.2) -> torch.Tensor:
    """Multiply the whole window by one random factor in [low, high]. Simulates gain differences between recorders."""
    factor = float(torch.empty(1).uniform_(low, high))
    return x * factor


def add_noise_snr(x: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Add white Gaussian noise so the signal-to-noise ratio equals snr_db (in dB).

    Noise power = signal power / 10^(SNR/10). The same function is reused for the E8 stress test.
    """
    p_signal = x.pow(2).mean()
    p_noise = p_signal / (10 ** (snr_db / 10))
    return x + torch.randn_like(x) * p_noise.sqrt()


def random_augment(x: torch.Tensor, shift: bool = False, scale: bool = False, noise: bool = False,
                   p_shift: float = 0.5, p_scale: float = 0.5, p_noise: float = 0.3,
                   noise_snr_db=(20.0, 35.0)) -> torch.Tensor:
    """Apply each enabled augmentation independently, each with its own probability."""
    if shift and torch.rand(1) < p_shift:
        x = time_shift(x)
    if scale and torch.rand(1) < p_scale:
        x = amplitude_scale(x)
    if noise and torch.rand(1) < p_noise:
        snr = float(torch.empty(1).uniform_(*noise_snr_db))
        x = add_noise_snr(x, snr)
    return x
