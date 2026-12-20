"""Waveform augmentations for the H4 regularization and augmentation ablation."""

from .waveform_aug import add_noise_snr, amplitude_scale, random_augment, time_shift

__all__ = ["time_shift", "amplitude_scale", "add_noise_snr", "random_augment"]
