"""Automated unit tests for Sadia Halima's baselines (B1, B2), features, and E8 noise stress."""

from __future__ import annotations

import numpy as np
import torch

from src.data import generate_synthetic_ecg_dataset
from src.evaluation.noise_stress import add_awgn_at_snr, evaluate_snr_stress_test
from src.features import FEATURE_NAMES, extract_batch_ecg_features
from src.models.mlp_baseline import MLPBaseline
from src.models.plain_cnn1d import Plain1DCNN


def test_handcrafted_ecg_features_and_mlp():
    data = generate_synthetic_ecg_dataset(n_cases=10, windows_per_case=3, seq_len=1000, fs=100, seed=5)
    feats = extract_batch_ecg_features(data["signals"][:6], fs=100)
    assert feats.shape == (6, len(FEATURE_NAMES))
    assert np.all(np.isfinite(feats))

    mlp = MLPBaseline(in_features=len(FEATURE_NAMES), num_classes=6)
    out = mlp(torch.from_numpy(feats))
    assert out.shape == (6, 6)
    out.sum().backward()


def test_plain_cnn1d_forward_and_params():
    model = Plain1DCNN(num_classes=6)
    x = torch.randn(4, 1, 5000)
    logits = model(x)
    assert logits.shape == (4, 6)
    logits.sum().backward()
    assert model.count_parameters() > 0


def test_snr_noise_stress_and_plot(tmp_path):
    data = generate_synthetic_ecg_dataset(n_cases=18, windows_per_case=4, seq_len=1000, fs=100, seed=9)
    clean = data["signals"][:8]
    noisy = add_awgn_at_snr(clean, snr_db=10.0, seed=1)
    sig_pow = np.mean(clean ** 2, axis=-1)
    noise_pow = np.mean((noisy - clean) ** 2, axis=-1)
    measured_snr = 10.0 * np.log10(sig_pow / noise_pow)
    assert np.allclose(measured_snr, 10.0, atol=1.0)

    model = Plain1DCNN(num_classes=len(data["class_names"]))
    test_idx = data["splits"]["test"]
    e8 = evaluate_snr_stress_test(
        model,
        test_signals=data["signals"][test_idx],
        test_labels=data["labels"][test_idx],
        class_names=data["class_names"],
        snr_levels_db=(20.0, 10.0, 5.0, 0.0),
    )
    assert len(e8["snr_curve"]) == 5
    assert 0.0 <= e8["degradation_area_macro_f1"] <= 1.0
