"""Automated unit and integration tests for Sadia Ahmad's CS320 ECG modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import (
    ECGWindowDataset,
    MemmapECGDataset,
    clean_ecg_window,
    extract_case_windows,
    generate_synthetic_ecg_dataset,
    label_window_from_intervals,
    load_halima_dataset,
    make_patient_disjoint_splits,
    parse_annotation_intervals,
)
from src.evaluation import (
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    patient_bootstrap_ci,
    save_confusion_matrix_plot,
    save_reliability_diagram,
)
from src.losses import FocalLoss, build_loss, compute_class_weights
from src.models import (
    Inception1DCNN,
    VGG1DCNN,
    compare_bottleneck_ops,
    compare_stacked_3x3_vs_large_kernel,
)
from src.models.vgg1d import compute_cumulative_receptive_field


def test_vgg1d_forward_and_receptive_field():
    model = VGG1DCNN(num_classes=5)
    x = torch.randn(4, 1, 5000)
    logits = model(x)
    assert logits.shape == (4, 5)
    loss = logits.sum()
    loss.backward()
    assert model.count_parameters() > 0

    cmp_info = compare_stacked_3x3_vs_large_kernel(channels=32, large_kernel_size=7)
    assert cmp_info["n_stacked_k3_layers"] == 3.0
    assert cmp_info["receptive_field"] == 7.0
    assert cmp_info["large_kernel_weights"] == 7.0 * (32 ** 2)
    assert cmp_info["stacked_k3_weights"] == 9.0 * (32 ** 2)
    assert cmp_info["weight_ratio_stacked_over_large"] == pytest.approx(9.0 / 7.0)

    rf = compute_cumulative_receptive_field([(3, 1, 1), (3, 1, 1), (3, 1, 1)])
    assert rf == 7


def test_inception1d_forward_and_bottleneck_savings():
    model = Inception1DCNN(num_classes=5)
    x = torch.randn(4, 1, 5000)
    logits = model(x)
    assert logits.shape == (4, 5)
    logits.sum().backward()
    assert model.count_parameters() > 0

    # Matches Week 13 bottleneck principle: 1x1 reduction sharply cuts weights & MACs
    stats = compare_bottleneck_ops(
        in_channels=192, seq_len=1000, bottleneck_channels=16, out_channels=32, kernel_size=5
    )
    assert stats["weights_with_bottleneck"] < stats["weights_without_bottleneck"]
    assert stats["reduction_percent"] > 80.0


def test_imbalance_losses_and_focal_loss():
    train_labels = np.array([0] * 50 + [1] * 20 + [2] * 5)
    weights = compute_class_weights(train_labels, num_classes=3, mode="inverse")
    assert weights.shape == (3,)
    # Rarest class must receive the largest weight
    assert weights[2] > weights[1] > weights[0]

    logits = torch.randn(8, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 0, 1, 0, 2, 1])

    for name in ("ce", "weighted_ce", "focal", "weighted_focal"):
        criterion = build_loss(name, train_labels=train_labels, num_classes=3, gamma=2.0)
        loss = criterion(logits, targets)
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0

    # Focal loss with gamma=0 and no alpha equals standard CrossEntropyLoss
    ce = torch.nn.CrossEntropyLoss()
    fl0 = FocalLoss(alpha=None, gamma=0.0)
    assert torch.isclose(ce(logits, targets), fl0(logits, targets), atol=1e-5)


def test_patient_disjoint_splits_have_zero_leakage():
    data = generate_synthetic_ecg_dataset(n_cases=30, windows_per_case=4, seq_len=500, fs=100, seed=123)
    splits = data["splits"]
    case_ids = data["case_ids"]

    tr_c = set(case_ids[splits["train"]].tolist())
    va_c = set(case_ids[splits["val"]].tolist())
    te_c = set(case_ids[splits["test"]].tolist())

    assert len(tr_c) > 0 and len(va_c) > 0 and len(te_c) > 0
    assert tr_c.isdisjoint(va_c)
    assert tr_c.isdisjoint(te_c)
    assert va_c.isdisjoint(te_c)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(case_ids)


def test_dataset_normalization():
    signals = np.random.randn(6, 500).astype(np.float32) * 5.0 + 10.0
    labels = np.array([0, 1, 2, 0, 1, 2])
    cases = np.array([1, 1, 2, 2, 3, 3])
    ds = ECGWindowDataset(signals, labels, cases, normalize=True)
    x0, y0, cid0 = ds[0]
    assert x0.shape == (1, 500)
    assert abs(float(x0.mean())) < 1e-4
    assert abs(float(x0.std(unbiased=False)) - 1.0) < 1e-3
    assert int(y0) == 0 and cid0 == 1


def test_metrics_and_patient_bootstrap_ci(tmp_path):
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    y_prob = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.80, 0.15, 0.05],
            [0.10, 0.80, 0.10],
            [0.20, 0.70, 0.10],
            [0.10, 0.20, 0.70],
            [0.45, 0.40, 0.15],  # misclassified
            [0.90, 0.05, 0.05],
            [0.10, 0.85, 0.05],
        ]
    )
    case_ids = np.array([10, 10, 20, 20, 30, 30, 40, 40])
    metrics = compute_classification_metrics(y_true, y_prob, class_names=["A", "B", "C"])
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert metrics["macro_pr_auc"] is not None

    ci = patient_bootstrap_ci(y_true, y_prob, case_ids, n_bootstrap=40, seed=7)
    assert ci["n_cases"] == 4
    assert ci["macro_f1"]["ci_low"] <= ci["macro_f1"]["mean"] <= ci["macro_f1"]["ci_high"]

    cm_path = save_confusion_matrix_plot(
        metrics["confusion_matrix_counts"],
        metrics["confusion_matrix_normalized"],
        metrics["class_names"],
        tmp_path / "cm.png",
    )
    assert cm_path.exists()


def test_ece_and_temperature_scaling(tmp_path):
    # Overconfident miscalibrated validation logits -> temperature scaling should raise T > 1 and reduce val NLL
    rng = np.random.default_rng(0)
    n = 200
    val_labels = rng.integers(0, 3, size=n)
    raw = rng.normal(0.0, 1.0, size=(n, 3))
    for i, lbl in enumerate(val_labels):
        raw[i, lbl] += 1.2
    overconfident_logits = raw * 4.0  # artificially overconfident

    probs_before = torch.softmax(torch.tensor(overconfident_logits, dtype=torch.float32), dim=1).numpy()
    ece_before = compute_ece(val_labels, probs_before, n_bins=10)

    scaler = TemperatureScaler()
    fit_info = scaler.fit(overconfident_logits, val_labels)
    assert fit_info["temperature"] > 1.0
    assert fit_info["val_nll_after"] <= fit_info["val_nll_before"] + 1e-6

    probs_after = scaler.predict_probs(overconfident_logits)
    ece_after = compute_ece(val_labels, probs_after, n_bins=10)
    assert ece_after["ece"] < ece_before["ece"]

    rel_path = save_reliability_diagram(
        ece_before=ece_before,
        ece_after=ece_after,
        temperature=fit_info["temperature"],
        output_path=tmp_path / "rel.png",
    )
    assert rel_path.exists()


def test_vitaldb_annotation_parsing_and_windowing():
    # Simulate 30s recording from t=100s to t=130s at 500 Hz (total signal length = 140s * 500)
    # 100-110s: N (clean)
    # 110-120s: Noise (must be excluded)
    # 120-130s: AFIB/AFL with Start1/End1 empty-rhythm boundary rows & bad_signal_quality=True
    rows = []
    for t in np.arange(100.5, 110.0, 1.0):
        rows.append({"time_second": t, "beat_type": "N", "rhythm_label": "N", "bad_signal_quality": False, "bad_signal_quality_label": ""})
    for t in np.arange(110.5, 120.0, 1.0):
        rows.append({"time_second": t, "beat_type": "", "rhythm_label": "Noise", "bad_signal_quality": True, "bad_signal_quality_label": ""})
    rows.append({"time_second": 120.1, "beat_type": "", "rhythm_label": "", "bad_signal_quality": True, "bad_signal_quality_label": "Start1"})
    for t in np.arange(120.5, 130.0, 1.0):
        rows.append({"time_second": t, "beat_type": "N", "rhythm_label": "AFIB/AFL", "bad_signal_quality": True, "bad_signal_quality_label": ""})
    rows.append({"time_second": 129.9, "beat_type": "", "rhythm_label": "", "bad_signal_quality": True, "bad_signal_quality_label": "End1"})

    ann_df = pd.DataFrame(rows)
    fs = 500
    t_axis = np.arange(140 * fs) / fs
    ecg = np.sin(2 * np.pi * 1.2 * t_axis).astype(np.float32)

    signals, labels, bad_flags, starts, stats = extract_case_windows(
        case_id=1002,
        ecg_signal=ecg,
        ann_df=ann_df,
        analysis_start=100.0,
        analysis_end=130.0,
        sample_rate=fs,
        window_sec=10.0,
        stride_sec=10.0,
        min_purity=0.90,
    )

    assert len(signals) == 2
    assert signals[0].shape == (5000,)
    assert labels == ["N", "AFIB/AFL"]
    assert bad_flags == [False, True]
    assert starts == [100.0, 120.0]
    assert stats["valid"] == 2
    assert stats["excluded_noise"] == 1

    # Ambiguous 50/50 split window should be dropped
    intervals, bad_t = parse_annotation_intervals(ann_df, analysis_start=100.0, analysis_end=130.0)
    lbl_amb, status_amb, _ = label_window_from_intervals(intervals, bad_t, 105.0, 115.0, min_purity=0.90)
    assert lbl_amb is None and status_amb in ("ambiguous", "excluded_noise")

    # Flatline waveform must be rejected by clean_ecg_window
    assert clean_ecg_window(np.ones(5000, dtype=np.float32), expected_len=5000) is None


def test_halima_protocol_loader(tmp_path):
    from src.config import MAIN_CLASSES

    proc_dir = tmp_path / "processed"
    split_dir = tmp_path / "splits"
    proc_dir.mkdir()
    split_dir.mkdir()

    # 12 clean main-task windows across 6 patients + 2 non-main-task rows
    n_total = 14
    X = np.random.randn(n_total, 5000).astype(np.float32)
    np.save(proc_dir / "w10_s10_X.npy", X)

    case_ids = [10, 10, 20, 20, 30, 30, 40, 40, 50, 50, 60, 60, 10, 20]
    labels = [MAIN_CLASSES[i % 6] for i in range(12)] + ["Noise", "AVB"]
    quality = ["clean"] * 12 + ["noise", "clean"]
    main_task = [True] * 12 + [False, False]
    meta = pd.DataFrame(
        {
            "window_id": np.arange(n_total),
            "case_id": case_ids,
            "start_sec": np.arange(n_total) * 10.0,
            "n_beats": [10] * n_total,
            "label": labels,
            "quality": quality,
            "main_task": main_task,
        }
    )
    meta.to_csv(proc_dir / "w10_s10_meta.csv", index=False)

    split_df = pd.DataFrame(
        {
            "case_id": [10, 20, 30, 40, 50, 60],
            "split": ["train", "train", "train", "train", "val", "test"],
        }
    )
    split_df.to_csv(split_dir / "patient_p0.csv", index=False)

    bundle = load_halima_dataset(partition=0, proc_dir=proc_dir, split_dir=split_dir)
    assert bundle["protocol"] == "halima"
    assert bundle["class_names"] == list(MAIN_CLASSES)
    assert len(bundle["splits"]["train"]) == 8
    assert len(bundle["splits"]["val"]) == 2
    assert len(bundle["splits"]["test"]) == 2

    ds = MemmapECGDataset(
        bundle["X_memmap"],
        bundle["splits"]["train"],
        bundle["labels"],
        bundle["case_ids"],
        mu=bundle["mu"],
        sd=bundle["sd"],
    )
    x0, y0, c0 = ds[0]
    assert x0.shape == (1, 5000)
    assert 0 <= int(y0) < 6
    assert c0 in (10, 20, 30, 40)

