"""Handcrafted ECG, HRV, QRS, and spectral features for Baseline B1 (MLP).

Extracts 20 deterministic numerical features per fixed-length ECG window using
bandpass filtering, adaptive R-peak detection, RR-interval statistics, amplitude
statistics, and Welch power spectral density.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis, skew


FEATURE_NAMES: List[str] = [
    "mean_hr_bpm",
    "std_hr_bpm",
    "mean_rr_ms",
    "std_rr_ms",
    "rmssd_ms",
    "pnn50",
    "cv_rr",
    "min_rr_ms",
    "max_rr_ms",
    "num_beats",
    "amp_mean",
    "amp_std",
    "amp_ptp",
    "amp_skew",
    "amp_kurtosis",
    "qrs_energy_ratio",
    "dominant_freq_hz",
    "spectral_entropy",
    "bandpower_low_05_5",
    "bandpower_high_15_40",
]


def _bandpass_qrs(signal: np.ndarray, fs: int) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (5-15 Hz) to emphasize QRS complexes."""
    nyq = 0.5 * fs
    low = min(5.0 / nyq, 0.90)
    high = min(15.0 / nyq, 0.95)
    if low >= high or len(signal) < 15:
        return signal - np.mean(signal)
    b, a = butter(2, [low, high], btype="band")
    return filtfilt(b, a, signal)


def extract_window_ecg_features(signal: np.ndarray, fs: int = 500) -> np.ndarray:
    """Extract 20 handcrafted ECG features from a 1D ECG window."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    if len(x) == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    x_std = float(np.std(x))
    x_norm = (x - float(np.mean(x))) / (x_std + 1e-6)

    qrs_sig = _bandpass_qrs(x_norm, fs=fs)
    qrs_sq = qrs_sig ** 2
    min_dist = max(1, int(0.25 * fs))
    prom = max(0.25 * float(np.std(qrs_sq)), 1e-4)
    peaks, _ = find_peaks(qrs_sq, distance=min_dist, prominence=prom)

    if len(peaks) >= 2:
        rr_ms = np.diff(peaks) * (1000.0 / fs)
        valid_rr = rr_ms[(rr_ms >= 250.0) & (rr_ms <= 3000.0)]
        if len(valid_rr) == 0:
            valid_rr = rr_ms
        hr = 60000.0 / np.maximum(valid_rr, 1.0)
        mean_hr = float(np.mean(hr))
        std_hr = float(np.std(hr))
        mean_rr = float(np.mean(valid_rr))
        std_rr = float(np.std(valid_rr))
        if len(valid_rr) >= 2:
            diff_rr = np.diff(valid_rr)
            rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))
            pnn50 = float(np.mean(np.abs(diff_rr) > 50.0))
        else:
            rmssd = 0.0
            pnn50 = 0.0
        cv_rr = float(std_rr / (mean_rr + 1e-6))
        min_rr = float(np.min(valid_rr))
        max_rr = float(np.max(valid_rr))
    else:
        mean_hr = std_hr = 0.0
        mean_rr = std_rr = rmssd = pnn50 = cv_rr = min_rr = max_rr = 0.0

    amp_mean = float(np.mean(x))
    amp_ptp = float(np.ptp(x))
    amp_skew = float(skew(x_norm)) if x_std > 1e-6 else 0.0
    amp_kurt = float(kurtosis(x_norm)) if x_std > 1e-6 else 0.0

    nperseg = min(len(x_norm), max(64, fs * 2))
    freqs, psd = welch(x_norm, fs=fs, nperseg=nperseg)
    psd_sum = float(np.sum(psd)) + 1e-12
    psd_prob = psd / psd_sum

    bp_low = float(np.sum(psd[(freqs >= 0.5) & (freqs < 5.0)]) / psd_sum)
    bp_qrs = float(np.sum(psd[(freqs >= 5.0) & (freqs < 15.0)]) / psd_sum)
    bp_high = float(np.sum(psd[(freqs >= 15.0) & (freqs <= 40.0)]) / psd_sum)
    dom_freq = float(freqs[int(np.argmax(psd))]) if len(freqs) > 0 else 0.0
    spec_ent = float(-np.sum(psd_prob * np.log(psd_prob + 1e-12)) / np.log(max(len(psd_prob), 2)))

    feats = np.array(
        [
            mean_hr, std_hr, mean_rr, std_rr, rmssd, pnn50, cv_rr, min_rr, max_rr,
            float(len(peaks)), amp_mean, x_std, amp_ptp, amp_skew, amp_kurt,
            bp_qrs, dom_freq, spec_ent, bp_low, bp_high,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_batch_ecg_features(signals: np.ndarray, fs: int = 500) -> np.ndarray:
    """Extract (N, 20) feature matrix from (N, L) or (N, 1, L) array/memmap."""
    n = len(signals)
    feats = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        row = np.asarray(signals[i], dtype=np.float32)
        if row.ndim == 2:
            row = row[0]
        feats[i] = extract_window_ecg_features(row, fs=fs)
    return feats
