"""Step 21: handcrafted features for B1 (MLP): heart rate, RR/HRV, QRS, simple signal stats.
Computed ONCE for every window from the RAW (un-normalised) signal and saved to
data/processed/<tag>_features.csv. Nothing here is fitted on data, so there is no leakage;
standardisation (which IS fitted) happens later, on the training split only.

Usage: python -m src.handcrafted_features --win 10 --stride 10          (add --limit 500 to test quickly)
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk
from joblib import Parallel, delayed
from scipy.signal import welch
from scipy.stats import skew, kurtosis

from src.config import PROC_DIR, FS

FEATURES = [
    'n_peaks', 'mean_hr', 'mean_rr', 'median_rr', 'sdnn', 'rmssd', 'pnn50', 'pnn20',
    'rr_min', 'rr_max', 'rr_range', 'rr_cv', 'nrmssd', 'sd1', 'sd2', 'sd1_sd2',
    'r_amp', 'qrs_width_ms', 'qrs_max_slope',
    'sig_std', 'sig_skew', 'sig_kurt', 'qrs_band_ratio', 'low_band_ratio',
]


def window_features(x, fs=FS):
    """Features of one raw ECG window. Entries that cannot be computed stay NaN."""
    f = dict.fromkeys(FEATURES, np.nan)

    # --- whole-window statistics (always computable) ---
    f['sig_std'] = float(np.std(x))
    f['sig_skew'] = float(skew(x))
    f['sig_kurt'] = float(kurtosis(x))
    freqs, pxx = welch(x, fs=fs, nperseg=1024)
    total = pxx[(freqs >= 0.5) & (freqs <= 40)].sum() + 1e-12
    f['qrs_band_ratio'] = float(pxx[(freqs >= 5) & (freqs <= 25)].sum() / total)  # QRS energy share
    f['low_band_ratio'] = float(pxx[(freqs >= 0.5) & (freqs <= 3)].sum() / total)  # P/T/baseline share

    # --- R-peak detection on the cleaned signal ---
    try:
        clean = nk.ecg_clean(x, sampling_rate=fs, method='neurokit')
        _, info = nk.ecg_peaks(clean, sampling_rate=fs, method='neurokit')
        peaks = np.asarray(info['ECG_R_Peaks'], dtype=int)
    except Exception:
        peaks = np.array([], dtype=int)
        clean = x
    f['n_peaks'] = len(peaks)
    if len(peaks) < 3:                      # too few beats: rhythm features undefined
        return f                            # (imputed later with TRAIN medians + n_peaks tells the model)

    # --- RR interval / HRV features (seconds) ---
    rr = np.diff(peaks) / fs
    d = np.diff(rr)
    mean_rr = rr.mean()
    f['mean_rr'] = mean_rr
    f['median_rr'] = float(np.median(rr))
    f['mean_hr'] = 60.0 / mean_rr
    f['sdnn'] = rr.std(ddof=1)
    f['rr_min'], f['rr_max'] = rr.min(), rr.max()
    f['rr_range'] = rr.max() - rr.min()
    f['rr_cv'] = f['sdnn'] / mean_rr                    # irregularity, high in atrial fibrillation
    if len(d) >= 1:
        f['rmssd'] = float(np.sqrt(np.mean(d ** 2)))
        f['pnn50'] = float(np.mean(np.abs(d) > 0.050))
        f['pnn20'] = float(np.mean(np.abs(d) > 0.020))
        f['nrmssd'] = f['rmssd'] / mean_rr
        f['sd1'] = f['rmssd'] / np.sqrt(2)              # Poincare short-term variability
        sd2_sq = 2 * f['sdnn'] ** 2 - 0.5 * f['rmssd'] ** 2
        f['sd2'] = float(np.sqrt(max(sd2_sq, 0.0)))     # Poincare long-term variability
        f['sd1_sd2'] = f['sd1'] / f['sd2'] if f['sd2'] > 0 else np.nan

    # --- QRS features (approximate: from the signal, not a full delineation) ---
    grad = np.abs(np.gradient(clean)) * fs
    half = int(0.10 * fs)                               # look +-100 ms around each R-peak
    base = np.median(clean)
    amps, widths, slopes = [], [], []
    for p in peaks:
        lo, hi = max(p - half, 0), min(p + half + 1, len(clean))
        seg = grad[lo:hi]
        amps.append(clean[p] - base)
        slopes.append(seg.max())
        above = np.where(seg >= 0.2 * seg.max())[0]     # where the slope is steep = the QRS complex
        widths.append((above[-1] - above[0]) / fs * 1000.0)
    f['r_amp'] = float(np.median(amps))
    f['qrs_width_ms'] = float(np.median(widths))
    f['qrs_max_slope'] = float(np.median(slopes))
    return f


def _chunk(path, idx):
    warnings.filterwarnings('ignore')
    X = np.load(path, mmap_mode='r')
    return [window_features(np.asarray(X[i], dtype=np.float64)) for i in idx]


def main(win_sec, stride_sec, limit):
    tag = f'w{win_sec:g}_s{stride_sec:g}'
    path = PROC_DIR / f'{tag}_X.npy'
    meta = pd.read_csv(PROC_DIR / f'{tag}_meta.csv')
    n = len(meta) if not limit else min(limit, len(meta))
    chunks = np.array_split(np.arange(n), max(1, n // 200))
    res = Parallel(n_jobs=-1, verbose=5)(delayed(_chunk)(path, c) for c in chunks)
    feats = pd.DataFrame([r for chunk in res for r in chunk], columns=FEATURES)
    feats.insert(0, 'window_id', meta.window_id.values[:n])
    out = PROC_DIR / f'{tag}_features.csv'
    feats.to_csv(out, index=False)
    print('\nsaved', feats.shape, '->', out)

    # --- sanity checks ---
    m = meta.iloc[:n].reset_index(drop=True)
    print('windows with < 3 detected peaks:', int((feats.n_peaks < 3).sum()),
          f'({(feats.n_peaks < 3).mean():.2%})')
    diff = (feats.n_peaks - m.n_beats).abs()
    print('detected peaks within +-1 of the annotated beat count:', f'{(diff <= 1).mean():.1%}',
          '| within +-2:', f'{(diff <= 2).mean():.1%}')
    mm = m[m.main_task]
    print('\nmedian features per class (main task):')
    show = feats.merge(mm[['window_id', 'label']], on='window_id')
    print(show.groupby('label')[['mean_hr', 'rr_cv', 'rmssd', 'pnn50', 'qrs_width_ms', 'r_amp']].median().round(3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', type=float, default=10)
    ap.add_argument('--stride', type=float, default=10)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    main(a.win, a.stride, a.limit)
