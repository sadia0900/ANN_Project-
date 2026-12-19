"""Pure helper functions for E5. No model is needed here, so each function can be tested on its own.

Beat positions come from the annotation files. Each annotated beat's time_second is the R-peak time
(Halima's check_alignment.py confirmed that the annotation lines sit on the R-peaks). This gives
me an R-peak reference per window without any extra detector. P waves are NOT annotated,
so the P-wave part of the clinical check is not possible from these files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import ANN_DIR, FS


def load_beat_times(case_id: int) -> np.ndarray:
    """Annotated beat times (seconds from recording start) for one case, using the same filter as preprocess.py."""
    path = ANN_DIR / f'Annotation_file_{int(case_id)}.csv'
    if not path.exists():
        raise FileNotFoundError(f'annotation file missing: {path}. It is needed for the QRS check.')
    d = pd.read_csv(path).sort_values('time_second')
    # Keep rows that carry a rhythm label, dropping the Start and End markers (same as preprocess.py).
    d = d[d.rhythm_label.notna() & ~d.beat_type.isin(['Start', 'End'])]
    return d.time_second.to_numpy(dtype=float)


def beat_sample_indices(beat_times, start_sec: float, win_sec: float = 10.0, fs: int = FS) -> np.ndarray:
    """Convert beat times to sample indices inside one window that starts at start_sec.

    Sample i of the window is at time start_sec + i / fs, so the index is (t - start_sec) * fs.
    Beats outside the window are dropped.
    """
    t = np.asarray(beat_times, dtype=float)
    rel = np.round((t - start_sec) * fs).astype(int)
    L = int(round(win_sec * fs))
    return rel[(rel >= 0) & (rel < L)]


def beat_mask(idx, L: int = 5000, half_width: int = 50) -> np.ndarray:
    """Boolean mask that is True within +-half_width samples (+-100 ms at 500 Hz) of each beat index."""
    mask = np.zeros(L, dtype=bool)
    for i in idx:
        mask[max(0, i - half_width):min(L, i + half_width + 1)] = True
    return mask


def confusion_table(y_true, y_pred, class_names) -> pd.DataFrame:
    """Counts table with true classes as rows and predicted classes as columns."""
    k = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    df = pd.DataFrame(cm, index=[f'true_{c}' for c in class_names],
                      columns=[f'pred_{c}' for c in class_names])
    df.index.name = 'true_class'
    return df


def error_rate_by(df: pd.DataFrame, group_col: str, min_n: int = 1) -> pd.DataFrame:
    """Error rate (1 - accuracy) and window count for each value of group_col. df needs a boolean 'correct' column."""
    g = df.groupby(group_col).agg(n=('correct', 'size'), error_rate=('correct', lambda s: 1.0 - s.mean()))
    return g[g.n >= min_n].sort_values('error_rate', ascending=False)
