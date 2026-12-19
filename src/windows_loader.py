"""Reads the shared data protocol written by Sadia Halima (src/preprocess.py, src/make_splits.py).

Files this module reads (all produced by her pipeline, none created here):
  data/processed/w10_s10_X.npy      (N, 5000) float32, one row per window
  data/processed/w10_s10_meta.csv   one row per window; row i of X <-> window_id == i
  splits/patient_p{k}.csv           case_id, split      (patient-disjoint, locked)
  splits/random_window_p{k}.csv     window_id, split    (H1 reference only, not used for my models)

This is the ONLY file in my code that knows those formats. If the format changes, fix it here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch

from src.config import PROC_DIR, SPLIT_DIR, MAIN_CLASSES, SEED

TAG = 'w10_s10'                                   # 10 s windows, stride 10 s (Halima's fixed decision)
CLASS_TO_ID = {c: i for i, c in enumerate(MAIN_CLASSES)}  # 6 classes, same order as config.py
NUM_CLASSES = len(MAIN_CLASSES)


@dataclass
class Windows:
    X: np.ndarray        # memory-mapped (N, 5000) so the full array is not loaded into RAM
    meta: pd.DataFrame   # one row per window


def load_windows(tag: str = TAG) -> Windows:
    """Load the windowed signal and its metadata, checking that the two files line up."""
    X = np.load(PROC_DIR / f'{tag}_X.npy', mmap_mode='r')
    meta = pd.read_csv(PROC_DIR / f'{tag}_meta.csv')
    if len(X) != len(meta):
        raise ValueError(f'X has {len(X)} rows but meta has {len(meta)}')
    # Row i of X must be window i. Checking this catches a silent misalignment before any training.
    if not np.array_equal(meta.window_id.to_numpy(), np.arange(len(meta))):
        raise ValueError('window_id must equal the row index of X')
    return Windows(X=X, meta=meta)


def labels_for(meta: pd.DataFrame) -> np.ndarray:
    """Integer class per window (0..5). Windows outside the 6 main classes get -1 and are never used for training."""
    y = np.full(len(meta), -1, dtype=np.int64)
    m = meta.main_task.to_numpy(dtype=bool)
    y[m] = meta.label[m].map(CLASS_TO_ID).to_numpy()
    return y


def split_indices(split_kind: str, partition: int, meta: pd.DataFrame) -> dict:
    """Return {'train','val','test'} -> array of window_ids, using only main-task windows.

    split_kind = 'patient' (the proposal's main protocol) or 'random' (H1 leakage reference).
    For the patient split we also re-check that no case_id appears in two partitions.
    """
    main_mask = meta.main_task.to_numpy(dtype=bool)
    if split_kind == 'patient':
        sp = pd.read_csv(SPLIT_DIR / f'patient_p{partition}.csv')
        case_to_split = dict(zip(sp.case_id.astype(int), sp.split))
        split_col = meta.case_id.astype(int).map(case_to_split)
    elif split_kind == 'random':
        sp = pd.read_csv(SPLIT_DIR / f'random_window_p{partition}.csv')
        split_col = meta.window_id.map(dict(zip(sp.window_id, sp.split)))
    else:
        raise ValueError(f"split_kind must be 'patient' or 'random', got {split_kind!r}")

    # Non-main windows get NaN here, so they are excluded from every split.
    split_col = split_col.where(main_mask)
    wid = meta.window_id.to_numpy()
    out = {s: wid[(split_col == s).to_numpy()] for s in ('train', 'val', 'test')}

    if sum(len(v) for v in out.values()) != main_mask.sum():
        raise ValueError('some main-task windows have no split assignment; check the split files')

    if split_kind == 'patient':
        cases = {s: set(meta.case_id.to_numpy()[out[s]].tolist()) for s in out}
        assert cases['train'].isdisjoint(cases['val']), 'patient leakage: train/val'
        assert cases['train'].isdisjoint(cases['test']), 'patient leakage: train/test'
        assert cases['val'].isdisjoint(cases['test']), 'patient leakage: val/test'
    return out


def global_norm_stats(X, ids, n: int = 2000, seed: int = SEED):
    """Mean and std of raw amplitude, estimated from TRAINING windows only (no test leakage).

    I use one global scale instead of per-window z-scoring. Per-window z-scoring removes the
    amplitude, so the amplitude-scaling augmentation in H4 would have no effect at all.
    """
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ids, size=min(n, len(ids)), replace=False))
    sample = np.asarray(X[pick], dtype=np.float64)
    return float(sample.mean()), float(sample.std() + 1e-6)


class WindowDataset(Dataset):
    """One window per item. Augmentation (training only) runs on the RAW amplitude, before normalization."""

    def __init__(self, X, ids, y, cases, mu: float, sd: float, augment=None):
        self.X = X
        self.ids = np.asarray(ids, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.int64)
        self.cases = np.asarray(cases, dtype=np.int64)
        self.mu, self.sd = mu, sd
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        # Shape (1, 5000): one input channel, matching Conv1d(in_ch=1).
        x = torch.from_numpy(np.array(self.X[self.ids[i]], dtype=np.float32)).unsqueeze(0)
        if self.augment is not None:
            x = self.augment(x)
        x = (x - self.mu) / self.sd
        return x, int(self.y[i]), int(self.cases[i]), int(self.ids[i])
