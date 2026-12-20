"""Preprocessing utilities for the PhysioNet VitalDB Arrhythmia Database (v1.0.0).

Links PhysioNet annotation CSVs (`Annotation_file_<case_id>.csv`) and `metadata.csv`
with raw Lead II ECG (`ECG_II`) waveforms fetched via `vitaldb`, producing fixed-length
10-second (5,000-sample @ 500 Hz) windows with >=90% single-rhythm coverage.
"""

from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PHYSIONET_BASE_URL = "https://physionet.org/files/vitaldb-arrhythmia/1.0.0"
PHYSIONET_ZIP_URL = "https://physionet.org/content/vitaldb-arrhythmia/get-zip/1.0.0/"
EXCLUDED_RHYTHMS = {"Noise", "Unclassifiable"}


def _urlopen_with_retry(url: str, timeout: int = 60, max_retries: int = 5) -> bytes:
    """Fetch URL bytes with exponential backoff on transient HTTP 429/5xx or network errors."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt == max_retries - 1:
                raise
        time.sleep(min(2.0 ** attempt, 16.0))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def download_file_if_missing(url: str, dest_path: Path, timeout: int = 30) -> Path:
    """Download a static PhysioNet file once with retries and cache it locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path
    data = _urlopen_with_retry(url, timeout=timeout, max_retries=5)
    dest_path.write_bytes(data)
    return dest_path


def download_physionet_annotations(
    raw_dir: str | Path,
    case_ids: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, Path]:
    """Download `metadata.csv` and `Annotation_Files/*.csv` via the 3.5 MB PhysioNet ZIP."""
    raw_root = Path(raw_dir)
    meta_path = raw_root / "metadata.csv"
    ann_dir = raw_root / "Annotation_Files"
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Fast single-request ZIP download if metadata.csv or annotation files are missing
    existing_ann = list(ann_dir.glob("Annotation_file_*.csv"))
    if not (meta_path.exists() and len(existing_ann) >= 482):
        try:
            zip_bytes = _urlopen_with_retry(PHYSIONET_ZIP_URL, timeout=60, max_retries=5)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel_parts = Path(member.filename).parts
                    # Strip top-level archive folder name
                    inner_rel = Path(*rel_parts[1:]) if len(rel_parts) > 1 else Path(rel_parts[0])
                    if inner_rel.name == "metadata.csv" or (
                        len(inner_rel.parts) == 2 and inner_rel.parts[0] == "Annotation_Files"
                    ):
                        target = raw_root / inner_rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())
        except Exception:
            # Fallback to per-file download with retries if ZIP endpoint fails
            download_file_if_missing(f"{PHYSIONET_BASE_URL}/metadata.csv", meta_path)

    if not meta_path.exists():
        download_file_if_missing(f"{PHYSIONET_BASE_URL}/metadata.csv", meta_path)

    meta_df = pd.read_csv(meta_path)
    target_cases = list(case_ids) if case_ids is not None else meta_df["case_id"].astype(int).tolist()
    for cid in target_cases:
        fname = f"Annotation_file_{int(cid)}.csv"
        if not (ann_dir / fname).exists():
            download_file_if_missing(f"{PHYSIONET_BASE_URL}/Annotation_Files/{fname}", ann_dir / fname)

    return meta_df, ann_dir


def parse_annotation_intervals(
    ann_df: pd.DataFrame,
    analysis_start: Optional[float] = None,
    analysis_end: Optional[float] = None,
    max_half_gap_sec: float = 2.5,
) -> Tuple[List[Tuple[float, float, str]], np.ndarray]:
    """Convert beat/event rows from `Annotation_file_<case_id>.csv` into time intervals.

    Boundary rows (e.g. `bad_signal_quality_label` Start1/End1) have empty `rhythm_label`
    and are ignored when building rhythm intervals, while `bad_signal_quality == True`
    timestamps are returned separately for Experiment E5 signal-quality flagging.
    """
    if ann_df.empty:
        return [], np.empty(0, dtype=np.float64)

    df = ann_df.copy()
    df["time_second"] = pd.to_numeric(df["time_second"], errors="coerce")
    df = df.dropna(subset=["time_second"]).sort_values("time_second").reset_index(drop=True)

    # Extract bad-signal-quality timestamps (handles boolean or string 'True'/'False')
    if "bad_signal_quality" in df.columns:
        bsq_mask = df["bad_signal_quality"].astype(str).str.strip().str.lower() == "true"
        bad_times = df.loc[bsq_mask, "time_second"].to_numpy(dtype=np.float64)
    else:
        bad_times = np.empty(0, dtype=np.float64)

    rhythm_series = df["rhythm_label"].fillna("").astype(str).str.strip()
    valid_df = df.loc[rhythm_series != ""].copy()
    valid_df["rhythm_label"] = rhythm_series.loc[rhythm_series != ""]

    if valid_df.empty:
        return [], bad_times

    times = valid_df["time_second"].to_numpy(dtype=np.float64)
    labels = valid_df["rhythm_label"].tolist()

    t_min = float(analysis_start) if analysis_start is not None else float(times[0])
    t_max = float(analysis_end) if analysis_end is not None else float(times[-1])

    intervals: List[Tuple[float, float, str]] = []
    n = len(times)
    for i in range(n):
        t_cur = times[i]
        if i == 0:
            left = max(t_min, t_cur - max_half_gap_sec)
        else:
            left = max(t_cur - max_half_gap_sec, 0.5 * (times[i - 1] + t_cur))

        if i == n - 1:
            right = min(t_max, t_cur + max_half_gap_sec)
        else:
            right = min(t_cur + max_half_gap_sec, 0.5 * (t_cur + times[i + 1]))

        if right > left:
            intervals.append((float(left), float(right), labels[i]))

    return intervals, bad_times


def label_window_from_intervals(
    intervals: Sequence[Tuple[float, float, str]],
    bad_times: np.ndarray,
    w_start: float,
    w_end: float,
    min_purity: float = 0.90,
    min_annotated_coverage: float = 0.80,
) -> Tuple[Optional[str], str, bool]:
    """Assign a rhythm label to [w_start, w_end) if one rhythm covers >= min_purity.

    Returns:
        (rhythm_label_or_None, status, bad_signal_quality)
        where status is one of: 'valid', 'excluded_noise', 'excluded_unclassifiable',
        'ambiguous', or 'unannotated'.
    """
    window_dur = w_end - w_start
    if window_dur <= 0:
        return None, "unannotated", False

    dur_by_rhythm: Dict[str, float] = {}
    total_covered = 0.0

    for left, right, r_label in intervals:
        if right <= w_start:
            continue
        if left >= w_end:
            break
        ov = min(right, w_end) - max(left, w_start)
        if ov > 0:
            dur_by_rhythm[r_label] = dur_by_rhythm.get(r_label, 0.0) + ov
            total_covered += ov

    has_bad_quality = bool(np.any((bad_times >= w_start) & (bad_times < w_end))) if len(bad_times) > 0 else False

    if total_covered < min_annotated_coverage * window_dur or not dur_by_rhythm:
        return None, "unannotated", has_bad_quality

    dom_label, dom_dur = max(dur_by_rhythm.items(), key=lambda kv: kv[1])

    # If Noise or Unclassifiable is dominant or exceeds (1 - min_purity), exclude from main task
    noise_dur = dur_by_rhythm.get("Noise", 0.0)
    uncl_dur = dur_by_rhythm.get("Unclassifiable", 0.0)
    if dom_label == "Noise" or noise_dur > (1.0 - min_purity) * window_dur:
        return None, "excluded_noise", has_bad_quality
    if dom_label == "Unclassifiable" or uncl_dur > (1.0 - min_purity) * window_dur:
        return None, "excluded_unclassifiable", has_bad_quality

    if dom_dur >= min_purity * window_dur:
        return dom_label, "valid", has_bad_quality

    return None, "ambiguous", has_bad_quality


def clean_ecg_window(
    signal: np.ndarray,
    expected_len: int,
    max_nan_fraction: float = 0.05,
    min_std: float = 1e-6,
) -> Optional[np.ndarray]:
    """Validate finite values / non-flatline and interpolate minor NaNs in an ECG window."""
    if len(signal) != expected_len:
        return None

    arr = np.asarray(signal, dtype=np.float32).copy()
    nan_mask = ~np.isfinite(arr)
    nan_frac = float(np.mean(nan_mask))
    if nan_frac > max_nan_fraction:
        return None

    if np.any(nan_mask):
        idx = np.arange(expected_len)
        good = ~nan_mask
        arr[nan_mask] = np.interp(idx[nan_mask], idx[good], arr[good]).astype(np.float32)

    if float(np.std(arr)) < min_std:
        return None

    return arr


def extract_case_windows(
    case_id: int,
    ecg_signal: np.ndarray,
    ann_df: pd.DataFrame,
    analysis_start: float,
    analysis_end: float,
    sample_rate: int = 500,
    window_sec: float = 10.0,
    stride_sec: float = 10.0,
    min_purity: float = 0.90,
) -> Tuple[List[np.ndarray], List[str], List[bool], List[float], Counter]:
    """Extract fixed-length ECG windows and >=90%-purity rhythm labels for one case."""
    intervals, bad_times = parse_annotation_intervals(
        ann_df, analysis_start=analysis_start, analysis_end=analysis_end
    )
    window_samples = int(round(window_sec * sample_rate))

    signals: List[np.ndarray] = []
    labels: List[str] = []
    bad_flags: List[bool] = []
    starts: List[float] = []
    stats: Counter = Counter()

    t = float(analysis_start)
    while t + window_sec <= float(analysis_end) + 1e-6:
        s_idx = int(round(t * sample_rate))
        e_idx = s_idx + window_samples
        if s_idx >= 0 and e_idx <= len(ecg_signal):
            r_label, status, is_bad_q = label_window_from_intervals(
                intervals=intervals,
                bad_times=bad_times,
                w_start=t,
                w_end=t + window_sec,
                min_purity=min_purity,
            )
            stats[status] += 1
            if status == "valid" and r_label is not None:
                cleaned = clean_ecg_window(ecg_signal[s_idx:e_idx], expected_len=window_samples)
                if cleaned is not None:
                    signals.append(cleaned)
                    labels.append(r_label)
                    bad_flags.append(is_bad_q)
                    starts.append(t)
                else:
                    stats["dropped_invalid_waveform"] += 1
        else:
            stats["out_of_bounds"] += 1
        t += stride_sec

    return signals, labels, bad_flags, starts, stats
