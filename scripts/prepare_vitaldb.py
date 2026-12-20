"""Prepare the PhysioNet VitalDB Arrhythmia Database (v1.0.0) into .npz + splits JSON.

Usage:
    python scripts/prepare_vitaldb.py --sample-rate 500 --window-sec 10 --min-windows 50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import make_patient_disjoint_splits
from src.data.vitaldb_prep import download_physionet_annotations, extract_case_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & preprocess VitalDB Arrhythmia v1.0.0.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/physionet")
    parser.add_argument("--out-npz", type=str, default="data/processed/vitaldb_windows.npz")
    parser.add_argument("--out-splits", type=str, default="splits/patient_disjoint_splits.json")
    parser.add_argument("--out-stats", type=str, default="data/processed/dataset_stats.json")
    parser.add_argument("--sample-rate", type=int, default=500, help="ECG Lead II sampling rate (Hz).")
    parser.add_argument("--window-sec", type=float, default=10.0, help="Window length in seconds.")
    parser.add_argument("--stride-sec", type=float, default=10.0, help="Stride between windows in seconds.")
    parser.add_argument("--min-purity", type=float, default=0.90, help="Minimum dominant rhythm coverage.")
    parser.add_argument(
        "--min-windows",
        type=int,
        default=30,
        help="Drop ultra-rare rhythm classes with fewer than this many windows (Proposal §6.1).",
    )
    parser.add_argument("--max-cases", type=int, default=None, help="Optional limit for quick pilot runs.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import vitaldb  # noqa: WPS433
    except ImportError as exc:
        raise SystemExit(
            "The 'vitaldb' package is required to fetch ECG_II waveforms. Install via: pip install vitaldb"
        ) from exc

    raw_dir = Path(args.raw_dir)
    print("Downloading/verifying PhysioNet metadata and annotations...")
    meta_df, ann_dir = download_physionet_annotations(raw_dir)
    if args.max_cases is not None:
        meta_df = meta_df.head(args.max_cases).copy()

    all_signals: List[np.ndarray] = []
    all_str_labels: List[str] = []
    all_case_ids: List[int] = []
    all_bad_quality: List[bool] = []
    all_starts: List[float] = []
    overall_stats: Counter = Counter()
    failed_cases: List[int] = []

    for idx, row in meta_df.iterrows():
        cid = int(row["case_id"])
        a_start = float(row["analysis_start_time_sec"])
        a_end = float(row["analysis_end_time_sec"])
        ann_path = ann_dir / f"Annotation_file_{cid}.csv"

        try:
            ann_df = pd.read_csv(ann_path)
            ecg = None
            last_err = None
            for attempt in range(3):
                try:
                    vf = vitaldb.VitalFile(cid, ["ECG_II"])
                    ecg = vf.to_numpy(["ECG_II"], 1.0 / args.sample_rate)[:, 0]
                    break
                except Exception as inner_exc:  # pragma: no cover - transient VitalDB retry
                    last_err = inner_exc
                    import time as _time
                    _time.sleep(2.0 * (attempt + 1))
            if ecg is None:
                raise RuntimeError(last_err)
        except Exception as exc:  # pragma: no cover - network/remote VitalDB error guard
            print(f"[WARN] Skipping case {cid}: {exc}")
            failed_cases.append(cid)
            continue

        sigs, lbls, bad_q, starts, c_stats = extract_case_windows(
            case_id=cid,
            ecg_signal=ecg,
            ann_df=ann_df,
            analysis_start=a_start,
            analysis_end=a_end,
            sample_rate=args.sample_rate,
            window_sec=args.window_sec,
            stride_sec=args.stride_sec,
            min_purity=args.min_purity,
        )
        overall_stats.update(c_stats)
        all_signals.extend(sigs)
        all_str_labels.extend(lbls)
        all_case_ids.extend([cid] * len(sigs))
        all_bad_quality.extend(bad_q)
        all_starts.extend(starts)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(meta_df):
            print(f"Processed {idx + 1}/{len(meta_df)} cases | valid windows so far: {len(all_signals)}")

    if not all_signals:
        raise SystemExit("No valid windows were extracted. Check VitalDB connectivity or filtering thresholds.")

    raw_class_counts = Counter(all_str_labels)
    kept_classes = sorted([cls for cls, cnt in raw_class_counts.items() if cnt >= args.min_windows])
    dropped_classes = {cls: cnt for cls, cnt in raw_class_counts.items() if cnt < args.min_windows}

    keep_mask = np.array([lbl in kept_classes for lbl in all_str_labels], dtype=bool)
    class_to_idx: Dict[str, int] = {cls: i for i, cls in enumerate(kept_classes)}

    signals_arr = np.stack([s for s, k in zip(all_signals, keep_mask) if k], axis=0).astype(np.float32)
    labels_arr = np.array([class_to_idx[l] for l, k in zip(all_str_labels, keep_mask) if k], dtype=np.int64)
    case_ids_arr = np.array([c for c, k in zip(all_case_ids, keep_mask) if k], dtype=np.int64)
    bad_q_arr = np.array([b for b, k in zip(all_bad_quality, keep_mask) if k], dtype=bool)
    starts_arr = np.array([t for t, k in zip(all_starts, keep_mask) if k], dtype=np.float64)

    splits = make_patient_disjoint_splits(case_ids_arr, labels_arr, seed=args.seed)

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        signals=signals_arr,
        labels=labels_arr,
        case_ids=case_ids_arr,
        class_names=np.array(kept_classes),
        bad_signal_quality=bad_q_arr,
        window_starts=starts_arr,
        train_idx=splits["train"],
        val_idx=splits["val"],
        test_idx=splits["test"],
    )

    out_splits = Path(args.out_splits)
    out_splits.parent.mkdir(parents=True, exist_ok=True)
    with open(out_splits, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "train": splits["train"].tolist(),
                "val": splits["val"].tolist(),
                "test": splits["test"].tolist(),
            },
            f,
            indent=2,
        )

    final_counts = {kept_classes[i]: int(np.sum(labels_arr == i)) for i in range(len(kept_classes))}
    stats_payload = {
        "sample_rate_hz": args.sample_rate,
        "window_sec": args.window_sec,
        "min_purity": args.min_purity,
        "total_cases_requested": int(len(meta_df)),
        "failed_cases": failed_cases,
        "unique_cases_in_final_dataset": int(len(np.unique(case_ids_arr))),
        "window_status_counts": dict(overall_stats),
        "raw_valid_class_counts": dict(raw_class_counts),
        "dropped_rare_classes": dropped_classes,
        "final_class_counts": final_counts,
        "bad_signal_quality_windows": int(np.sum(bad_q_arr)),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
    }
    out_stats = Path(args.out_stats)
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    with open(out_stats, "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    print(f"Saved dataset to {out_npz} ({signals_arr.shape})")
    print(f"Saved splits to {out_splits}")
    print(f"Saved stats to {out_stats}")


if __name__ == "__main__":
    main()
