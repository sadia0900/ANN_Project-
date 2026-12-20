# Sadia Ahmad (`524254`) — Module Guide

This branch implements Sadia Ahmad's assigned models, evaluation engine, class-imbalance ablations, and calibration experiments for **CS320: ECG Arrhythmia Classification**.

## Implemented Modules

- **Models (`src/models/`)**
  - `vgg1d.py`: `VGG1DCNN` (uniform stacked `k=3` Conv1d + BatchNorm + ReLU + MaxPool + GAP) and `compare_stacked_3x3_vs_large_kernel`.
  - `inception1d.py`: `InceptionBlock1D` & `Inception1DCNN` (parallel `k=1`, `1->3`, `1->5`, `MaxPool->1` branches with `1x1` bottlenecks) and `compare_bottleneck_ops`.
- **Class-Imbalance Losses (`src/losses/imbalance.py`)**
  - Unweighted Cross-Entropy (`ce`), training-fold inverse/effective Class-Weighted CE (`weighted_ce`), and Multi-Class Focal Loss (`focal`, `weighted_focal`).
- **Evaluation & Patient Bootstrap CIs (`src/evaluation/metrics.py`)**
  - Macro-F1 (primary), Balanced Accuracy (primary), Accuracy (secondary), per-class Precision/Recall/F1, One-vs-Rest PR-AUC, Confusion Matrix plots, and patient-level (`case_id`) bootstrap 95% confidence intervals.
- **Calibration Analysis (`src/evaluation/calibration.py`)**
  - 10-bin Expected Calibration Error (`compute_ece`), `TemperatureScaler` (fitted strictly on validation patients, applied once to test patients), and reliability diagrams.
- **Dataset & Runner**
  - `src/data/vitaldb_prep.py` & `scripts/prepare_vitaldb.py`: Downloads PhysioNet `vitaldb-arrhythmia/1.0.0` `metadata.csv` + 482 `Annotation_file_<case_id>.csv` files, streams `ECG_II` at 500 Hz via `vitaldb`, extracts 10-second (5,000-sample) windows with $\ge 90\%$ single-rhythm purity, excludes `Noise`/`Unclassifiable`, flags `bad_signal_quality`, and builds `data/processed/vitaldb_windows.npz` + `splits/patient_disjoint_splits.json`.
  - `src/data/dataset.py`: `ECGWindowDataset` (per-window z-score normalization), `load_npz_dataset`, and leakage-safe `make_patient_disjoint_splits`.
  - `scripts/train_sadia_ahmad.py`: Unified runner for **E1** (`vgg1d` & `inception1d`), **E3** (`ce`, `weighted_ce`, `focal`), and **E7** (ECE + temperature scaling).

## Running Tests & Experiments

```bash
# 1. Run automated unit tests
python -m pytest -v tests/test_sadia_ahmad.py

# 2. Offline smoke test (synthetic patient-grouped ECG)
python scripts/train_sadia_ahmad.py --smoke-test

# 3. Run using Sadia Halima's locked team protocol (w10_s10_X.npy + splits/patient_p0.csv)
python -m src.download
python -m src.preprocess --win 10 --stride 10
python scripts/train_sadia_ahmad.py --protocol halima --partition 0 --experiment all --model both --epochs 30 --batch-size 64
```
