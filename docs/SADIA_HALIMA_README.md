# Sadia Halima (`506955`) — Baselines, Leakage Study & Noise Stress Guide

Builds on Sadia Halima's locked data pipeline (`src/config.py`, `src/download.py`, `src/preprocess.py`, `splits/*.csv`) to run:
- **B1 (`src/models/mlp_baseline.py` + `src/features/ecg_features.py`):** 2-layer MLP (`64 -> 32`) on 20 handcrafted HR/RR/HRV/QRS/spectral features.
- **B2 (`src/models/plain_cnn1d.py`):** Plain 3-Block 1D CNN (`32 -> 64 -> 128`, `k=3`, ReLU, MaxPool, GAP -> Linear), Common Suggested Baseline.
- **E2 / H1:** `Plain1DCNN` trained on `splits/random_window_p{k}.csv` vs. `splits/patient_p{k}.csv`.
- **E8 (`src/evaluation/noise_stress.py`):** Controlled AWGN stress test at SNR = 20, 10, 5, 0 dB.

```bash
python scripts/train_sadia_halima.py --protocol halima --partition 0 --epochs 20 --batch-size 64
```
