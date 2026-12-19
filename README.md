# CS320: ECG Arrhythmia Classification Using Deep Learning

**Course:** CS320 — Artificial Neural Networks & Deep Learning (BSAI-2k24, Fall 2026)  
**Instructor:** Dr. Sadia Shakil  
**Dataset:** VitalDB Arrhythmia Database (PhysioNet v1.0.0, `SNUADC/ECG_II` @ 500 Hz, 10 s windows = 5,000 samples, 6 `MAIN_CLASSES`)

## Group Members, Models & Colab Notebooks

| Member | Reg. No. | Branch | Models & Experiments | Colab Notebook |
| :--- | :--- | :--- | :--- | :--- |
| Sadia Halima | 506955 | `sadia-halima` | Data protocol (`w10_s10`), **B1: MLP**, **B2: Plain 1D CNN**, **E2/H1** leakage, **E8** SNR noise stress | `notebooks/01_sadia_halima_colab.ipynb` |
| Sadia Ahmad | 524254 | `sadia-ahmad` | **M1: 1D VGG**, **M2: 1D Inception**, **E3** imbalance losses, **E7** ECE calibration & bootstrap CIs | `notebooks/02_sadia_ahmad_colab.ipynb` |
| Saliha Waqas | 514254 | `saliha-waqas` | **M3: 1D ResNet**, **M4: Mixed Dilated 1D ResNet**, **E4/H4** reg/aug, **E5** error analysis & IG/occlusion | `notebooks/03_saliha_waqas_colab.ipynb` |

## Unified Reproducibility Workflow (`main`)

1. Run any member notebook above in **Google Colab (T4 GPU)** — the first notebook run downloads PhysioNet annotations (`~2s`), runs `src.download` + `src.preprocess`, and caches `w10_s10_X.npy` + `w10_s10_meta.csv` in `MyDrive/CS320_VitalDB` so all 3 members reuse the exact same dataset and locked `splits/patient_p*.csv`.
2. Run all automated unit tests locally or in Colab:
   ```bash
   python -m pytest -v
   ```
3. Aggregate all 3 members' results into one master comparison table:
   ```bash
   python scripts/compare_all_models.py --results-dir results --out-dir results/comparison
   ```
