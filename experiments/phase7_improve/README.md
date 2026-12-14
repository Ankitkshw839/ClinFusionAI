# Phase 7: Adult Generalization Improvement & Safety Gate Refresh

All scripts, disk-cached preprocessed arrays, checkpoints, metrics, and reports are under `experiments/phase7_improve/`. Earlier Phase 1–6 artifacts are untouched.

## Compute & Reproducibility
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), `fp16` autocast, `batch_size=32` (DenseNet121), Peak VRAM `2174 MB`
- Seeds: `42, 123, 456`; bootstrap `n=2,000` (`seed=42`); Wilson 95% CIs for sensitivities
- Clean training/validation manifests: `train_manifest_clean.csv` (`21,647`), `val_manifest_clean.csv` (`4,671`)

## Phase 1: Clean Baseline (3 Seeds)
```powershell
.\venv\Scripts\python.exe -u experiments\phase7_improve\scripts\phase1_build_cache.py
.\venv\Scripts\python.exe -u experiments\phase7_improve\scripts\phase1_train_baseline.py
```
Outputs:
- `cache/arm2_224/` (cached Arm 2 224×224 uint8 arrays for all 7 splits)
- `checkpoints/phase1_densenet121_arm2/seed_{42,123,456}/` (per-epoch & best checkpoints + training history)
- `metrics/phase1_per_seed_metrics.csv`, `metrics/phase1_per_class_metrics.csv`, `metrics/phase1_summary_mean_sd.csv`, `metrics/phase1_eval_probs.npz`
- `phase1_summary.md`
