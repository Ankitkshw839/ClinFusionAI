# Phase 5: External Validation Fix & Safety Gate

> **CORRECTIONS (Phase 6 Audit):**
> - Earlier Phase A3/B1 scripts compared external images against only same-class or stratified training subsets, and an initial A3 run had a `uint8` subtraction underflow in pHash Hamming distance.
> - Full all-vs-all deduplication (`pHash <= 8` with `int32` Hamming distance, Swin/DenseNet cosine `> 0.98`, or exact SHA256 against all `21,676` / `21,647` training images) is now in `experiments/phase6_fix/`:
>   - `Legacy_External_842` vs `train_manifest.csv`: **143** removed (`79` Normal, `39` Pneumonia, `25` COVID-19) → **`699` clean** (`225` Normal, `466` Pneumonia, `8` COVID-19).
>   - `Adult_External_135` vs `train_manifest_clean.csv`: **70** removed (`46` Normal, `11` Pneumonia, `13` COVID-19) → **`65` clean** (`36` Normal, `6` Pneumonia, `23` COVID-19).
> - See `experiments/phase6_fix/phase1_summary.md` and updated `report.md` / `phaseA_summary.md` for corrected full vs deduplicated metrics.

All scripts, manifests, checkpoints, metrics, figures, and reports in this directory are self-contained and do not overwrite any prior Phase 1–4 artifacts.

## Environment & Reproducibility
- Python: `.\venv\Scripts\python.exe` (PyTorch 2.5.1+cu121, CUDA, `timm` 1.0.28, `faiss`)
- Fixed random seeds: `42` (analysis/bootstrap `n=2000`), `456` (DenseNet121 retraining parity)

## Runnable Commands

### Phase A: Diagnose (No Retraining)
```powershell
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseA_1_2_3_data_audit.py
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseA_4_ood_analysis.py
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseA_5_gradcam.py
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseA_6_7_tta_and_wilson.py
```

### Pre-Phase B: Kermany Leak Investigation & Center-Crop Single-Change Experiment
```powershell
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\step1_investigate_kermany_leak.py
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\step2_retrain_densenet_centercrop.py
```

### Phase B: Adult 3-Class External Validation Set & Metrics
```powershell
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseB_1_build_adult_external.py
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseB_2_3_evaluate_external.py
```
Reusable loader: `experiments/phase5_external_fix/scripts/adult_external_loader.py`

### Phase D: Class-Conditional Mahalanobis OOD Gate & Config D Integration
```powershell
.\venv\Scripts\python.exe -u experiments\phase5_external_fix\scripts\phaseD_mahalanobis_gate.py
```
Production wrapper: `experiments/phase5_external_fix/scripts/phaseD_configD_gate.py` (`SafeClinFusionGate`)
