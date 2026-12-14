# Phase 6: Corrected External Validation, Ablations & OOS Gate

All new scripts, unit tests, manifests, cached features, metrics, and reports are stored under `experiments/phase6_fix/`.

## Unit Tests
```powershell
.\venv\Scripts\python.exe -m unittest experiments\phase6_fix\tests\test_phash.py -v
```

## Phase 1: Correct the Record (No Training)
```powershell
.\venv\Scripts\python.exe -u experiments\phase6_fix\scripts\phase1_1_dedup_external.py
.\venv\Scripts\python.exe -u experiments\phase6_fix\scripts\phase1_2_recompute_metrics.py
```
Outputs:
- `manifests/legacy_external_dedup_vs_orig_train.csv` (`699` rows)
- `manifests/legacy_external_dedup_vs_clean_train.csv` (`716` rows)
- `manifests/adult_external_dedup.csv` (`65` rows)
- `metrics/phase1_1_dedup_summary.csv`
- `metrics/phase1_2_overall_metrics.csv`
- `metrics/phase1_2_per_class_metrics.csv`
- `phase1_summary.md`
