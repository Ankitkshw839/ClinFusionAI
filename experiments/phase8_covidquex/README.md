# Phase 8: COVID-QU-Ex Adult Generalization & Lung-Mask Shortcut Study

All scripts, manifests, cached 224×224 arrays/masks, metrics, and reports are stored under `experiments/phase8_covidquex/`.

## Phase 1: Inspect, Deduplicate, Manifest & Cache
```powershell
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase1_0_download_covidquex.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase1_1_inspect_covidquex.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase1_2_dedup_and_manifest.py
```
Outputs:
- `manifests/covidquex_raw_index.csv` (`33,920` rows)
- `manifests/covidquex_full_manifest.csv` (`33,920` rows with `dedup_status`)
- `manifests/covidquex_dedup_manifest.csv` (`5,304` deduplicated rows)
- `cache/arm2_224/cqx_{train,val,test}_{imgs,masks,labels}.npy`
- `metrics/phase1_1_inspection.json`, `metrics/phase1_2_dedup_split_x_class.csv`, `metrics/phase1_4_class_x_source_dedup.csv`
- `phase1_summary.md`

## Phase 2: Lung-Mask Shortcut Test & Source Probes (No New Training)
```powershell
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase2_0_drop_laterals_and_xrv_masks.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase2_1_lung_mask_shortcut.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase2_3_source_probe.py
```
Outputs:
- `manifests/covidquex_dedup_frontal_manifest.csv` (`5,281` frontal scans)
- `cache/arm2_224/internal_test_xrv_masks.npy`
- `figures/phase2_xrv_mask_sanity_internal_test.png`, `figures/phase2_lung_mask_shortcut_bars.png`
- `metrics/phase2_1_lung_mask_shortcut_summary.csv`, `metrics/phase2_3_source_probe.csv`
- `phase2_summary.md`

## Phase 3: Train with COVID-QU-Ex & Lung-Mask Augmentation (3 Seeds)
```powershell
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase3_0_generate_all_xrv_masks.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase3_train_arms.py --arms arm_c_p10 arm_c_no_cqx arm_c_p05 arm_b_confounded
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase3_compare_arms.py
```
Outputs:
- `metrics/phase3_all_arms_summary.csv`, `metrics/phase3_paired_tests_vs_baseline.csv`
- `phase3_summary.md`

## Pediatric Contamination Audit & Audited Rerun
```powershell
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\audit_pediatric_cqx.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase3_audit_rerun.py
```
Outputs:
- `manifests/covidquex_audited_no_ped_manifest.csv` (`1,298` total: `860` Train, `180` Val, `258` Test)
- `figures/audit_40_near_matches.png`, `figures/audit_top100_pediatric_probe.png`
- `metrics/phase3_audited_per_seed.csv`, `metrics/phase3_audited_summary.csv`
- `audit_summary.md`

## Phase 4: Calibration, Mahalanobis Gate Refresh & Latency Benchmark
```powershell
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase4_calibration_and_gate.py
.\venv\Scripts\python.exe -u experiments\phase8_covidquex\scripts\phase4_latency_benchmark.py
```
Outputs:
- `metrics/phase4_calibration_summary.csv`, `metrics/phase4_gate_summary.csv`
- `metrics/phase4_latency_benchmark.csv`, `metrics/phase4_seg_failure_rates.csv`
- `figures/phase4_mahalanobis_gate_distributions.png`
- `report.md`
