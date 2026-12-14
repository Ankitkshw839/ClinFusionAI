# Phase 6 — Phase 1 Summary: Correct the Record (No Training)

**Unit Test:** `test_phash.py` (`4/4` passed, verifies `int32` Hamming distance and regression against `uint8` underflow).  
**Deduplication Rule:** Exact `pixel_sha256` match OR `int32 pHash <= 8` OR `Swin-Tiny cosine > 0.98` OR `DenseNet121 cosine > 0.98` against **all** training images (`21,676` original / `21,647` clean).

## 1.1 External Set Deduplication Summary

| External Set | Reference Train | N Before | N Removed (pHash≤8 / Swin>0.98 / DN>0.98) | N After | Per-Class Before (Norm / Pneu / COV) | Per-Class After (Norm / Pneu / COV) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Legacy_External_842` | `train_manifest.csv` (21,676) | 842 | **143** (143 / 0 / 0) | **699** | 304 / 505 / 33 | **225 / 466 / 8** |
| `Legacy_External_842` | `train_manifest_clean.csv` (21,647) | 842 | **126** (126 / 0 / 0) | **716** | 304 / 505 / 33 | **240 / 468 / 8** |
| `Adult_External_135` | `train_manifest_clean.csv` (21,647) | 135 | **70** (70 / 4 / 0) | **65** | 82 / 17 / 36 | **36 / 6 / 23** |

## 1.2 Full vs. Deduplicated External Metrics (95% Bootstrap CI / Wilson 95% CI for Sensitivity)

| Dataset | Model | Macro-F1 `[95% CI]` | ECE `[95% CI]` | Normal Sens / Spec / AUC | Pneumonia Sens / Spec / AUC | COVID-19 Sens `[Wilson CI]` / Spec / AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Legacy Full (`N=842`)** | Swin-Tiny (Arm2, T=1.269) | `0.3264` `[0.300, 0.352]` | `0.3611` `[0.330, 0.401]` | `14.1%` / `98.0%` / `0.470` | `50.7%` / `95.3%` / `0.850` | `66.7%` `[49.6%, 80.2%]` / `38.9%` / `0.519` |
| **Legacy Dedup (`N=699`)** | Swin-Tiny (Arm2, T=1.269) | **`0.2877`** `[0.261, 0.315]` | `0.3631` `[0.328, 0.406]` | `11.1%` / `98.5%` / `0.446` | `50.4%` / `94.8%` / `0.847` | **`25.0%`** `[7.1%, 59.1%]` / `39.5%` / `0.325` |
| **Legacy Full (`N=842`)** | DenseNet121 (Arm2, T=1.130) | `0.2591` `[0.233, 0.286]` | `0.2699` `[0.238, 0.301]` | `11.5%` / `98.1%` / `0.627` | `39.6%` / `70.6%` / `0.632` | `63.6%` `[46.6%, 77.8%]` / `41.0%` / `0.585` |
| **Legacy Dedup (`N=699`)** | DenseNet121 (Arm2, T=1.130) | **`0.2228`** `[0.196, 0.249]` | `0.2702` `[0.239, 0.309]` | `8.4%` / `98.9%` / `0.622` | `39.5%` / `67.0%` / `0.604` | **`25.0%`** `[7.1%, 59.1%]` / `40.4%` / `0.420` |
| **Legacy Full (`N=842`)** | DenseNet121 (CenterCrop+Augs) | `0.2232` `[0.199, 0.248]` | `0.4556` `[0.426, 0.490]` | `34.9%` / `84.9%` / `0.667` | `13.1%` / `92.3%` / `0.426` | `15.2%` `[6.7%, 30.9%]` / `31.0%` / `0.171` |
| **Legacy Dedup (`N=699`)** | DenseNet121 (CenterCrop+Augs) | **`0.2119`** `[0.184, 0.237]` | `0.4854` `[0.453, 0.521]` | `33.8%` / `87.8%` / `0.683` | `12.0%` / `93.1%` / `0.417` | **`12.5%`** `[2.2%, 47.1%]` / `28.8%` / `0.164` |
| **Adult Ext Full (`N=135`)** | Swin-Tiny (Arm2, T=1.269) | `0.4150` `[0.334, 0.497]` | `0.2521` `[0.190, 0.340]` | `47.6%` / `73.6%` / `0.695` | `29.4%` / `78.8%` / `0.437` | `55.6%` `[39.6%, 70.5%]` / `67.7%` / `0.754` |
| **Adult Ext Dedup (`N=65`)** | Swin-Tiny (Arm2, T=1.269) | **`0.4202`** `[0.300, 0.528]` | `0.2688` `[0.201, 0.401]` | `44.4%` / `86.2%` / `0.758` | `50.0%` / `71.2%` / `0.571` | **`47.8%`** `[29.2%, 67.0%]` / `66.7%` / `0.711` |
| **Adult Ext Full (`N=135`)** | DenseNet121 (Arm2, T=1.130) | `0.4928` `[0.402, 0.581]` | `0.1862` `[0.126, 0.270]` | `58.5%` / `71.7%` / `0.703` | `29.4%` / `83.1%` / `0.491` | `66.7%` `[50.3%, 79.8%]` / `76.8%` / `0.841` |
| **Adult Ext Dedup (`N=65`)** | DenseNet121 (Arm2, T=1.130) | **`0.4986`** `[0.380, 0.623]` | **`0.1370`** `[0.105, 0.275]` | `50.0%` / `86.2%` / `0.806` | `50.0%` / `74.6%` / `0.737` | **`65.2%`** `[44.9%, 81.2%]` / `76.2%` / **`0.852`** |
| **Adult Ext Full (`N=135`)** | DenseNet121 (CenterCrop+Augs) | `0.4293` `[0.348, 0.513]` | `0.1908` `[0.132, 0.273]` | `82.9%` / `60.4%` / `0.754` | `17.6%` / `73.7%` / `0.487` | `25.0%` `[13.8%, 41.1%]` / `97.0%` / `0.774` |
| **Adult Ext Dedup (`N=65`)** | DenseNet121 (CenterCrop+Augs) | **`0.3935`** `[0.299, 0.488]` | `0.2510` `[0.178, 0.368]` | `75.0%` / `79.3%` / `0.846` | `16.7%` / `59.3%` / `0.565` | **`21.7%`** `[9.7%, 41.9%]` / `95.2%` / `0.767` |

## 1.3 Corrections Applied to `experiments/phase5_external_fix/`
Added explicit **CORRECTIONS (Phase 6 Audit)** banners to [README.md](file:///D:/ClinFusionAI/experiments/phase5_external_fix/README.md), [phaseA_summary.md](file:///D:/ClinFusionAI/experiments/phase5_external_fix/phaseA_summary.md), and [report.md](file:///D:/ClinFusionAI/experiments/phase5_external_fix/report.md) documenting the `uint8` pHash bug, all-vs-all training deduplication counts, and updated metrics.
