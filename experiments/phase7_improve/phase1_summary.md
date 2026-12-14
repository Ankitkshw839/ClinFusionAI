# Phase 7 — Phase 1 Summary: Clean Baseline (DenseNet121, ImageNet Init, Arm 2, 3 Seeds)

**Training Data:** `train_manifest_clean.csv` (`N=21,647`), **Validation:** `val_manifest_clean.csv` (`N=4,671`), early stopping `patience=5` (`max_epochs=15`).  
**Seeds:** `42` (best epoch 8, Val Macro-F1 `0.8196`), `123` (best epoch 14, Val Macro-F1 `0.8276`), `456` (best epoch 8, Val Macro-F1 `0.8253`).  
**Peak VRAM:** `2,174 MB` (`fp16` autocast, `batch_size=32`).

## 1.1 Aggregated 3-Seed Results (Mean ± SD)

| Evaluation Set | N | Macro-F1 (Mean ± SD) | COVID-vs-Normal AUC (Mean ± SD) | ECE (Mean ± SD) | False-COVID Rate (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Internal Test** | 4,828 | **`0.8226 ± 0.0045`** | **`0.9989 ± 0.0003`** | `0.0882 ± 0.0166` | `0.57% ± 0.05%` |
| **Adult External (Full)** | 135 | `0.4545 ± 0.0234` | `0.8093 ± 0.0278` | `0.3715 ± 0.0602` | `31.99% ± 7.65%` |
| **Adult External (Dedup)** | 65 | **`0.4491 ± 0.0078`** | **`0.8108 ± 0.0379`** | `0.3633 ± 0.0594` | `31.75% ± 7.27%` |
| **Pediatric Stress (Full)** | 809 | `0.1368 ± 0.0288` | — | `0.7625 ± 0.0619` | **`82.65% ± 5.84%`** |
| **Pediatric Stress (Dedup)** | 708 | `0.1364 ± 0.0304` | — | `0.7593 ± 0.0597` | **`82.67% ± 5.82%`** |

## 1.2 Per-Seed Breakdown & Per-Class Estimates (Flagging `n < 20` as Not Estimable)

| Seed | Dataset | Macro-F1 `[95% Boot CI]` | COVID-vs-Normal AUC `[95% Boot CI]` | Normal Sens `[Wilson CI]` (`n`) | Pneumonia Sens `[Wilson CI]` (`n`) | COVID-19 Sens `[Wilson CI]` (`n`) | Pediatric False-COVID `[Wilson CI]` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | `Internal_Test_4828` | `0.8258` `[0.815, 0.836]` | `0.9991` `[0.998, 1.000]` | `86.4%` `[85.2, 87.5]` (3221) | `67.5%` `[64.5, 70.4]` (979) | `96.0%` `[94.2, 97.3]` (628) | `0.52%` `[0.35, 0.79]` |
| **123** | `Internal_Test_4828` | `0.8246` `[0.814, 0.835]` | `0.9989` `[0.998, 1.000]` | `86.6%` `[85.3, 87.7]` (3221) | `65.9%` `[62.9, 68.8]` (979) | `97.5%` `[95.9, 98.4]` (628) | `0.62%` `[0.42, 0.91]` |
| **456** | `Internal_Test_4828` | `0.8175` `[0.806, 0.829]` | `0.9986` `[0.997, 1.000]` | `87.2%` `[86.0, 88.3]` (3221) | `63.8%` `[60.8, 66.8]` (979) | `95.1%` `[93.1, 96.5]` (628) | `0.57%` `[0.38, 0.85]` |
| **42** | `Adult_Ext_Dedup_65` | `0.4564` `[0.349, 0.569]` | `0.8527` `[0.746, 0.939]` | `50.0%` `[34.5, 65.5]` (36) | *not estimable* (`n=6`: `16.7%`) | `73.9%` `[53.5, 87.5]` (23) | `23.81%` `[13.5, 38.5]` |
| **123** | `Adult_Ext_Dedup_65` | `0.4408` `[0.332, 0.552]` | `0.7790` `[0.649, 0.887]` | `41.7%` `[27.1, 57.8]` (36) | *not estimable* (`n=6`: `16.7%`) | `82.6%` `[62.9, 93.0]` (23) | `33.33%` `[21.0, 48.4]` |
| **456** | `Adult_Ext_Dedup_65` | `0.4500` `[0.336, 0.564]` | `0.8007` `[0.674, 0.902]` | `44.4%` `[29.5, 60.4]` (36) | *not estimable* (`n=6`: `16.7%`) | `82.6%` `[62.9, 93.0]` (23) | `38.10%` `[25.0, 53.2]` |
| **42** | `Pediatric_Stress_Dedup_708` | `0.1713` `[0.144, 0.197]` | — | `18.3%` `[13.9, 23.7]` (240) | `14.5%` `[11.6, 18.0]` (468) | *not estimable* (`n=0`) | `76.13%` `[72.9, 79.1]` |
| **123** | `Pediatric_Stress_Dedup_708` | `0.1212` `[0.098, 0.144]` | — | `6.3%` `[3.8, 10.1]` (240) | `14.7%` `[11.8, 18.2]` (468) | *not estimable* (`n=0`) | `84.60%` `[81.8, 87.1]` |
| **456** | `Pediatric_Stress_Dedup_708` | `0.1166` `[0.092, 0.139]` | — | `6.7%` `[4.1, 10.6]` (240) | `13.0%` `[10.3, 16.4]` (468) | *not estimable* (`n=0`) | `87.29%` `[84.6, 89.5]` |

## Key Observation
Removing the 29+1 Kermany-pattern images and training to convergence on `train_manifest_clean.csv` yields strong internal performance (`Macro-F1 = 0.8226 ± 0.0045`) and **79.7% mean COVID-19 sensitivity** on `Adult_Ext_Dedup_65` (`COVID-vs-Normal AUC = 0.8108 ± 0.0379`), while exposing even more starkly the pediatric shortcut (`82.67% ± 5.82%` pediatric false-COVID rate vs `58.7%` in the legacy 5-epoch checkpoint that had 29 Kermany images in training).
