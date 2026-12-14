# Phase 8 — Phase 3 Summary: Training with COVID-QU-Ex & Lung-Mask Augmentation (3 Seeds)

**Training Arms (DenseNet121, ImageNet init, Seeds `42 / 123 / 456`, `fp16`, `batch_size=32`, Peak VRAM `~2,174 MB`):**
- **Phase 1 Baseline:** `train_clean` (`21,647`), original Arm 2 (`mask_prob=0.0`).
- **Arm C (`p=1.0`, Primary):** `train_clean + cqx_train` (`24,858`), lungs-only masking (`mask_prob=1.0` at train & eval).
- **Arm C (`p=0.5`):** `train_clean + cqx_train` (`24,858`), lungs-only masking (`mask_prob=0.5` at train, unmasked eval).
- **Arm C-NoCQX (`p=1.0`):** `train_clean` only (`21,647`), lungs-only masking (`mask_prob=1.0` at train & eval).
- **Arm B (Confounded Comparison):** `train_clean + cqx_train` (`24,858`), no masking (`mask_prob=0.0`).

## 3.1 Cross-Arm Comparison (Mean ± SD across 3 Seeds)

| Arm | Internal Test Macro-F1 | Internal `BgOnly` COVID-OvR-AUC | `CQX_Test` (1,242) Macro-F1 | `Adult_Ext_Dedup` (65) CN-AUC | `Adult_Ext_Dedup` (65) Macro-F1 | `Adult_Ext_Dedup` (65) ECE | `Pediatric_Dedup` (708) False-COVID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** | `0.8226 ± 0.0045` | `0.9772 ± 0.0027` | `0.2886 ± 0.0462` | `0.8108 ± 0.0379` | `0.4491 ± 0.0078` | `0.3633 ± 0.0594` | `82.67% ± 5.82%` |
| **Arm C (`p=1.0`, Primary)** | `0.8085 ± 0.0045` (`p=0.007`) | **`0.7728 ± 0.0229`** | **`0.9426 ± 0.0111`** | **`0.8293 ± 0.0365`** (`p=0.592`) | **`0.5068 ± 0.0330`** (`p=0.069`) | **`0.2283 ± 0.0567`** (`p=0.0007`) | **`17.70% ± 5.10%`** (`p=0.006`) |
| **Arm C (`p=0.5`)** | `0.8256 ± 0.0042` (`p=0.567`) | `0.9915 ± 0.0024` | `0.9426 ± 0.0084` | `0.7790 ± 0.0340` (`p=0.079`) | `0.4940 ± 0.0134` (`p=0.034`) | `0.3326 ± 0.0388` (`p=0.194`) | **`5.27% ± 5.23%`** (`p=0.001`) |
| **Arm C-NoCQX (`p=1.0`)** | `0.8111 ± 0.0041` (`p=0.039`) | `0.7643 ± 0.0374` | `0.3987 ± 0.0774` | `0.7484 ± 0.0398` (`p=0.020`) | `0.4537 ± 0.0363` (`p=0.818`) | `0.3170 ± 0.0431` (`p=0.138`) | `36.49% ± 6.79%` (`p=0.020`) |
| **Arm B (Confounded)** | `0.8211 ± 0.0014` (`p=0.679`) | `0.9805 ± 0.0076` | `0.9251 ± 0.0116` | `0.7895 ± 0.0416` (`p=0.470`) | `0.4474 ± 0.0245` (`p=0.905`) | `0.3560 ± 0.0584` (`p=0.851`) | `5.23% ± 3.81%` (`p=0.004`) |

## 3.2 Pre-Registered 3-Criteria Verdict (Arm C `p=1.0`)

1. **Criterion 1 (Shortcut is gone — `BgOnly` COVID AUC near `0.50`):** **PARTIAL / NOT FULLY MET.** `Internal_Test_BgOnly` COVID-OvR-AUC dropped from `0.9772` → **`0.7728 ± 0.0229`** (`p=0.007` vs baseline), and `Arm C (p=0.5)` remained at `0.9915`. Even with lungs blacked out, the *silhouette/shape of the blacked-out lung hole* in `background_only` still encodes thoracic/lung geometry.
2. **Criterion 2 (Adult external `N=65` COVID-vs-Normal AUC beats `0.81 ± 0.04` consistently):** **NOT MET.** `Arm C (p=1.0)` achieved `0.8293 ± 0.0365` (`+0.0185`, `p=0.592`), which is within the `0.04` seed SD. `Arm C (p=0.5)` (`0.7790`), `Arm C-NoCQX` (`0.7484`), and `Arm B` (`0.7895`) were all below baseline.
3. **Criterion 3 (Pediatric false-COVID rate drops clearly below `82.7%`):** **MET.** `Arm C (p=1.0)` dropped pediatric false-COVID from `82.67%` → **`17.70% ± 5.10%`** (`p=0.006`; `Arm C-NoCQX` `36.49%`, `Arm C p=0.5` `5.27%`). Pediatric XRV masks were verified visually (`phase2_xrv_mask_sanity_legacy_ext_dedup_clean.png`, `area=0.249±0.067`, `empty=1/716`).

**Overall Interpretation:** Masking + COVID-QU-Ex **sharply reduced non-lung shortcut reliance and pediatric false-COVID (`82.7% → 17.7%`)** and improved calibration (`Adult_Ext_Dedup` ECE `0.363 → 0.228`, `p=0.0007`), but **did not significantly improve adult external COVID-vs-Normal ROC-AUC (`0.811 → 0.829`, `p=0.59`)**.
