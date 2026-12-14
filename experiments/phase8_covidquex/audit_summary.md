# Phase 8 — Pediatric Contamination Audit & Audited Retrain Summary

## 1. Contamination Audit Findings (`N=5,281` Frontal Deduplicated COVID-QU-Ex)
- **Loose similarity vs. 809 Kermany external (`pHash <= 12` or `cos > 0.95`):** `1,006 / 1,554` (`64.7%`) of `CQX Train` Normal/Pneumonia matched Kermany at `pHash <= 12`.
- **Frozen-embedding pediatric probe (`Kermany 809` vs `2,000 internal adult Normal/Pneumonia`):**
  - Predicted pediatric (`P > 0.5`) in `CQX Train`: **`98.1%` (`1,287 / 1,312`)** of `Non-COVID Pneumonia`, **`88.0%` (`213 / 242`)** of `Normal`, and `45.3%` (`751 / 1,657`) of `COVID-19`.
  - Predicted pediatric in `CQX Val`: `98.3%` (`396/403`) Pneumonia, `100.0%` (`41/41`) Normal.
  - Predicted pediatric in `CQX Test`: `96.5%` (`520/539`) Pneumonia, `100.0%` (`202/202`) Normal.
- **Visual verification:** [audit_40_near_matches.png](file:///D:/ClinFusionAI/experiments/phase8_covidquex/figures/audit_40_near_matches.png) and [audit_top100_pediatric_probe.png](file:///D:/ClinFusionAI/experiments/phase8_covidquex/figures/audit_top100_pediatric_probe.png) confirmed that COVID-QU-Ex Normal/Pneumonia images were overwhelmingly Kermany pediatric radiographs stretched to `256×256` (`AR=1.0`).
- **Audited pediatric-free COVID-QU-Ex retained:**
  - `Train`: **`860`** (`824` COVID-19, `22` Normal, `14` Non-COVID Pneumonia)
  - `Val`: **`180`** (`177` COVID-19, `3` Non-COVID Pneumonia, `0` Normal)
  - `Test`: **`258`** (`244` COVID-19, `14` Non-COVID Pneumonia, `0` Normal)

## 2. Audited 3-Seed Results (`42 / 123 / 456`) vs. Contaminated Arms & `Arm C-NoCQX`

| Arm | Internal Test Macro-F1 | Internal `BgOnly` COVID-OvR-AUC | `Adult_Ext_Dedup` (65) CN-AUC | `Adult_Ext_Dedup` (65) Macro-F1 | `Adult_Ext_Dedup` (65) ECE | `Pediatric_Dedup` (708) False-COVID | `Pediatric_Full` (809) False-COVID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** | `0.8226 ± 0.0045` | `0.9772 ± 0.0027` | `0.8108 ± 0.0379` | `0.4491 ± 0.0078` | `0.3633 ± 0.0594` | `82.67% ± 5.82%` | `82.65% ± 5.84%` |
| **Arm C-NoCQX (`p=1.0`, Primary Masking Result)** | `0.8111 ± 0.0041` | `0.7643 ± 0.0374` | `0.7484 ± 0.0398` | `0.4537 ± 0.0363` | `0.3170 ± 0.0431` | **`36.49% ± 6.79%`** | **`38.11% ± 6.52%`** |
| **Arm B (Pre-Audit, Contaminated)** | `0.8211 ± 0.0014` | `0.9805 ± 0.0076` | `0.7895 ± 0.0416` | `0.4474 ± 0.0245` | `0.3560 ± 0.0584` | `5.23% ± 3.81%` | `6.10% ± 3.47%` |
| **Arm B (Audited, Pediatric-Free)** | `0.8219 ± 0.0032` | `0.9852 ± 0.0021` | `0.7842 ± 0.0870` | `0.4887 ± 0.0669` | `0.3455 ± 0.0249` | **`51.65% ± 4.65%`** | **`53.23% ± 5.22%`** |
| **Arm C `p=1.0` (Pre-Audit, Contaminated)** | `0.8085 ± 0.0045` | `0.7728 ± 0.0229` | `0.8293 ± 0.0365` | `0.5068 ± 0.0330` | `0.2283 ± 0.0567` | `17.70% ± 5.10%` | `18.09% ± 5.03%` |
| **Arm C `p=1.0` (Audited, Pediatric-Free)** | `0.8044 ± 0.0081` | `0.7557 ± 0.0508` | `0.7975 ± 0.0134` | **`0.5497 ± 0.0273`** | **`0.2322 ± 0.0351`** | **`43.93% ± 5.90%`** | **`45.65% ± 5.97%`** |

## 3. Conclusion
- **Criterion 3 was partly driven by contamination:** Removing pediatric images from COVID-QU-Ex caused pediatric false-COVID to jump from `5.2% → 51.7%` (Arm B) and `17.7% → 43.9%` (Arm C `p=1.0`).
- **True masking effect (`Arm C-NoCQX` & `audited Arm C p=1.0`):** Lung-only masking alone cuts pediatric false-COVID roughly in half (`82.7% → 36.5%` / `43.9%`) and reduces `BgOnly` shortcut AUC (`0.977 → 0.756–0.764`), **but does not improve adult external COVID-vs-Normal AUC** (`0.811` baseline vs `0.748` NoCQX / `0.798` audited Arm C).
- **Primary model for Phase 4 gate refresh:** **`Arm C-NoCQX`** (or **`audited Arm C p=1.0`**; zero pediatric contamination).
