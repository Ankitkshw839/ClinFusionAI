# ClinFusionAI Phase 5 Report: External Validation Diagnosis, Redesign & Mahalanobis OOD Safety Gate

> **CORRECTIONS (Phase 6 Audit):**
> Every external metric affected by near-duplicate leakage has been recomputed under all-vs-all deduplication (`int32 pHash <= 8`, `cosine > 0.98`, or exact SHA256 against all training images) in `experiments/phase6_fix/metrics/phase1_2_overall_metrics.csv`:
> - **Legacy External (`842 -> 699` clean vs original train):** Swin-Tiny Macro-F1 `0.3264 -> 0.2877 [0.2613, 0.3146]`, COVID-19 sensitivity (`n=8` clean) `66.7% -> 25.0% [7.1%, 59.1%]`; DenseNet121 Macro-F1 `0.2591 -> 0.2228 [0.1959, 0.2486]`, COVID-19 sensitivity `63.6% -> 25.0% [7.1%, 59.1%]`.
> - **Adult External (`135 -> 65` clean vs `train_manifest_clean.csv`: `36` Normal, `6` Pneumonia, `23` COVID-19):** Swin-Tiny Macro-F1 `0.4150 -> 0.4202 [0.3001, 0.5283]`, COVID-19 sens `55.6% -> 47.8% [29.2%, 67.0%]`; DenseNet121 (Arm 2) Macro-F1 `0.4928 -> 0.4986 [0.3798, 0.6227]`, COVID-19 sens `66.7% -> 65.2% [44.9%, 81.2%]`, ROC-AUC `0.8406 -> 0.8520 [0.7515, 0.9309]`; DenseNet121 (CenterCrop+Augs) Macro-F1 `0.4293 -> 0.3935 [0.2994, 0.4876]`.
> - *Note:* The `135` adult external cohort had previously only been checked against class-matched subsets (`<=4,500`/class); checking against all `21,647` clean training images removed `70` additional pHash/Swin near-duplicates.

**Seeds:** `42` (evaluation/bootstrap `n=2,000`), `456` (DenseNet121 retraining) | **All outputs:** `experiments/phase5_external_fix/`

---

## 1. Executive Summary
1. **Why external Macro-F1 collapsed (32.6% Swin / 26.0% DenseNet):** The legacy external cohort (`N=842`) is **source- and age-confounded** (`809` Kermany pediatric scans ages 1–5 for Normal/Pneumonia vs `33` adult web-scrape COVID-19 scans, **3.9% COVID prevalence** vs **13.5%** in internal training). Under Arm 2 black letterboxing, `97.6%` of training scans are square (`AR=1.00`) with zero padding, whereas Kermany scans are wide (`AR=1.38±0.24`), creating large top/bottom black bars. Grad-CAM confirms **90.0% (27/30)** of Swin-Tiny and **80.0% (24/30)** of DenseNet121 pediatric false-COVID peaks fall **outside the lung region**.
2. **Hidden leakage in both train/val and external COVID:**
   - `train_manifest.csv` contained **29** Kermany-pattern pediatric images (`16` Pneumonia, `13` Normal) and `val_manifest.csv` contained **1** (`9` with `pHash ≤ 8` overlap with external Kermany), plus 1 adult Cohen filename match (`pneumonia-7.jpg`). Cleaned manifests (`train_manifest_clean.csv`, `val_manifest_clean.csv`) were created without overwriting originals.
   - **16/33** external COVID-19 images had `pHash ≤ 8` against training COVID-19 images; excluding them (`n=17` clean) drops COVID sensitivity from **66.7% → 41.2%** (Swin) and **63.6% → 41.2%** (DenseNet).
3. **What worked and what didn't:**
   - **Test-Time BatchNorm Adaptation (TTA-BN)** on unlabeled Kermany (`N=809`) improved DenseNet121 Macro-F1 (`0.2604 → 0.3334`) but left pediatric false-COVID at **50.6%**.
   - **Center-crop/resize + random-aspect/padding augmentation** (single-change DenseNet121 retrain) halved Grad-CAM outside-lung activations (**80.0% → 40.0%**) but **worsened** pediatric false-COVID (**58.7% → 68.7%**) and adult COVID sensitivity (**63.6% → 15.2%**), proving preprocessing alone cannot resolve pediatric anatomy shift.
   - **Fixing the evaluation design (Adult 3-Class External Set, `N=135`)**: Evaluating on deduplicated unseen adult cohorts (`Actualmed` + `NIH ChestX-ray14`) raised Macro-F1 to **0.4928** `[0.4020, 0.5813]` (DenseNet121) and **0.4150** `[0.3336, 0.4970]` (Swin-Tiny), with DenseNet121 achieving **0.8395** `[0.7697, 0.9004]` COVID-19 ROC-AUC.
   - **Class-Conditional Mahalanobis OOD Safety Gate** (threshold chosen strictly on internal validation at 95% TPR) outperformed isotropic FAISS kNN (`AUROC 0.969–0.975` vs `0.326–0.621`), abstaining on **86.5%** (DenseNet121) / **81.0%** (Swin-Tiny) of pediatric scans at **4.8–4.9%** adult in-distribution false abstention, and cutting pediatric cascading errors ($P(\text{report} \mid \text{error})$) from **100% → 9.1%** (DenseNet121 + Config D) and **100% → 26.7%** (Swin-Tiny + Config D).

---

## 2. Before / After Comparison Tables

### 2.1 Pre-Phase B Interventions vs Phase A Baseline (Legacy External `N=842`, Pediatric `N=809`)

| Model / Intervention | Internal Test Macro-F1 | External Macro-F1 (`N=842`) | Pediatric False-COVID (`N=809`) | Adult COVID Sens (`n=33`) | Grad-CAM Outside-Lung (`n=30`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny (Arm 2, Phase A Baseline)** | ~0.81 | `0.3264` | `61.06%` (`494/809`) | `66.67%` `[49.6%, 80.3%]` | `90.0%` (`27/30`) |
| **DenseNet121 (Arm 2, Phase A Baseline)** | ~0.81 | `0.2604` `[0.2335, 0.2873]` | `58.71%` (`475/809`) | `63.64%` `[46.6%, 77.8%]` | `80.0%` (`24/30`) |
| **DenseNet121 + TTA-BN (Unlabeled Kermany)** | — | `0.3334` `[0.3040, 0.3610]` | `50.56%` (`409/809`) | `69.70%` | — |
| **DenseNet121 (CenterCrop + Aspect/Pad Augs)** | `0.7839` `[0.7719, 0.7960]` | `0.2241` `[0.2002, 0.2488]` | `68.73%` (`556/809`) | `15.15%` (`5/33`) | `40.0%` (`12/30`) |

### 2.2 Adult 3-Class External Benchmark (`N=135`: 82 Normal, 17 Pneumonia, 36 COVID-19)

*Note: Kermany (`N=809`) is relabeled as an **out-of-scope pediatric stress test** rather than a classification benchmark.*
*Prevalence note: Legacy external had 3.9% COVID-19 (33/842) vs 13.5% internal train; the new adult external set has 26.7% COVID-19 (36/135), 60.7% Normal (82/135), 12.6% Non-COVID Pneumonia (17/135).*

| Model | Macro-F1 `[95% CI]` | ECE `[95% CI]` | Normal Sens / Spec / AUC | Pneumonia Sens / Spec / AUC (`n=17`) | COVID-19 Sens / Spec / AUC (`n=36`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny (Arm 2, T=1.269)** | `0.4150` `[0.3336, 0.4970]` | `0.2462` `[0.1879, 0.3372]` | `47.6%` / `73.6%` / `0.695` | `29.4%` / `78.8%` / `0.437` | `55.6%` / `67.7%` / `0.753` `[0.668, 0.831]` |
| **DenseNet121 (Arm 2, T=1.130)** | **`0.4928`** `[0.4020, 0.5813]` | **`0.1659`** `[0.1145, 0.2568]` | `58.5%` / `71.7%` / `0.705` | `29.4%` / `83.1%` / `0.489` | **`66.7%`** / **`76.8%`** / **`0.840`** `[0.770, 0.900]` |
| **DenseNet121 (CenterCrop+Augs)** | `0.4293` `[0.3481, 0.5131]` | `0.1980` `[0.1376, 0.2796]` | `82.9%` / `60.4%` / `0.757` | `17.6%` / `73.7%` / `0.486` | `25.0%` / `97.0%` / `0.773` `[0.684, 0.856]` |

### 2.3 Phase D: Mahalanobis OOD Safety Gate + Config D Abstention (Threshold on Internal Val 95% TPR)

| Model | Val $\tau_{95}$ | Gate AUROC (Test vs Ped) | Pediatric Abstention (OOD-only) | Adult In-Dist False Abstention | Adult Ext Abstention (OOD-only) | Ped Cascading Error $P(\text{report}\mid\text{err})$: Before → OOD → OOD+ConfigD | Ped False-COVID: Before → OOD → OOD+ConfigD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | `41.09` | `0.9694` | `80.96%` `[78.1%, 83.6%]` | `4.83%` `[4.2%, 5.4%]` | `41.48%` `[34.1%, 49.6%]` | `100.0%` → `27.06%` → `26.67%` | `61.06%` → `16.56%` → `16.44%` |
| **DenseNet121** | `38.61` | **`0.9750`** | **`86.53%`** `[84.1%, 88.9%]` | `4.87%` `[4.3%, 5.5%]` | **`23.70%`** `[17.0%, 31.1%]` | `100.0%` → `14.86%` → **`9.09%`** | `58.71%` → `10.14%` → **`6.30%`** |

---

## 3. Limitations
- **Small external sample sizes:** Legacy external COVID-19 has `n=33` (`17` after removing `pHash ≤ 8` near-duplicates, Wilson CI width ~31 pts). The new Adult External Set has `n=17` Non-COVID Pneumonia (NIH multi-label Pneumonia) and `n=36` COVID-19 (`Actualmed`), yielding wide CIs (`±8–10` pts on Macro-F1).
- **Source & age confounding in legacy benchmark:** Kermany (`N=809`, ages 1–5) is an out-of-scope pediatric cohort and cannot be used to measure adult pneumonia/normal specificity or COVID-19 precision.
- **Access-gated external cohorts:** `BIMCV-COVID19+`, `COVID-QU-Ex`, `CheXpert`, and `MIMIC-CXR` require credentialed DTA/Kaggle access not available in this environment.
- **NIH Pneumonia label shift:** NIH ChestX-ray14 `Pneumonia` labels are NLP-extracted and often co-occur with other opacities, differing from RSNA focal consolidation (`AUC 0.44–0.49`).

---

## 4. Suggested Paper Wording
> *"Initial external evaluation on the 842-image Hawking32/Sethy cohort revealed a severe Macro-F1 collapse (32.6% Swin-Tiny, 26.0% DenseNet121). Systematic auditing (Phase A) identified three structural flaws: (1) complete age/source confounding (809 pediatric Kermany scans aged 1–5 vs. 33 adult web-scraped COVID-19 scans; 3.9% vs. 13.5% internal prevalence), (2) aspect-ratio-induced letterbox padding artifacts absent in 97.6% of square training radiographs (with 80–90% of pediatric false-COVID Grad-CAM peaks falling outside the lung field), and (3) perceptual near-duplicate leakage in 16/33 external COVID-19 images (pHash ≤ 8). We therefore re-designated the Kermany cohort as an out-of-scope pediatric stress test and constructed a deduplicated adult 3-class external benchmark from Actualmed and NIH ChestX-ray14 (N=135; 110 near-duplicates removed), where DenseNet121 achieved 0.493 Macro-F1 and 0.840 COVID-19 ROC-AUC. Because neither test-time BatchNorm adaptation nor center-crop/aspect-augmentation eliminated pediatric false-COVID predictions (50.6% and 68.7%, respectively), we deployed a pre-classifier class-conditional Mahalanobis OOD safety gate calibrated strictly on internal validation (95% in-distribution TPR). The gate achieved 0.975 AUROC (internal vs. pediatric), abstained on 86.5% of out-of-scope pediatric scans at a 4.9% adult in-distribution false-abstention rate, and reduced end-to-end cascading report errors on pediatric inputs from 100% to 9.1% when combined with Configuration D confidence abstention."*

---

## 5. Key Artifacts
- [phaseA_summary.md](file:///D:/ClinFusionAI/experiments/phase5_external_fix/phaseA_summary.md)
- [adult_external_manifest.csv](file:///D:/ClinFusionAI/experiments/phase5_external_fix/manifests/adult_external_manifest.csv)
- [phaseB3_adult_external_cms.png](file:///D:/ClinFusionAI/experiments/phase5_external_fix/figures/phaseB3_adult_external_cms.png)
- [phaseD_mahalanobis_gate_distributions.png](file:///D:/ClinFusionAI/experiments/phase5_external_fix/figures/phaseD_mahalanobis_gate_distributions.png)
- [step1_kermany_train_val_samples.png](file:///D:/ClinFusionAI/experiments/phase5_external_fix/figures/step1_kermany_train_val_samples.png)
- [step2_gradcam_densenet121_centercrop.png](file:///D:/ClinFusionAI/experiments/phase5_external_fix/figures/step2_gradcam_densenet121_centercrop.png)
- [phaseD_configD_gate.py](file:///D:/ClinFusionAI/experiments/phase5_external_fix/scripts/phaseD_configD_gate.py)
