# ClinFusionAI Phase 8 Report: Shortcut Diagnosis, Pediatric Audit, Lung-Masking & Gate Refresh

**All outputs:** `experiments/phase8_covidquex/` | **Seeds:** `42, 123, 456` | **Bootstrap:** `2,000` resamples | **Compute:** RTX 4060 Laptop GPU (`8 GB` VRAM, `fp16` autocast, Peak VRAM `~2,174 MB`)

---

## 1. System
ClinFusionAI is a 3-class chest radiograph triage pipeline (`Normal`, `Non-COVID Pneumonia`, `COVID-19`) built on DenseNet121 (ImageNet initialization, Arm 2 aspect-preserving letterbox padding to `224×224`) paired with visual retrieval, medical RAG, and Configuration D evidence-constrained report generation. The clean internal dataset (`train_manifest_clean.csv`: `21,647`; `val_manifest_clean.csv`: `4,671`; `test_manifest.csv`: `4,828`) combines RSNA (`Normal`, `Non-COVID Pneumonia`), COVID-19 Radiography (`COVID-19`, `Normal`), Cohen et al., and Hawking32/Sethy adult COVID-19 scans.

---

## 2. Failure
Despite strong internal performance (`Macro-F1 = 0.8226 ± 0.0045`, `COVID-vs-Normal AUC = 0.9989 ± 0.0003`), external deployment revealed two severe failures:
1. **Pediatric OOD collapse (`N=809` Kermany pediatric scans, `N=708` deduplicated):** The 3-seed Phase 1 clean DenseNet121 baseline misclassified **`82.67% ± 5.82%`** of pediatric Normal/Pneumonia scans as `COVID-19` (`82.65% ± 5.84%` on full `809`).
2. **Generalization gap on unseen adult radiographs (`Adult_Ext_Dedup_65`: `36` Normal, `6` Pneumonia [not estimable], `23` COVID-19):** Performance dropped to `Macro-F1 = 0.4491 ± 0.0078` and `COVID-vs-Normal ROC-AUC = 0.8108 ± 0.0379` (`ECE = 0.3633 ± 0.0594`).

---

## 3. Diagnosis: Non-Lung & Source Shortcuts
Phase 2 (no retraining) proved that the baseline classifier relies heavily on non-pulmonary source/acquisition cues:
1. **Lung-Mask Ablation (3 seeds):**
   - On `Internal_Test_4828` (with XRV PSPNet lung masks, `area = 0.304 ± 0.074`), blacking out the **lungs completely (`background_only`)** retained **`0.9772 ± 0.0027` COVID-19 ROC-AUC** (`94.7% ± 3.5%` sensitivity; `Macro-F1 = 0.4532 ± 0.0401`).
   - Conversely, keeping **only the lungs (`lungs_only`)** collapsed `COVID-19 ROC-AUC` to **`0.6203 ± 0.0828`** and `Macro-F1` to **`0.1993 ± 0.0877`**.
2. **Source Probes (Logistic Regression):**
   - Outer **16-pixel border strips alone** (`208-D`, zero lung pixels) predicted internal dataset source with **`87.5%`** accuracy (`98.9%` Normal, `95.9%` Pneumonia) and predicted `BIMCV_COVID19` vs. `unknown` in COVID-QU-Ex with **`87.1%`** accuracy (`P(BIMCV) → COVID-19` ROC-AUC = **`0.9435`**).
   - Frozen Phase 1 DenseNet121 embeddings (`1024-D`) predicted internal source with **`98.8%`** accuracy and `BIMCV` vs. `unknown` with **`96.9%`** accuracy (`ROC-AUC = 0.9844`).

---

## 4. Mitigations, Pediatric Contamination Audit & Honest Results

### 4.1 COVID-QU-Ex Deduplication & Pediatric Contamination Audit (Methodological Finding)
- **Extreme overlap with existing data:** Of `33,920` COVID-QU-Ex scans, **`83.5%` (`28,323`)** overlapped existing train/val/test/external sets (`SHA256`, `int32 pHash ≤ 8`, `cos > 0.98`), and `293` crossed internal splits, leaving `5,304` (`5,281` after dropping `23` lateral-view BIMCV scans).
- **Source confounding:** `BIMCV_COVID19` (`2,374` kept) appeared **100% in `COVID-19`**, while `Normal` (`485`) and `Non-COVID Pneumonia` (`2,254`) were 100% `unknown`.
- **Hidden pediatric contamination (`audit_pediatric_cqx.py`):** Because COVID-QU-Ex resized all images to `256×256` (`AR=1.0`), aspect-ratio filtering missed pediatric scans, and `pHash ≤ 8` against `train` removed adult RSNA scans while leaving **Kermany pediatric scans** behind:
  - **`64.7%` (`1,006 / 1,554`)** of remaining CQX Train Normal/Pneumonia matched the 809 Kermany external set at `pHash ≤ 12`.
  - A frozen-embedding pediatric probe (`Kermany 809` vs. `2,000 internal adult Normal/Pneumonia`) flagged **`98.1%` (`1,287/1,312`)** of CQX Train Non-COVID Pneumonia and **`88.0%` (`213/242`)** of CQX Train Normal as pediatric (`P > 0.5`), confirmed visually in `audit_top100_pediatric_probe.png`.
  - Removing all suspected pediatric scans left **`860` Train** (`824` COVID-19, `22` Normal, `14` Non-COVID Pneumonia), `180` Val, and `258` Test images.
  - **Retraction:** Original `Arm B`, `Arm C p=1.0`, and `Arm C p=0.5` runs trained on pre-audit COVID-QU-Ex are marked **`[RETRACTED — Pediatric Contamination]`** below; their apparent `5.2%–17.7%` pediatric false-COVID rate was a contamination artifact.

### 4.2 Before / After Classification Comparison (3 Seeds: `42, 123, 456`, Mean ± SD)

| Arm | Status | Internal Test Macro-F1 | Internal `BgOnly` COVID-OvR-AUC | `Adult_Ext_Dedup` (65) CN-AUC | `Adult_Ext_Dedup` (65) Macro-F1 | `Adult_Ext_Dedup` (65) ECE | `Pediatric_Dedup` (708) False-COVID |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** | Clean | `0.8226 ± 0.0045` | `0.9772 ± 0.0027` | `0.8108 ± 0.0379` | `0.4491 ± 0.0078` | `0.3633 ± 0.0594` | `82.67% ± 5.82%` |
| **Arm C-NoCQX (`p=1.0`, Primary)** | **Clean** | `0.8111 ± 0.0041` | **`0.7643 ± 0.0374`** | `0.7484 ± 0.0398` | `0.4537 ± 0.0363` | `0.3170 ± 0.0431` | **`36.49% ± 6.79%`** |
| **Audited Arm C (`p=1.0`, Secondary)** | **Clean** | `0.8044 ± 0.0081` | **`0.7557 ± 0.0508`** | `0.7975 ± 0.0134` | **`0.5497 ± 0.0273`** | **`0.2322 ± 0.0351`** | `43.93% ± 5.90%` |
| **Audited Arm B (No Mask)** | **Clean** | `0.8219 ± 0.0032` | `0.9852 ± 0.0021` | `0.7842 ± 0.0870` | `0.4887 ± 0.0669` | `0.3455 ± 0.0249` | `51.65% ± 4.65%` |
| *Arm B (Pre-Audit)* | *[RETRACTED — Ped. Contam.]* | `0.8211 ± 0.0014` | `0.9805 ± 0.0076` | `0.7895 ± 0.0416` | `0.4474 ± 0.0245` | `0.3560 ± 0.0584` | *`5.23% ± 3.81%`* |
| *Arm C `p=1.0` (Pre-Audit)* | *[RETRACTED — Ped. Contam.]* | `0.8085 ± 0.0045` | `0.7728 ± 0.0229` | `0.8293 ± 0.0365` | `0.5068 ± 0.0330` | `0.2283 ± 0.0567` | *`17.70% ± 5.10%`* |
| *Arm C `p=0.5` (Pre-Audit)* | *[RETRACTED — Ped. Contam.]* | `0.8256 ± 0.0042` | `0.9915 ± 0.0024` | `0.7790 ± 0.0340` | `0.4940 ± 0.0134` | `0.3326 ± 0.0388` | *`5.27% ± 5.23%`* |

**Pre-registered 3-Criteria Verdict:**
- **Criterion 1 (Shortcut removed):** *Partial.* `BgOnly` COVID-OvR-AUC dropped `0.977 → 0.764` (`Arm C-NoCQX`) / `0.756` (`Audited Arm C`), but not to `0.50` because the blacked-out lung hole silhouette still encodes thoracic geometry.
- **Criterion 2 (Adult external AUC > `0.81 ± 0.04`):** *Not met.* Neither `Arm C-NoCQX` (`0.7484`) nor `Audited Arm C` (`0.7975`) beat `0.8108`.
- **Criterion 3 (Pediatric false-COVID drops below `82.7%`):** *Met (partially).* Lung masking without pediatric data halved false-COVID (`82.7% → 36.5%` for `Arm C-NoCQX`, `43.9%` for `Audited Arm C`), whereas the earlier `5.2%–17.7%` was inflated by contamination.

### 4.3 Phase 4: Temperature Scaling & Mahalanobis Gate Refresh (Val-Only Threshold)
- **Temperature Scaling (`val_clean` only):**
  - `Arm C-NoCQX` ($T = 1.653 \pm 0.212$): Internal Test ECE **`0.0740 → 0.0145 ± 0.0037`**; Adult Dedup (`N=65`) ECE **`0.3170 → 0.2507 ± 0.0601`**.
  - `Audited Arm C p=1.0` ($T = 1.393 \pm 0.327$): Internal Test ECE **`0.0497 → 0.0126 ± 0.0047`**; Adult Dedup (`N=65`) ECE **`0.2322 → 0.1839 ± 0.0133`**.
- **Class-Conditional Mahalanobis Gate (95% TPR threshold on `val_clean` only):**

| Model (Masked Classifier + Masked Gate) | Gate AUROC (`Test` vs `Ped 708`) | `Ped 708` Abstain (OOD / OOD+CfgD) | `Internal Test` False Abstain (OOD / OOD+CfgD) | `Adult Ext 65` Abstain (OOD / OOD+CfgD) | `Ped 708` Cascading Error $P(\text{report}\mid\text{err})$ | `Ped 708` False-COVID (Before → OOD+CfgD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Unmasked Baseline (Phase 5/6)** | `0.9750` | `86.5%` / — | `4.87%` / `17.87%` | `23.7%` / — | `100% → 9.1%` | `58.7% → 6.3%` |
| **Arm C-NoCQX (Primary)** | `0.8190 ± 0.0220` | `38.1% ± 3.6%` / `56.4% ± 3.0%` | `5.14% ± 0.41%` / `15.34% ± 0.28%` | **`9.23% ± 4.07%`** / `24.62% ± 8.14%` | `100% → 47.0% ± 1.6%` | `36.5% → 24.7% ± 5.5%` |
| **Audited Arm C `p=1.0` (Secondary)** | `0.8222 ± 0.0497` | `37.0% ± 13.2%` / `53.7% ± 9.6%` | `4.98% ± 0.22%` / `15.59% ± 2.54%` | `11.79% ± 3.55%` / `27.69% ± 6.71%` | `100% → 50.2% ± 7.7%` | `43.9% → 28.9% ± 2.5%` |

### 4.4 Inference Segmentation Failure Rate & Added Latency
- **XRV PSPNet failure rate (`area < 5%` or `> 75%`):** `0.21%` (`46/21,647`) on `train_clean`, `0.26%` (`12/4,671`) on `val_clean`, `0.17%` (`8/4,828`) on `internal_test`, `0.00%` on `adult_ext_full` (`0/135`) & `adult_ext_dedup` (`0/65`), and `0.14%` (`1/716`) on `legacy_ext_dedup_clean`.
- **Added GPU Latency (RTX 4060 Laptop):**
  - `Batch=1`: PSPNet `39.32 ms/img` (`51.7%` of total) + DenseNet121 `33.02 ms/img` + Mahalanobis `3.69 ms/img` = **`76.02 ms/img`**.
  - `Batch=32`: PSPNet `271.44 ms/img` (`98.4%` of total) + DenseNet121 `0.99 ms/img` + Mahalanobis `3.39 ms/img` = **`275.82 ms/img`**.

---

## 5. What Worked, What Did Not, and Open Problems
- **What worked:** (1) Lung-masking (`Arm C-NoCQX`) cut `BgOnly` shortcut AUC (`0.977 → 0.764`), halved pediatric false-COVID (`82.7% → 36.5%`) without pediatric training data, and reduced adult external gate false-abstention (`23.7% → 9.2%`); (2) Temperature scaling reduced internal ECE by ~5× (`0.074 → 0.015`); (3) Auditing COVID-QU-Ex exposed severe dataset overlap (`83.5%`) and hidden resized pediatric contamination (`98.1%` of Pneumonia).
- **What did not work:** (1) Adding COVID-QU-Ex did not improve adult external COVID-vs-Normal AUC (`0.811 → 0.748–0.798`); (2) Masking the classifier **weakened** the Mahalanobis OOD gate against pediatric scans (`AUROC 0.975 → 0.819`, pediatric abstention `86.5% → 38.1%`), because the unmasked gate relied on the very background/acquisition cues that masking removed.
- **Open problems & limitations:** (1) **Decoupled Gate + Masked Classifier:** Running the *unmasked* Mahalanobis gate (`AUROC 0.975`, `86.5%` pediatric abstention) as the front-end OOD filter and routing accepted adult scans to the *masked* classifier (`Arm C-NoCQX` / `Audited Arm C`) combines both strengths without trading off OOD sensitivity; (2) Small adult external set (`N=65`, only `6` Pneumonia), source confounding in compiled datasets, absence of pediatric COVID-19 data, and the fact that abstention prevents false reports but does not improve diagnostic accuracy on accepted scans.
