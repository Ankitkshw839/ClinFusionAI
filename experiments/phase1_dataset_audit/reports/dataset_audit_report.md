# ClinFusion AI — Comprehensive Dataset Audit Report
**Phase 1: Dataset Audit, Integrity Validation & Data Partitioning Assessment**  
**Target Publication**: Peer-reviewed Medical Imaging Journal (Scopus-Indexed Q3/Q2)  
**Date of Audit Execution**: November 16, 2026  
**Auditor**: Senior Medical AI Research Engineer  

---

## 1. Executive Summary & Categorized Findings

A comprehensive, census-level audit was executed across all 30,300 chest radiographs comprising the current ClinFusion AI dataset (RSNA Pneumonia Detection Cohort and COVID-19 Radiography Cohort). 

In accordance with rigorous medical AI journal reporting standards (CLAIM / STARD-AI / TRIPOD-AI), every key finding has been categorized into one of four formal scientific evidence levels:

| Finding Category | Scientific Evidence Classification | Empirical Evidence & Impact |
| :--- | :--- | :--- |
| **Complete Class-Source Confounding** | **CONFIRMED** | 100% of COVID-19 cases originate from the COVID-19 Radiography dataset; 0% from RSNA. 100% of Normal and Pneumonia cases originate from RSNA; 0% from COVID-19. $\chi^2 = 30,300.0, p < 10^{-300}$, Cramér's $V = 1.0000$. |
| **Bimodal Resolution Disparity** | **CONFIRMED** | 100% of RSNA images are native $1024 \times 1024$ DICOMs; 100% of COVID-19 images are downscaled $299 \times 299$ PNGs. The feature extractor is directly exposed to high-frequency downsampling artifacts. |
| **Exact Duplicate Radiographs Across Splits** | **CONFIRMED** | 84 exact duplicate pairs exist within the dataset (68 identical MD5 file hashes, 16 identical decoded pixel matrices). **27 exact duplicate pairs directly cross data splits** between training and validation/test cohorts. |
| **COVID-19 Patient-Level Splitting Invalidation** | **CONFIRMED** | The source metadata (`COVID.metadata.xlsx`) contains zero patient identifiers. The existing split logic substituted filename stems (`COVID-1` to `COVID-3616`) as pseudo-patient IDs. The COVID-19 cohort was partitioned at the image level, not the patient level. |
| **Near-Duplicate Multi-View Case Duplication** | **SUSPECTED** | Over 308,991 perceptual near-duplicate pairings (dHash Hamming distance $\le 2$) were detected across web-scraped cases, pointing to repeated uploads, serial follow-ups, and multi-projection exams of single patients. |
| **Deep Learning Source Exploitation** | **CONFIRMED** | A converged ResNet-18 diagnostic classifier distinguishes RSNA from COVID-19 radiographs with **100.00% accuracy (ROC-AUC = 1.0000)** on held-out test data. Swin-Tiny feature space clusters twice as strongly by source (Silhouette = 0.6764) as by disease (0.3156). |
| **Cross-Dataset Collision (RSNA vs COVID-19)** | **NOT DETECTED** | Cryptographic hash auditing identified 0 shared identical radiographs between the RSNA cohort and the COVID-19 cohort. |
| **True COVID-19 Clinical Patient Independence** | **UNABLE TO VERIFY** | Due to public scraping constraints and absent hospital PACS accession numbers in the COVID-19 metadata, true patient-independence in the COVID-19 cohort cannot be mathematically or clinically verified. |

---

## 2. Quantitative Dataset Distribution

### 2.1 Overall Cohort Composition
The consolidated dataset contains exactly 30,300 chest radiographs with zero unreadable or corrupted files on disk.

- **Normal**: 20,672 radiographs (68.22%)
- **Pneumonia (Non-COVID)**: 6,012 radiographs (19.84%)
- **COVID-19**: 3,616 radiographs (11.93%)

**Data Sources:**
- **RSNA Pneumonia Detection Cohort**: 26,684 radiographs (88.07%)
  - Native format: DICOM (`.dcm`), 16-bit stored representation, `MONOCHROME2`
  - Origin: Sub-curated from the NIH Clinical Center ChestX-ray14 dataset
- **COVID-19 Radiography Cohort**: 3,616 radiographs (11.93%)
  - Native format: 8-bit grayscale PNG (`.png`)
  - Origin: Multi-source web compilation (BIMCV, SIRM, Eurorad, GitHub repositories)

Associated Data Tables:
- [class_distribution.csv](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/class_distribution.csv)
- [source_distribution.csv](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/source_distribution.csv)
- [dataset_statistics.csv](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/dataset_statistics.csv)

### 2.2 Split Distribution Breakdown (80 / 10 / 10 Partition)

| Split Partition | Normal (RSNA) | Pneumonia (RSNA) | COVID-19 (Web Scrape) | Total Images | Source: RSNA | Source: COVID-19 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train (80%)** | 16,574 (68.37%) | 4,828 (19.92%) | 2,838 (11.71%) | 24,240 | 21,402 (88.29%) | 2,838 (11.71%) |
| **Validation (10%)** | 2,050 (67.66%) | 601 (19.83%) | 379 (12.51%) | 3,030 | 2,651 (87.49%) | 379 (12.51%) |
| **Test (10%)** | 2,048 (67.59%) | 583 (19.24%) | 399 (13.17%) | 3,030 | 2,631 (86.83%) | 399 (13.17%) |
| **Cohort Total** | **20,672** | **6,012** | **3,616** | **30,300** | **26,684** | **3,616** |

In the balanced training variant (`unified_metadata_balanced.csv`), training samples are equalized to the minority class count ($N = 2,838$ per class; total train = 8,514), while validation and testing sets remain identical ($N = 3,030$ each).

---

## 3. Physical Image Properties & Intensity Profile

| Physical Parameter | RSNA Cohort | COVID-19 Cohort | Statistical Difference / Confounder Status |
| :--- | :--- | :--- | :--- |
| **Width (pixels)** | $1024 \pm 0$ (100% of images) | $299 \pm 0$ (100% of images) | Absolute Disparity ($\Delta = 725\text{ px}$) |
| **Height (pixels)** | $1024 \pm 0$ (100% of images) | $299 \pm 0$ (100% of images) | Absolute Disparity ($\Delta = 725\text{ px}$) |
| **Aspect Ratio** | $1.000 \pm 0.000$ | $1.000 \pm 0.000$ | Standardized square framing |
| **File Storage Format** | DICOM (.dcm) | Portable Network Graphics (.png) | Heterogeneous bit containers |
| **Mean Intensity (0-255)** | $128.79 \pm 22.68$ | $139.52 \pm 20.89$ | Kruskal-Wallis $H = 817.45, p < 10^{-179}$ |
| **Mean Pixel StdDev** | $74.22 \pm 9.15$ | $69.88 \pm 8.63$ | Kruskal-Wallis $H = 628.71, p < 10^{-138}$ |
| **Lower 1st Percentile ($p_{01}$)** | $4.98 \pm 3.12$ | $15.03 \pm 8.76$ | Heavy pedestal shift in COVID images |
| **Upper 99th Percentile ($p_{99}$)**| $224.60 \pm 14.10$| $221.21 \pm 18.32$| Highlight saturation and clipping |

Associated Visualizations:
- Overall Class Distribution: [01_overall_class_distribution.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/01_overall_class_distribution.png)
- Overall Source Distribution: [02_overall_source_distribution.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/02_overall_source_distribution.png)
- Splits Class Breakdown: [03_class_distribution_across_splits.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/03_class_distribution_across_splits.png)
- Splits Source Breakdown: [04_source_distribution_across_splits.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/04_source_distribution_across_splits.png)
- Bimodal Resolution Disparity: [05_image_dimension_distribution.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/05_image_dimension_distribution.png)
- Pixel Intensity Distributions: [06_image_intensity_distribution.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/06_image_intensity_distribution.png)

---

## 4. Duplicate Detection & Integrity Violations

### 4.1 Exact Cryptographic Duplicates
- **Identical File MD5 Hashes**: 68 image pairs.
- **Identical Decoded Pixel Matrices (Pixel MD5)**: 84 image pairs (including the 68 identical files plus 16 cross-container identical arrays).
- **Source Breakdown**:
  - COVID-19 Cohort: 83 duplicate pairs.
  - RSNA Cohort: 1 duplicate pair.
  - Cross-Dataset Overlap: 0 pairs.

### 4.2 Cross-Split Duplicate Contamination
Out of 84 exact duplicate pairs, **27 pairs contaminate distinct data splits**:
- Examples of identical radiographs leaking into the test set:
  - `COVID-3298.png` (Assigned to Test) is 100% identical to `COVID-3299.png` (Assigned to Train).
  - `COVID-2492.png` (Assigned to Test) is 100% identical to `COVID-2493.png` (Assigned to Train).
  - `COVID-2941.png` (Assigned to Test) is 100% identical to `COVID-2942.png` (Assigned to Train).
  - `COVID-277.png` (Assigned to Test) is 100% identical to `COVID-280.png` (Assigned to Validation).

### 4.3 Actionable Integrity Recommendations
1. **Quarantine Cross-Split Duplicates**: All 27 instances in the test and validation splits must be excluded from evaluation metrics to prevent artificial score inflation.
2. **Never Prune Automatically on Heuristics**: While exact duplicates represent clerical scraping artifacts, near-duplicates in medical X-rays frequently reflect serial disease progression (e.g. day 1 vs day 4) or standard PA anatomic templates. High-risk pairs must be flagged for radiologist review rather than blindly deleted.

Full detailed logs:
- [duplicate_detection_report.csv](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/duplicate_detection_report.csv)
- [duplicate_review_report.md](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/duplicate_analysis/duplicate_review_report.md)

---

## 5. Peer-Review Publication Feasibility Assessment

### Scientific Verdict
The dataset in its current state **CANNOT be published in a reputable Q3/Q2 medical imaging journal without addressing dataset confounding and partition validity**.

If submitted in its existing form, reviewers will immediately identify:
1. That the COVID-19 classifier is an artifact detector classifying 299x299 web PNGs vs 1024x1024 DICOMs.
2. That the patient-level split claim is scientifically invalid for the COVID-19 cohort.
3. That reported 99% COVID-19 F1 scores reflect data shortcutting and cross-split test leakage rather than robust AI diagnostic competence.

**Required Action**: Before advancing to model architecture enhancements (Phase 2), ClinFusion AI must incorporate independent external validation (e.g. COVID-QU-Ex), deduplicate the test partition, and document the metadata limitations transparently.
