# ClinFusionAI — Phase 4: External Dataset Provenance Reconciliation Report
**Document ID:** `CF-P4-REP-01`  
**Phase:** Phase 4 — Locked External Validation  
**Date:** November 20, 2026  
**Auditor / Reproducibility Lead:** Senior Medical-Imaging AI Researcher & Independent Auditor  
**Gate Status:** **GATE A PASSED — PROVENANCE FULLY RECONCILED**  
**Data Artifact:** [image_level_provenance_table.csv](file:///D:/ClinFusionAI/experiments/phase4_external_validation/provenance/image_level_provenance_table.csv)

---

## 1. Executive Summary & Gate A Resolution

Prior to accessing external test images or initiating model inference, a formal pre-execution audit was mandated to reconcile an apparent contradiction in project records:
- **Phase 3.1 Report Description**: The 842-image external cohort was described as **"100% Hawking32/Sethy"**.
- **Phase 1.5, 1.6, and 2.4 Documentation**: The same 842-image cohort was described as containing **"809 Kermany pediatric images"** and **"33 Sethy COVID-19 images"**.

### Forensic Reconciliation Finding
The discrepancy does **not** reflect conflicting datasets, data corruption, or multiple manifests. Rather, it represents the distinction between the **distribution repository** and the **primary clinical origin** of the images:
1. **Immediate Distribution Source ("Hawking32/Sethy")**: The physical image files were acquired from the Hugging Face repository `hawking32/covid_chestXray`, which mirrors the benchmark dataset constructed by Sethy et al. (2020) (*"Detection of Coronavirus Disease (COVID-19) Based on Deep Features and Support Vector Machine"*). In the project manifest (`external_test_manifest.csv`), the metadata column `source_dataset` is designated as `"Hawking32/Sethy"`.
2. **Primary Clinical Origin ("Kermany Pediatric Cohort")**: In constructing their multi-class benchmark, Sethy et al. / Hawking32 did not collect new Normal or Pneumonia radiographs. Instead, they ingested the public benchmark from **Kermany et al. (Cell 2018)**, consisting of pediatric patients aged 1 to 5 years treated at **Guangzhou Women and Children's Medical Center, China**.
   - Exactly **304 Normal** images and **505 Non-COVID Pneumonia** images derive from Kermany et al. ($304 + 505 = \mathbf{809\text{ images}}$, or **96.08%** of the cohort).
3. **COVID-19 Primary Origin ("SIRM / Web Scrapes")**: The remaining **33 images** (3.92%) were scraped by Sethy et al. from the Italian Society of Medical and Interventional Radiology (**SIRM**) and early clinical case reports.

### Formal Gate A Verdict: **PASSED (UNCONDITIONAL)**
The provenance of all 842 images is 100% verified, cryptographically hashed, and reconciled. Phase 4 is approved to proceed to locked external evaluation.

---

## 2. Cohort Composition and Provenance Breakdown

| Stratification Category | Subcohort Origin | Primary Source Institution / Registry | Target Class | Cohort Count ($N$) | Percentage | Patient Population & Age Group |
|:---|:---|:---|:---|:---:|:---:|:---|
| **Kermany Pediatric Normal** | `Kermany_Pediatric_Normal` | Guangzhou Women and Children's Medical Center, China | Normal (Class 0) | **304** | 36.10% | Pediatric (1–5 years old) |
| **Kermany Pediatric Pneumonia**| `Kermany_Pediatric_Pneumonia`| Guangzhou Women and Children's Medical Center, China | Non-COVID Pneumonia (Class 1) | **505** | 59.98% | Pediatric (1–5 years old, viral/bacterial) |
| **Sethy / SIRM COVID-19** | `Sethy_COVID_Scrape` | Società Italiana di Radiologia Medica (SIRM) / Online Case Reports | COVID-19 (Class 2) | **33** | 3.92% | Adult / Literature Web Scrapes |
| **Total External Cohort** | — | — | **All 3 Classes** | **842** | **100.0%** | **809 Pediatric (96.1%) + 33 Adult (3.9%)** |

---

## 3. Image-Level Inventory Audit

The complete image-level provenance table has been compiled and saved to [provenance/image_level_provenance_table.csv](file:///D:/ClinFusionAI/experiments/phase4_external_validation/provenance/image_level_provenance_table.csv):
- **Manifest Path**: `D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\external_test_manifest.csv`
- **Manifest SHA-256**: `1e3c4e315d6e19e68cf32a54d9b3501df54466ffaf2394627e1003b29dfe5acf`
- **Total Valid Images**: Exactly 842 images present on disk in `D:\ClinFusionAI\datasets\hawking32_covid_chestxray\test\`.
- **Missing or Corrupted Files**: 0 images.
- **Cross-Split Overlap**: 0 images with training, validation, or internal test sets.

---

## 4. Methodological Implications for Generalization Testing

Auditing the true clinical provenance surfaces two critical factors that must govern the interpretation of external results:

### 4.1 Extreme Pediatric Domain Shift (96.1% of Cohort)
- Models trained primarily on the adult RSNA cohort (where adult ribs, cardiac silhouette, and mature lung parenchyma predominate) will encounter **severe anatomical covariate shift** on Kermany pediatric radiographs.
- Normal pediatric radiographs naturally exhibit horizontal ribs, prominent thymic shadows (which can mimic mediastinal widening or pneumonia consolidation), and elevated cardiothoracic ratios ($> 0.50$).
- Performance degradation on Normal and Pneumonia classes must be evaluated as an assessment of **cross-age pediatric generalization**, not simply cross-hospital variation.

### 4.2 Statistical Power Constraint on COVID-19 ($N = 33$)
- The external cohort contains only **33 COVID-19 cases**.
- In an $N = 33$ sample, a single classification error alters the empirical sensitivity by $\mathbf{3.03\text{ percentage points}}$ ($1/33$).
- The 95% binomial confidence interval for $30/33$ hits ($90.9\%$) spans $[76.4\%, 96.9\%]$, representing a broad margin of error ($\pm 10.2\%$).
- COVID-19 external performance must be interpreted as an exploratory sample-size limited sanity check, not a definitive validation of pandemic diagnostic sensitivity.
