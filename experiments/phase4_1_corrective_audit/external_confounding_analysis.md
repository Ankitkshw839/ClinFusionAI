# Phase 4.1: Dataset Composition & Confounding Analysis Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Target:** External Validation Cohort ($N = 842$)  

---

## 1. Executive Summary

This audit conducts a rigorous image-level cross-tabulation and confounding analysis of the 842-image external test cohort. 

The audit reveals a critical methodological finding: **Disease class, patient age group, and data source are 100% perfectly collinear and confounded** in this external cohort:
- **100% of Normal images ($304 / 304$)** are pediatric scans (ages 1–5) from Kermany et al. (Guangzhou Women and Children's Medical Center).
- **100% of Non-COVID Pneumonia images ($505 / 505$)** are pediatric scans (ages 1–5) from Kermany et al. (Guangzhou Women and Children's Medical Center).
- **100% of COVID-19 images ($33 / 33$)** are adult/web-scraped scans from Sethy / Italian SIRM.

As an unavoidable mathematical consequence, **it is statistically impossible to isolate the effect of patient age from source institution or acquisition parameters using this cohort alone**. Any anatomical assertion (such as thymic opacity being the proven cause of false-positive COVID-19 calls) remains an empirical hypothesis rather than an established causal mechanism.

---

## 2. Empirical Cross-Tabulations

The table below summarizes the multi-way distribution from [external_cohort_cross_tabulations.csv](file:///D:/ClinFusionAI/experiments/phase4_1_corrective_audit/tables/external_cohort_cross_tabulations.csv):

### Multi-Way Cohort Composition ($N = 842$)
| Ground Truth Class | Data Source / Origin Subcohort | Patient Age Group | Hospital / Institution | Sample Count ($N$) | Proportion of Cohort |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Normal** | `Kermany_Pediatric_Normal` | Pediatric (1–5 years) | Guangzhou Women and Children's Medical Center | 304 | 36.10% |
| **Non-COVID Pneumonia** | `Kermany_Pediatric_Pneumonia` | Pediatric (1–5 years) | Guangzhou Women and Children's Medical Center | 505 | 59.98% |
| **COVID-19** | `Sethy_COVID_Scrape` | Adult / Web Scrape | Italian SIRM / Web Scrapes | 33 | 3.92% |
| **Total** | — | — | — | **842** | **100.0%** |

```
Collinearity Graph:
[Class: Normal] -------------> [Kermany Source] -------------> [Age: Pediatric 1-5] (N=304)
[Class: Pneumonia] ----------> [Kermany Source] -------------> [Age: Pediatric 1-5] (N=505)
[Class: COVID-19] -----------> [Sethy/SIRM Source] ----------> [Age: Adult/Scrape]  (N=33)

Zero overlap cells:
- Pediatric COVID-19 cases: 0 (0.0%)
- Adult Normal cases:       0 (0.0%)
- Adult Pneumonia cases:    0 (0.0%)
```

---

## 3. Metadata & Physical Acquisition Audit

Direct inspection of the underlying image files revealed substantial physical differences between the pediatric Kermany files and the adult Sethy scrapes:

1. **File Format & Compression**:
   - Total files: 817 JPEG (97.03%), 15 BMP (1.78%), 10 PNG (1.19%).
   - All 809 Kermany pediatric images are lossy JPEG images with visible 8x8 block discrete cosine transform quantization artifacts.
   - The 33 Sethy images contain a mixture of JPEG, BMP, and PNG files with heterogeneous compression and non-standard intensity histograms.
2. **Pixel Resolution & Aspect Ratio**:
   - Image Width: Mean $1,358 \text{ px}$ (Range: $443 \text{ px}$ to $3,050 \text{ px}$).
   - Image Height: Mean $1,051 \text{ px}$ (Range: $307 \text{ px}$ to $2,624 \text{ px}$).
   - Aspect Ratio: Mean $1.37$ (Range: $0.88$ to $2.58$).
   - Because all images were letterboxed into a $224 \times 224$ square with black borders, the severe aspect-ratio variations introduced non-uniform vertical and horizontal letterbox padding.
3. **Radiographic Projection (AP vs. PA)**:
   - In pediatric patients aged 1–5, chest radiographs are virtually always acquired in the **Anteroposterior (AP) supine or immobilized sitting position**.
   - In adult training cohorts (RSNA), radiographs are predominantly **Posteroanterior (PA) erect**.
   - AP projection inherently causes 15–20% geometric magnification of anterior thoracic structures (anterior mediastinum, heart, and thymus), as well as clavicle elevation and rib horizontalization.
4. **Patient Identifier Audit**:
   - The original clinical Kermany cohort had stripped DICOM metadata; filenames follow the pattern `person{id}_bacteria_{index}.jpeg` or `IM-{index}.jpeg`.
   - In Gate A provenance auditing, 616 apparent patient clusters were extracted from filename stems. However, because true clinical accession numbers and DICOM headers are absent, patient clustering cannot be confirmed with hospital-grade certainty.

---

## 4. Confounding Analysis: Separable vs. Inseparable Effects

| Research Question | Can It Be Separated in This Cohort? | Methodological Reason |
| :--- | :---: | :--- |
| **Pediatric Age vs. Kermany Scanner Effects** | **NO (Inseparable)** | Every pediatric image originates from Guangzhou Women and Children's Medical Center. There are no adult images from this center or pediatric images from other centers. |
| **COVID-19 Pathology vs. Adult Demographics** | **NO (Inseparable)** | All COVID-19 cases are adults; all Non-COVID cases are children. |
| **COVID-19 Pathology vs. Scraper Artifacts** | **NO (Inseparable)** | All COVID-19 cases are web-scraped; all Non-COVID cases are clinical hospital files. |
| **Anatomical Thymus vs. Technical AP Projection** | **NO (Inseparable)** | Both the physical thymus and the geometric AP magnification co-occur in the pediatric scans. |
| **Swin-Tiny vs. DenseNet121 Resilience** | **YES (Separable)** | Both models were evaluated on the exact same 842 images under identical preprocessing. |
| **Temperature Calibration Directional Impact** | **YES (Separable)** | The validation temperatures were evaluated on the exact same test probabilities. |

---

## 5. Auditor Conclusion & Guardrail Enforcement

1. **Guardrail Statement:** The claim that models failed on pediatric chest X-rays solely due to "the thymic shadow mimicking COVID-19" is a **radiologically plausible hypothesis, but scientifically unproven** due to complete confounding with Kermany acquisition protocols, AP projection geometry, and JPEG quantization.
2. **Manuscript Constraint:** Any manuscript reporting this study must explicitly disclose that disease class, patient age, and data source are completely collinear in this cohort, preventing causal attribution of individual visual features without targeted ablation studies.
