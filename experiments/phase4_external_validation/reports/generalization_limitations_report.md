# Phase 4: Dataset & Generalization Limitations Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor / Researcher:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Protocol:** Locked, Zero-Leakage External Evaluation  

---

## 1. Executive Summary

This report establishes a comprehensive analysis of the methodological, demographic, and acquisition limitations of the ClinFusionAI external validation cohort ($N = 842$). 

The severe performance drop observed in Phase 4 (Macro-F1 drop from 81.01% to 32.64%) cannot be attributed to algorithmic failure alone. Rather, it exposes a fundamental scientific reality in medical machine learning: **the external test cohort represents a completely different patient demographic and clinical acquisition environment than the training data**.

Honest, transparent reporting of these limitations is required to prevent unwarranted clinical deployment and to establish realistic requirements for future domain adaptation.

---

## 2. Demographic & Anatomical Confounding

### 2.1 The Pediatric Domain Shift
- **Training Cohort:** Composed of adult chest radiographs from the RSNA Pneumonia Challenge ($N = 26,684$ total scans, typical patient age: 20–75 years) and adult COVID-19 datasets (COVID-QU-Ex).
- **External Validation Cohort:** Provenance auditing in Gate A ([reports/external_provenance_reconciliation_report.md](file:///D:/ClinFusionAI/experiments/phase4_external_validation/reports/external_provenance_reconciliation_report.md)) revealed that **96.08% ($809 / 842$) of the external cohort comprises pediatric patients aged 1 to 5 years** from Guangzhou Women and Children's Medical Center (Kermany et al.).

### 2.2 Anatomical Discrepancies (Pediatric vs. Adult Chests)
The physiological and radiologic features of infants and toddlers differ fundamentally from adults:
1. **Prominent Thymic Shadow:** In children under 5 years, the thymus gland is large and active, presenting as a prominent widening of the superior mediastinum (often with the classic "sail sign" or "thymic wave"). On 2D projection radiography, this tissue overlaps the lung apices and perihilar zones. Feature extractors trained solely on adult lungs inevitably confuse this normal pediatric structure with diffuse interstitial infiltrates or COVID-19 ground-glass opacities.
2. **Elevated Cardiothoracic Ratio (CTR):** In toddlers, a CTR of up to $0.60$ is normal, whereas in adults, a CTR $> 0.50$ indicates cardiomegaly. Models trained on adults misinterpret the enlarged cardiac silhouette as pathology.
3. **Thoracic Cage Morphology:** Pediatric ribs are oriented horizontally, and thoracic volume is proportionally smaller with fewer visible posterior rib pairs. Adult ribs slant obliquely downward.
4. **Lung Parenchyma & Motion:** Due to rapid respiratory rates and lack of voluntary breath-holding in toddlers, low-lung-volume expiratory films are frequent, causing physiological basilar crowding that mimics atelectasis or consolidation.

---

## 3. Radiographic Acquisition & Technical Discrepancies

The physical acquisition of the external radiographs introduces major technical confounding:

| Acquisition Parameter | Internal Training Cohort (RSNA / COVID-QU-Ex) | External Cohort (Kermany Pediatric / Sethy) | Radiologic Impact |
| :--- | :--- | :--- | :--- |
| **Patient Projection** | Predominantly Posteroanterior (PA), Upright | Anteroposterior (AP), Supine or Immobilized | AP projection magnifies anterior structures (heart and thymus) by 15–20%. |
| **Inspiratory Effort** | Full inspiratory breath-hold | Passive tidal volume / expiratory phase | Crowded bronchovascular markings at lung bases. |
| **X-Ray Tube Voltage (kVp)** | High kVp (110–125 kVp) with anti-scatter grid | Low kVp (60–80 kVp), gridless | Alters parenchymal contrast, soft-tissue density, and bone penetration. |
| **Image Compression** | Original DICOM uncompressed/lossless | JPEG compressed (lossy quantization artifacts) | Introduces high-frequency blocking artifacts that affect ViT patches. |
| **Field of View (FOV)** | Coned strictly to adult thoracic cage | Full pediatric torso (including abdomen and chin) | Extra-thoracic features enter the letterbox window. |

---

## 4. Label Quality & Provenance Limitations

### 4.1 Pediatric Label Provenance (Kermany Cohort)
- The Kermany dataset was collected for binary pediatric pneumonia classification (Normal vs. Pneumonia) and optical coherence tomography.
- The radiographs were screened to remove low-quality scans, but were labeled retrospectively based on billing codes and initial clinical reports, without three-physician consensus or laboratory PCR confirmation.

### 4.2 Web-Scraped COVID-19 Subcohort (Sethy Cohort)
- The 33 COVID-19 external images originated from early 2020 web scrapes (Italian Society of Medical and Interventional Radiology - SIRM, and social media case reports).
- **Severe Sample Size Limitation:** $N = 33$ is statistically underpowered. A 95% confidence interval for sensitivity covers a range of over 30 percentage points ([49.6%, 80.4%]).
- **Selection / Publication Bias:** Web-scraped cases published in early 2020 represented the most severe, dramatic, "textbook" clinical presentations, rather than typical ambulant or mild COVID-19 presentations seen in routine screening.

---

## 5. Potential Patient-Level Clustering (Leakage Risk in Public Repositories)

In public repositories like `hawking32/covid_chestXray` and Kermany et al., original DICOM headers containing authentic Patient IDs were largely stripped. 
- In Gate A, patient identifiers were extracted from filename stems (e.g., `person100_bacteria_475.jpeg` $\rightarrow$ `person100`).
- While this external cohort was held strictly quarantined from ClinFusionAI's training set, public benchmark datasets frequently suffer from cross-repository duplication. 
- In this study, we verified zero overlap with the internal training manifests by SHA-256 hash matching, but cannot rule out that public web-scraped COVID-19 images shared ancestral origins with other public collections.

---

## 6. Formal Clinical Deployment Disclaimers

> [!CAUTION]
> **NOT FOR CLINICAL USE.** The ClinFusionAI classifiers evaluated in Phase 4 (Swin-Tiny and DenseNet121) are strictly research prototypes. They have **NOT** been approved by the U.S. FDA, European CE, or any regulatory medical authority.
> 
> Under zero circumstances should these models be deployed for clinical triage, diagnostic decision support, or patient risk stratification. 
> 
> Deploying these models on pediatric patients presents an immediate danger of **false-positive COVID-19 misclassification (83% of normal children misclassified)** and potential clinical misdirection.

---

## 7. Strategic Recommendations for Future Research

1. **Explicit Pediatric Stratification:** Future models must never be evaluated on pediatric data without age-stratified normalization and pediatric training exposure.
2. **Pediatric Exclusion Filter:** Any clinical pipeline employing these classifiers must enforce an age check ($Age \ge 18$).
3. **Multi-Center Adult External Validation:** To assess authentic out-of-distribution generalization for adult pneumonia and COVID-19, an independent adult cohort (such as MIMIC-CXR or CheXpert) with verified DICOM headers must be acquired.
