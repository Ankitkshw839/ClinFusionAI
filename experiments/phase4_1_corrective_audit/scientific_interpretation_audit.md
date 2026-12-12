# Phase 4.1: Scientific Interpretation & Claim Audit Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Target:** Scientific Claims & Interpretations in Phase 4  

---

## 1. Executive Summary

This audit critically examines the scientific claims and conclusions articulated in the Phase 4 external validation reports. In high-stakes medical machine learning, precision of language is a matter of scientific ethics. Researchers must maintain a clear distinction between:
1. **A Completed Evaluation Protocol:** The methodological integrity, zero-leakage quarantine, and reproducible statistical execution of an experiment.
2. **Successful External Generalization:** Whether model weights and learned representations maintain high diagnostic accuracy on out-of-distribution clinical populations.
3. **Statistical Superiority on One Dataset:** Demonstrating that Model A outperforms Model B on a specific cohort at a chosen significance level.
4. **Clinical Validation:** Prospective, multi-center, real-world deployment assessing actual patient outcomes under regulatory oversight.

Phase 4 successfully completed its **evaluation protocol**, but demonstrated **catastrophic external generalization failure** on the pediatric cohort. Furthermore, while Swin-Tiny established **statistical superiority over DenseNet121 on this specific dataset**, neither model has undergone **clinical validation**.

---

## 2. Classification of Core Experimental Claims

Every major claim from the Phase 4 consolidated report was audited against the empirical evidence in [claim_verification_matrix.csv](file:///D:/ClinFusionAI/experiments/phase4_1_corrective_audit/tables/claim_verification_matrix.csv):

| Claim # | Claim Statement | Audit Classification | Justification & Guardrails |
| :---: | :--- | :---: | :--- |
| **1** | Zero image-level duplication | **VERIFIED** | SHA-256 pixel hashes across all 842 images matched zero internal training/val/test images. |
| **2** | Zero patient-level overlap | **PARTIALLY VERIFIED** | Filename stems (616 patient clusters) show zero overlap with internal IDs, but stripped DICOM headers prevent hospital-grade certification. |
| **3** | Strong external generalization failure | **VERIFIED** | Macro-F1 dropped by 59.7% in Swin-Tiny and 67.5% in DenseNet121; overall accuracy collapsed to 38.1% and 30.6%. |
| **4** | Thymic shadow causes COVID-19 overcalling | **HYPOTHESIS** | Radiologically plausible, but unproven due to 100% confounding with Kermany acquisition protocols, low kVp, and AP projection. |
| **5** | Swin-Tiny superiority over DenseNet121 | **PARTIALLY VERIFIED** | Statistically significant on this specific 842-image cohort ($p < 0.0001$), but cannot be claimed as general superiority across populations. |
| **6** | Confidence inversion on errors | **VERIFIED** | Swin-Tiny mean confidence on errors (81.24%) is significantly higher than on correct predictions (74.57%). |
| **7** | Severe calibration deterioration | **VERIFIED** | Raw ECE reached 41.18% (Swin) and 29.66% (DenseNet). Temperature scaling provided modest improvement but failed to resolve miscalibration. |
| **8** | Adult population generalization | **UNSUPPORTED** | Cohort has only 33 adult images (100% COVID-19 web scrapes, zero adult Normal or Pneumonia controls). Adult OOD generalization cannot be measured. |
| **9** | Pediatric population generalization | **RETRACTED** | Adult-trained models fail catastrophically on children (Normal sensitivity $\approx 14\%$). Pediatric application is strictly contraindicated. |
| **10** | Clinical deployment restrictions | **VERIFIED** | Mandatory restrictions must be enforced; standalone clinical use is dangerous and strictly prohibited. |

---

## 3. Methodological Distinctions

### 3.1 Completed Protocol vs. Successful Generalization
- **Completed Protocol (PASSED):** The execution of Phase 4 adhered to gold-standard experimental protocols: frozen model weights, locked canonical preprocessing (Arm 2), zero test-time tuning, zero external temperature fitting, and paired non-parametric bootstrapping.
- **External Generalization (FAILED):** Macro-F1 collapsed from $81.01\%$ to $32.64\%$. Clinically, a diagnostic test with $38.1\%$ accuracy and a $4.26\%$ positive predictive value for COVID-19 has failed out-of-distribution generalization.

### 3.2 Statistical Superiority vs. Universal Superiority
- Swin-Tiny defeated DenseNet121 on accuracy ($38.12\%$ vs. $30.64\%$, McNemar $p = 4.87 \times 10^{-5}$) and Macro-F1 ($+6.62\%$ paired bootstrap advantage, $p < 0.001$).
- **Crucial Limitation:** This superiority indicates that Swin-Tiny's hierarchical self-attention is *more resilient to extreme domain perturbation* than DenseNet121. It does NOT imply that Swin-Tiny is universally superior in other clinical environments, hospitals, or disease prevalences.

### 3.3 Research Prototype vs. Clinical Validation
- Neither Swin-Tiny nor DenseNet121 is clinically validated.
- Clinical validation requires prospective, multi-institutional evaluation on consecutive, unselected patients with laboratory confirmation (RT-PCR, culture) and documented patient safety endpoints. 
- Using retrospective public datasets aggregated from the internet does not constitute clinical validation.
