# Phase 5.1: Independent Explainability Verification Report
**ClinFusionAI — Mathematical and Methodological Audit of Grad-CAM Explainability**  
**Document ID:** `CF-P5-1-EXP-01`  
**Phase:** Phase 5.1 — Independent Statistical Verification and Claim Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor & Computer Vision Specialist  

---

## 1. Executive Summary

This audit independently verifies the explainability metrics, localization evaluations, and sanity checks reported in Phase 5:
1. **Quantitative Localization Denominators:** Evaluated on exactly $N = 942$ radiologist-annotated pneumonia bounding boxes from the RSNA chest radiograph test cohort.
2. **Localization Concordance:**
   - **Pointing Game Hit Rate:** Swin-Tiny achieved **26.11%** (95% CI: [23.14%, 29.09%]) vs. DenseNet121's **22.19%** (95% CI: [19.53%, 24.84%]). In $> 73\%$ of cases, the maximum activation peak falls entirely outside the true pathology.
   - **Energy Mass Inside Box:** Swin-Tiny concentrated only **14.23%** (95% CI: [13.56%, 14.95%]) of gradient energy inside the bounding box, compared to DenseNet121's **21.51%** (95% CI: [20.56%, 22.51%]), a significant difference of $-7.28\%$ (95% CI: [-7.77%, -6.81%]).
   - **Bounding-Box Overlap Proxies:** At threshold $\tau = 0.5$, IoU proxies are **13.56%** (Swin) and **18.82%** (DenseNet); Dice proxies are **22.32%** (Swin) and **29.65%** (DenseNet).
   - **Classification:** These are bounding-box overlap proxies, NOT segmentation performance metrics.
3. **Adebayo Parameter Randomization Sanity Checks ($N = 30$ Radiographs):**
   - Cascading weight destruction from output linear classifier to convolutional backbone confirmed a systematic collapse in Spearman rank correlation:
     - Stage 0 (Trained Baseline): $\rho = 1.0000$
     - Stage 1 (Classifier Linear Scrambled): $\rho = 0.1137$ (Immediate destruction of lesion localization)
     - Stage 2 (DenseBlock 4 Scrambled): $\rho = 0.0812$
     - Stage 3 (Full Backbone Randomization): $\rho = 0.0493$ (Pure gradient noise)
   - **Verdict:** Grad-CAM successfully passed the parameter randomization sanity test. It is genuinely sensitive to model weights and does not function merely as an edge detector.
4. **Missing Sanity Protocols Acknowledged:**
   - **Label Randomization Test:** Training a network from scratch on permuted labels was **NOT PERFORMED**.
   - **Pixel Perturbation Sensitivity Curves (AOPC):** Systematic pixel deletion/insertion was **NOT PERFORMED**.

---

## 2. Recomputed Localization Metrics Table ($N = 942$ RSNA Lesions)

| Metric | Swin-Tiny (Seed 123) Mean ± SD [95% CI] | DenseNet121 (Seed 456) Mean ± SD [95% CI] | Difference (Swin - DenseNet) [95% CI] | Verification Status |
| :--- | :---: | :---: | :---: | :---: |
| **Pointing Game Hit Rate** | **26.11%** ± 43.9% [23.14%, 29.09%] | 22.19% ± 41.6% [19.53%, 24.84%] | +3.93% [+0.11%, +7.54%] | **VERIFIED** |
| **Energy Mass Inside Box** | 14.23% ± 10.8% [13.56%, 14.95%] | **21.51%** ± 15.6% [20.56%, 22.51%] | -7.28% [-7.77%, -6.81%] | **VERIFIED** |
| **IoU Proxy ($\tau = 0.5$)** | 13.56% ± 11.0% [12.83%, 14.28%] | **18.82%** ± 13.2% [18.01%, 19.66%] | -5.26% [-6.06%, -4.47%] | **VERIFIED** |
| **Dice Proxy ($\tau = 0.5$)**| 22.32% ± 16.2% [21.25%, 23.40%] | **29.65%** ± 18.5% [28.51%, 30.82%] | -7.33% [-8.42%, -6.23%] | **VERIFIED** |

---

## 3. Strict Boundary Rules Enforced
1. Grad-CAM saliency maps must NEVER be termed "causal explanations", "proven localizations", or "segmentations".
2. They are exploratory, post-hoc visual illustrations with modest overlap against rectangular radiologist annotations.
3. DenseNet121 preserves spatial inductive bias significantly better than Swin-Tiny (+7.28% energy mass, +7.33% Dice proxy).
