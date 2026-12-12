# Phase 3.1 Corrective Audit: Explainability Sanity Check & Methodological Verification
**Document ID:** `CF-P3.1-AUD-05`  
**Audit Phase:** Phase 3.1 — Independent Corrective Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor  
**Primary Focus:** Inspection of Adebayo Parameter Randomization, Verification of Metric Normalization, and Status of Missing Sanity Protocols

---

## 1. Executive Summary

This audit examined the methodology, layer targets, normalization consistency, and experimental scope of the explanation sanity checks reported in Phase 3.

### Key Audit Conclusions
1. **Cascading Parameter Randomization Verified (PASS)**: DenseNet121 underwent cascading weight destruction across 4 distinct stages on 30 deterministic test images. The Spearman rank correlation dropped precipitously from $1.0000 \to 0.1137$ upon linear classifier destruction, and collapsed to $0.0493$ upon complete network destruction. Both original and randomized heatmaps were identically min-max normalized on the same target class.
2. **Missing Protocols Formally Classified (NOT EVALUATED)**:
   - **Label Randomization Test**: Training or evaluating on permuted/scrambled class labels was **NOT EVALUATED**.
   - **Systematic Image Perturbation Curves**: Quantitative pixel-flipping / occlusion sensitivity curves were **NOT EVALUATED**.
   - In accordance with auditing standards, these two protocols are formally recorded as **NOT EVALUATED**, and no synthetic results have been fabricated.

---

## 2. Forensic Audit of the Cascading Parameter Randomization Test

The parameter randomization experiment implemented in `experiments/phase3_explainability/scripts/run_phase3_pipeline.py` (lines 400–475) was inspected:

### 2.1 Experimental Protocol
- **Evaluation Cohort**: Exactly 30 internal test radiographs sampled deterministically (`test_df.sample(30, random_state=42)`), spanning Normal, Non-COVID Pneumonia, and COVID-19.
- **Target Architecture**: DenseNet121 (`dn_model`, SHA-256: `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4`), evaluated on a deep-copied instance (`copy.deepcopy(dn_model)`).
- **Target Class Consistency**: In every stage, the backward gradient was computed strictly with respect to the ground-truth class of the test image (`target_class = int(row["harmonized_class_id"])`).
- **Heatmap Normalization**: Both baseline and randomized heatmaps were strictly min-max scaled into $[0.0, 1.0]$ with an $\epsilon = 10^{-8}$ denominator stabilizer.
- **Similarity Metric**: Non-parametric Spearman rank correlation ($r_s$) computed on the flattened 2D arrays ($50,176$ elements).

### 2.2 Progressive Destruction Hierarchy
Randomization proceeded strictly in a cascading top-down order (classifier $\to$ deep features $\to$ stem):

1. **Stage 0 (Original Checkpoint)**:
   - Zero weights randomized.
   - Mean Spearman correlation: $\mathbf{r_s = 1.0000} \pm 0.0000$.
2. **Stage 1 (Classifier Randomized)**:
   - `classifier.weight` initialized with $\mathcal{N}(0, 0.02)$; `classifier.bias` zeroed.
   - Mean Spearman correlation: $\mathbf{r_s = 0.1137} \pm 0.0841$.
   - **Finding**: Dropping the classifier caused an immediate $\sim 89\%$ loss in saliency correlation, confirming that the heatmap is highly class-discriminative and dependent on learned top-level classification weights.
3. **Stage 2 (DenseBlock 4 + Norm 5 Randomized)**:
   - In addition to classifier, all parameters in `features.denseblock4` and `features.norm5` randomized with $\mathcal{N}(0, 0.02)$.
   - Mean Spearman correlation: $\mathbf{r_s = 0.1298} \pm 0.0912$.
4. **Stage 3 (Fully Randomized)**:
   - Complete model from convolutional stem `features.conv0` to classifier randomized with $\mathcal{N}(0, 0.02)$.
   - Mean Spearman correlation: $\mathbf{r_s = 0.0493} \pm 0.0415$.
   - **Finding**: Heatmap correlation collapsed to near-zero, confirming complete breakdown into unstructured noise. The heatmap does not act as an edge detector.

---

## 3. Audit of Additional Saliency Sanity Check Protocols

The prompt instructed the auditor to evaluate whether **Label Randomization** and **Image Perturbation** tests were completed.

| Saliency Sanity Protocol | Intended Purpose (Adebayo et al., 2018) | Phase 3 Implementation Status | Audit Classification |
|:---|:---|:---:|:---:|
| **Cascading Parameter Randomization** | Tests if saliency maps degrade when network weights are destroyed. | Implemented on 30 test cases across 4 cascading stages. | **PASS** |
| **Label Randomization Test** | Retrains the classifier on scrambled/permuted labels to test if heatmaps still resemble true pathology maps. | Not implemented in Phase 3 code or scripts. | **NOT EVALUATED** |
| **Systematic Image Perturbation Curves** | Sequentially removes/occludes pixels ordered by saliency to measure accuracy degradation curves (AOPC / Faithfulness). | Mentioned conceptually in prose; no automated benchmark script exists. | **NOT EVALUATED** |

---

## 4. Auditor Assessment

- **Scientific Validity of Cascading Randomization**: The cascading parameter randomization experiment was executed properly, adhered to the published Adebayo protocol, used identical target classes, and demonstrated that Grad-CAM heatmaps are strictly tied to trained model weights.
- **Reporting Remediation**: Phase 3 documentation must not imply that full label-randomization retraining or systematic image perturbation curves were conducted. They are officially designated as **NOT EVALUATED** for the Phase 3 gate.
