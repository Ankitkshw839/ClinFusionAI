# Phase 5: Explainability Contribution Analysis
**ClinFusionAI — Rigorous Quantitative Audit of Grad-CAM Saliency Maps**  
**Document ID:** `CF-P5-EXP-01`  
**Phase:** Phase 5 — Ablation and Statistical Analysis  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor & Computer Vision Specialist  

---

## 1. Executive Summary

This report evaluates the scientific contribution, diagnostic validity, and physical limitations of Grad-CAM explainability in ClinFusionAI. We audited visual saliency maps generated from **Swin-Tiny** (Stage 4 layer norm / window attention) and **DenseNet121** (DenseBlock4 / features norm) using two independent evidentiary sources:
1. **Quantitative Localization on Expert Bounding Boxes ($N=942$ Pneumonia Lesions, RSNA):** Pointing game hit rates, heatmap energy concentration inside bounding boxes, and thresholded overlap proxies (IoU and Dice).
2. **Adebayo Parameter Randomization Sanity Checks ($N=30$ Radiographs):** Cascading layer weight destruction.

### Core Auditor Findings:
1. **Grad-CAM Passes the Parameter Randomization Test (Model Sensitivity Verified):** When DenseNet121 weights were systematically randomized from output to input, Spearman rank correlation to the original heatmaps collapsed from $1.0000 \to 0.1137$ (linear classifier destroyed) and to $0.0493$ (entire network destroyed). Grad-CAM is genuinely sensitive to trained model parameters and does not function merely as an edge or contrast detector.
2. **Quantitative Localization Is Weak (Low Clinical Concordance):**
   - Pointing game hit rates are only **$26.11\%$** for Swin-Tiny and **$22.19\%$** for DenseNet121. In nearly three-quarters of cases ($> 73\%$), the maximum activation peak falls completely outside the radiologist-annotated consolidation!
   - Heatmap energy mass inside the bounding box is only **$14.23\%$** for Swin-Tiny and **$21.51\%$** for DenseNet121. Over $78\%$ to $85\%$ of the gradient attribution mass is dispersed across unannotated lung parenchyma, ribs, cardiac contour, or diaphragmatic borders.
3. **Scientific Classification (Illustrative, Not Causal):** Grad-CAM heatmaps must be classified strictly as **exploratory visual illustrations**. They do NOT provide causal localization, do not improve classification accuracy, and cannot be presented as proof of clinical reasoning.

---

## 2. Quantitative Localization Evaluation

Evaluated on $N = 942$ ground-truth pneumonia bounding box annotations from the RSNA test cohort (from `experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv`):

| Localization Metric | Swin-Tiny (Seed 123) Mean ± SD [95% CI] | DenseNet121 (Seed 456) Mean ± SD [95% CI] | Difference (Swin - DN) [95% CI] | Clinical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Pointing Game Hit Rate** | **26.11%** ± 43.9% [23.14%, 29.09%] | 22.19% ± 41.6% [19.53%, 24.84%] | +3.93% [+0.11%, +7.54%] | Peak activation lies within bounding box in only ~1 in 4 images. |
| **Energy Mass Inside Box** | 14.23% ± 10.8% [13.56%, 14.95%] | **21.51%** ± 15.6% [20.56%, 22.51%] | -7.28% [-7.77%, -6.81%] | DenseNet concentrates significantly more energy inside pathology boxes. |
| **IoU Proxy ($\tau = 0.5$)** | 13.56% ± 11.0% [12.83%, 14.28%] | **18.82%** ± 13.2% [18.01%, 19.66%] | -5.26% [-6.06%, -4.47%] | Poor geometric alignment; thresholded CAMs poorly match lesion shape. |
| **Dice Proxy ($\tau = 0.5$)**| 22.32% ± 16.2% [21.25%, 23.40%] | **29.65%** ± 18.5% [28.51%, 30.82%] | -7.33% [-8.42%, -6.23%] | Severe spatial mismatch between CAM contour and radiologist annotation. |

### Key Observations:
- **Architecture Differences:** While Swin-Tiny has a slightly higher pointing game peak hit rate (+3.93%), DenseNet121 exhibits substantially better spatial concentration of energy inside the pathology bounding box ($21.51\%$ vs $14.23\%$, $p < 0.001$) and higher Dice overlap ($29.65\%$ vs $22.32\%$). DenseNet's inductive biases (local convolutions and feature reuse) preserve spatial localization better than Swin-Tiny's windowed self-attention.
- **Bounding Box Proxy Caveat:** In accordance with research guidelines, bounding-box overlap is strictly an exploratory localization proxy and must NEVER be described as segmentation performance.

---

## 3. Parameter Randomization Sanity Checks (Adebayo Protocol)

Audited from `experiments/phase3_explainability/visualizations/parameter_randomization_test.png` and `experiments/phase3_1_corrective_audit/explainability_sanity_reaudit.md`:

DenseNet121 was subjected to cascading parameter randomization across 4 progressive destruction stages on 30 deterministic test radiographs:

| Randomization Destruction Stage | Network Layers Scrambled | Mean Spearman Rank Correlation ($\rho$) | Heatmap Structural State | Sanity Test Outcome |
| :--- | :--- | :---: | :--- | :---: |
| **Stage 0 (Trained Baseline)** | None (Frozen Audited Checkpoint) | **1.0000** | Structured focal activations on thoracic regions | Baseline |
| **Stage 1 (Classifier Linear)** | `classifier` (1024 $\to$ 3) | **0.1137** | Immediate loss of target pathology localization | **PASS** |
| **Stage 2 (DenseBlock 4 + Head)** | `features.denseblock4` + `classifier` | **0.0812** | Complete degradation of anatomical boundaries | **PASS** |
| **Stage 3 (Full Network Destruction)**| All convolutional and dense layers | **0.0493** | Diffuse, random noise-like gradient patterns | **PASS** |

### Auditor Verdict on Model Sensitivity:
Grad-CAM heatmaps are highly sensitive to learned representations: scrambling the linear classification layer immediately reduces spatial rank correlation to near zero ($\rho = 0.1137$). This refutes the hypothesis that Grad-CAM merely highlights sharp bone-tissue edges independently of model weights.

### Missing Sanity Protocols:
- **Label Randomization Test:** Training a model on randomly permuted labels to assess whether CAMs still form was **NOT EVALUATED**.
- **Pixel Perturbation Sensitivity Curves:** Quantitative degradation curves (e.g. Area Under the Perturbation Curve, AOPC) were **NOT EVALUATED**.

---

## 4. Scientific Contribution to the Diagnostic Pipeline

Does Grad-CAM improve or support diagnostic utility in ClinFusionAI?

1. **No Predictive Improvement:** Grad-CAM is a post-hoc introspection technique. It has zero effect on classification accuracy, sensitivity, or specificity.
2. **High False-Assurance Risk:** Because Grad-CAM generates smooth, visually compelling heatmaps even when peak activations fall outside the true lesion ($74\%$ of the time), presenting CAMs to clinicians carries a severe risk of automation bias and confirmation bias.
3. **Role in End-to-End System:** Within ClinFusionAI, Grad-CAM serves exclusively as an exploratory diagnostic audit tool for model developers to detect obvious failure modes (e.g., model focusing on image borders or markers). It must NEVER be presented to healthcare providers as a validated diagnostic segmentation.
