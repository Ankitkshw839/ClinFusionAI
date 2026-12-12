# Phase 4: Internal vs. External Generalization Gap Analysis
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor / Researcher:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Protocol:** Locked, Zero-Leakage External Evaluation  

---

## 1. Executive Summary

This report evaluates the out-of-distribution generalization capability of the two frozen ClinFusionAI classifiers:
1. **Primary ViT:** Swin-Tiny (`swin_tiny_arm2_seed123`, SHA-256: `de6d5055...`)
2. **Reference CNN:** DenseNet121 (`densenet121_arm2_seed456`, SHA-256: `56051862...`)

Both models were evaluated on the quarantined external test cohort ($N = 842$ images) under identical Arm 2 preprocessing (224×224 letterbox, bicubic interpolation, 3-channel grayscale replication, ImageNet normalization, no CLAHE). Neither model weights, nor classification heads, nor classification thresholds ($0.5$ argmax) were modified.

The external evaluation revealed a **catastrophic out-of-distribution performance collapse**:
- **Swin-Tiny:** Overall accuracy dropped from **81.61%** (internal) to **38.12%** (external), a relative decline of **-53.28%**. Macro-F1 dropped from **81.01%** to **32.64%** (relative decline of **-59.70%**).
- **DenseNet121:** Overall accuracy dropped from **79.93%** to **30.64%** (relative decline of **-61.66%**). Macro-F1 dropped from **80.17%** to **26.04%** (relative decline of **-67.52%**).

This collapse is directly traceable to the underlying clinical provenance of the external cohort: **96.08% ($809 / 842$) of the external cohort consists of pediatric radiographs (children aged 1–5 years from Guangzhou Women and Children's Medical Center)**, whereas the training cohort comprised predominantly adult patients (RSNA Pneumonia Challenge, COVID-QU-Ex).

---

## 2. Quantitative Generalization Gap Comparison

The table below contrasts the verified internal test performance ($N = 4,828$) against the locked external test performance ($N = 842$) from [internal_vs_external_comparison.csv](file:///D:/ClinFusionAI/experiments/phase4_external_validation/metrics/internal_vs_external_comparison.csv).

| Model | Metric | Internal Test ($N=4,828$) | External Test ($N=842$) | Absolute Difference | Relative Change (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | **Overall Accuracy** | 81.61% | 38.12% | -0.4348 | **-53.28%** |
| | **Macro-F1** | 81.01% | 32.64% | -0.4836 | **-59.70%** |
| | Normal F1 | 86.18% | 24.02% | -0.6216 | **-72.13%** |
| | Non-COVID Pneumonia F1 | 62.09% | 65.89% | +0.0380 | **+6.12%** |
| | COVID-19 F1 | 94.75% | 8.01% | -0.8673 | **-91.54%** |
| **DenseNet121** | **Overall Accuracy** | 79.93% | 30.64% | -0.4929 | **-61.66%** |
| | **Macro-F1** | 80.17% | 26.04% | -0.5413 | **-67.52%** |
| | Normal F1 | 84.48% | 20.06% | -0.6443 | **-76.26%** |
| | Non-COVID Pneumonia F1 | 59.84% | 50.12% | -0.0972 | **-16.24%** |
| | COVID-19 F1 | 96.20% | 7.94% | -0.8826 | **-91.75%** |

```
Performance Drop Visualization:
Internal vs External Macro-F1 Drop:
Swin-Tiny:   [====================] 81.01% -> [========] 32.64% (-59.7%)
DenseNet121: [=================== ] 80.17% -> [======  ] 26.04% (-67.5%)
```

A publication-grade comparative visualization of this collapse is saved in [plots/internal_vs_external_performance_drop.png](file:///D:/ClinFusionAI/experiments/phase4_external_validation/plots/internal_vs_external_performance_drop.png).

---

## 3. Class-by-Class Generalization Breakdown

### 3.1 Normal Class Collapse ($N = 304$)
- **Internal Performance:** Swin-Tiny achieved 86.18% F1; DenseNet121 achieved 84.48% F1.
- **External Performance:** Swin-Tiny sensitivity collapsed to **14.14%** (43 / 304 correct); DenseNet121 collapsed to **11.51%** (35 / 304 correct).
- **Failure Mechanism:** Of the 304 normal pediatric radiographs, Swin-Tiny misclassified **253 cases as COVID-19** and 8 as Pneumonia. DenseNet121 misclassified **178 cases as COVID-19** and 91 as Pneumonia.
- **Radiological Explanation:** Normal pediatric chest radiographs feature a prominent normal thymus gland ("sail sign" or "thymic wave") occupying the superior anterior mediastinum and extending over the cardiac borders. To adult-trained feature extractors, this normal tissue density resembles extensive multifocal consolidation or ground-glass opacities, triggering false-positive infection classifications.

### 3.2 Non-COVID Pneumonia Generalization ($N = 505$)
- **Internal Performance:** Swin-Tiny achieved 62.09% F1; DenseNet121 achieved 59.84% F1.
- **External Performance:** Swin-Tiny achieved 65.89% F1 (Sensitivity: 50.69%, Specificity: 95.25%); DenseNet121 achieved 50.12% F1 (Sensitivity: 40.00%, Specificity: 70.62%).
- **Swin-Tiny Anomaly:** Swin-Tiny's Pneumonia F1 slightly improved on paper (+6.12% relative) solely due to high precision (94.12%), because the model rarely classified any external image as Normal (only 54 total Normal predictions across all 842 images). However, 241 of the 505 pediatric pneumonia cases were erroneously predicted as COVID-19.

### 3.3 COVID-19 Catastrophic Precision Collapse ($N = 33$)
- **Internal Performance:** Swin-Tiny achieved 94.75% F1; DenseNet121 achieved 96.20% F1.
- **External Performance:** Swin-Tiny F1 plummeted to **8.01%**; DenseNet121 F1 plummeted to **7.94%**.
- **Mechanistic Breakdown:** While raw sensitivity remained moderate (**66.67%** for Swin-Tiny, 22 / 33; **63.64%** for DenseNet121, 21 / 33), specificity collapsed to **38.94%** (Swin-Tiny) and **41.29%** (DenseNet121).
- **False-Positive Explosion:** Swin-Tiny predicted COVID-19 on **516 out of 842 images** (61.28% of the entire cohort!), of which 494 were false positives (253 pediatric normals + 241 pediatric pneumonias). DenseNet121 predicted COVID-19 on **496 images**, with 475 false positives.
- **Clinical Impact:** A positive predictive value (precision) of **4.26%** (Swin-Tiny) and **4.23%** (DenseNet121) means that over 95 out of every 100 patients flagged as COVID-19 are misdiagnosed.

---

## 4. Architectural Resilience: Swin-Tiny vs. DenseNet121

While both architectures suffered severe performance degradation under pediatric domain shift, Swin-Tiny demonstrated higher residual resilience across key metrics:
1. **Accuracy Retention:** Swin-Tiny retained 38.12% [95% CI: 35.04%–41.21%] vs. DenseNet121's 30.64% [95% CI: 27.55%–33.61%].
2. **Macro-F1 Retention:** Swin-Tiny achieved 32.64% [95% CI: 30.15%–35.24%] vs. DenseNet121's 26.04% [95% CI: 23.49%–28.69%]. The paired bootstrap difference (+6.62% Macro-F1 advantage for Swin-Tiny) is statistically significant ($p < 0.001$).
3. **Pneumonia Discrimination:** Swin-Tiny maintained 95.25% specificity on non-COVID pneumonia, whereas DenseNet121 degraded to 70.62%.

The hierarchical self-attention mechanism of Swin-Tiny appears to retain better localized structural discernment than DenseNet's dense feature concatenation, though neither architecture can overcome unmodeled demographic shifts without targeted domain adaptation.

---

## 5. Summary Conclusion

External validation has decisively shown that **internal test metrics (Macro-F1 ~81%) cannot be extrapolated to uncurated external populations**. Specifically, adult-trained chest X-ray deep learning models fail catastrophically when evaluated on pediatric patients due to normal anatomical structures mimicking acute infection.
