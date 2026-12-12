# ClinFusionAI — Phase 3: Diagnostic Performance & Clinical Efficacy Report
**Document ID:** `CF-P3-REP-04`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Evaluation Cohort:** Full Internal Test Set ($N = 4,828$ images)  
**Evaluated Models:** Swin-Tiny (`swin_tiny_arm2_seed123`) vs. DenseNet121 (`densenet121_arm2_seed456`)

---

## 1. Executive Summary & Diagnostic Context

This report provides the exhaustive, uncorrupted diagnostic performance evaluation of the primary Vision Transformer (**Swin-Tiny**) and reference convolutional network (**DenseNet121**) on the ClinFusionAI internal test cohort ($N = 4,828$ radiographs across four source domains). Both models were evaluated using frozen checkpoints under the strict Arm 2 preprocessing pipeline (Letterbox $224 \times 224$, Bicubic interpolation, ImageNet normalization, no CLAHE). The external test dataset ($N = 1,208$) remained strictly quarantined throughout all analyses.

### Key Performance Findings
1. **Macro-F1 & Accuracy**:
   - Swin-Tiny achieved a **Macro-F1 of 81.01%** and an overall accuracy of **81.61%** (3,940 / 4,828 correct).
   - DenseNet121 achieved a **Macro-F1 of 80.17%** and an overall accuracy of **79.93%** (3,859 / 4,828 correct).
   - Swin-Tiny achieved an absolute gain of **+0.84% Macro-F1** and **+1.68% overall accuracy** (+81 net correct classifications).
2. **Discriminative Capacity (ROC-AUC)**:
   - Swin-Tiny achieved a Macro One-vs-Rest ROC-AUC of **0.9308** compared to **0.9208** for DenseNet121 (+0.0100 gain).
3. **Class-Specific Efficacy**:
   - Both architectures demonstrated near-perfect identification of **COVID-19** (ROC-AUC $> 0.997$, Sensitivity $> 93\%$, Specificity $> 99\%$).
   - The primary diagnostic bottleneck across both architectures resides in **Non-COVID Pneumonia detection** (Swin-Tiny F1: 62.09%, DenseNet121 F1: 59.84%), driven by asymmetric confusion with subtle normal radiographs.

---

## 2. Comprehensive Multi-Class Performance Comparison

| Metric | Swin-Tiny (E08, Seed 123) | DenseNet121 (DN121, Seed 456) | Absolute Difference ($\Delta$) | Superior Architecture |
|:---|:---:|:---:|:---:|:---:|
| **Macro-F1 Score** | **81.01%** | 80.17% | +0.84% | **Swin-Tiny** |
| **Overall Accuracy** | **81.61%** (3,940 / 4,828) | 79.93% (3,859 / 4,828) | +1.68% (+81 images) | **Swin-Tiny** |
| **Balanced Accuracy** | 82.59% | **82.77%** | -0.18% | DenseNet121 |
| **Macro ROC-AUC (OvR)** | **0.9308** | 0.9208 | +0.0100 | **Swin-Tiny** |
| **Total Parameter Count**| **27.5 M** | 6.95 M | +20.55 M | DenseNet121 |
| **Inference Latency (GPU)**| 3.8 ms / image | **2.1 ms / image** | +1.7 ms | DenseNet121 |

---

## 3. Granular Class-Wise Performance Metrics

The complete $3 \times 3$ confusion matrices for both models on the 4,828 test cases are summarized below:

```
Swin-Tiny Confusion Matrix:
               Predicted Normal    Predicted Pneumonia    Predicted COVID-19    Total True
True Normal          2,638                 571                     3              3,210
True Pneumonia         252                 679                    21                952
True COVID-19           23                  18                   625                666
Total Pred           2,913               1,268                   649              4,828

DenseNet121 Confusion Matrix:
               Predicted Normal    Predicted Pneumonia    Predicted COVID-19    Total True
True Normal          2,530                 677                     5              3,212
True Pneumonia         244                 686                    22                952
True COVID-19            7                  14                   643                664
Total Pred           2,781               1,377                   670              4,828
```

### 3.1 Class 0: Normal Radiographs ($N = 3,210$)
- **Swin-Tiny**: Sensitivity: **82.18%**, Specificity: 82.89%, PPV (Precision): 90.59%, F1-Score: **86.18%**, ROC-AUC: **0.9148**, PR-AUC: **0.9498**.
- **DenseNet121**: Sensitivity: 78.83%, Specificity: **84.38%**, PPV (Precision): **91.00%**, F1-Score: 84.48%, ROC-AUC: 0.9051, PR-AUC: 0.9443.
- **Analysis**: Swin-Tiny correctly identified 108 more normal lungs than DenseNet121, substantially reducing unnecessary pneumonia over-calls.

### 3.2 Class 1: Non-COVID Pneumonia ($N = 952$)
- **Swin-Tiny**: Sensitivity: 72.11%, Specificity: **84.70%**, PPV (Precision): **54.52%**, F1-Score: **62.09%**, ROC-AUC: **0.8797**, PR-AUC: **0.6544**.
- **DenseNet121**: Sensitivity: **72.83%**, Specificity: 82.05%, PPV (Precision): 50.78%, F1-Score: 59.84%, ROC-AUC: 0.8598, PR-AUC: 0.6257.
- **Analysis**: While DenseNet121 captures 7 additional pneumonia cases (Sensitivity 72.83% vs 72.11%), it pays a heavy false-positive penalty (677 false positives vs 571 for Swin). Consequently, Swin-Tiny achieves higher PPV (+3.74%) and higher F1-score (+2.25%).

### 3.3 Class 2: COVID-19 Pneumonia ($N = 666$)
- **Swin-Tiny**: Sensitivity: 93.47%, Specificity: **99.43%**, PPV (Precision): **96.07%**, F1-Score: 94.75%, ROC-AUC: **0.9979**, PR-AUC: **0.9897**.
- **DenseNet121**: Sensitivity: **96.66%**, Specificity: 99.36%, PPV (Precision): 95.74%, F1-Score: **96.20%**, ROC-AUC: 0.9975, PR-AUC: 0.9833.
- **Analysis**: Both models demonstrate clinical-grade sensitivity and specificity for COVID-19, with DenseNet121 exhibiting slightly higher sensitivity (+3.19%) and Swin-Tiny exhibiting slightly higher specificity and ROC-AUC.

---

## 4. Source-Domain Breakdown & Confounding Audit

Performance across the four constituent data sources reveals critical clinical nuances:

| Data Source Domain | Cohort Size ($N$) | Dominant Classes | Swin-Tiny Acc | Swin-Tiny Macro-F1 | DenseNet121 Acc | DenseNet121 Macro-F1 |
|:---|:---:|:---|:---:|:---:|:---:|:---:|
| **RSNA Pneumonia** | 4,162 | Normal, Non-COVID Pneumonia | **80.20%** | **49.75%** | 77.85% | 48.35% |
| **COVID-19 Radiography** | 535 | COVID-19, Normal | 96.45% | 32.73% | **99.07%** | **33.18%** |
| **Cohen et al.** | 118 | COVID-19, Severe Pneumonia | 63.56% | **40.72%** | **66.10%** | 39.59% |
| **Hawking32 / Sethy** | 13 | COVID-19, Normal | **84.62%** | **45.83%** | **84.62%** | **45.83%** |

### Insights on Domain Shift
1. **RSNA Dominance (86.2% of cohort)**:
   - On the massive, real-world clinical RSNA cohort, Swin-Tiny outperforms DenseNet121 by +2.35 percentage points in overall accuracy (80.20% vs. 77.85%).
2. **Cohen Severe Disease Degradation**:
   - Both models experience substantial performance drops on Cohen et al. (accuracies in the 63–66% range). As documented in Phase 1 audits, Cohen radiographs derive from diverse published case reports with severe bilateral consolidation and pervasive ICU medical apparatus (endotracheal tubes, ECG leads), representing high clinical severity and distinct imaging protocols.

---

## 5. Diagnostic Visualizations

The complete diagnostic curves and matrices generated during Phase 3 are archived and viewable:
- **Confusion Matrices**: [swin_tiny_confusion_matrix.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_confusion_matrix.png) and [densenet121_confusion_matrix.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_confusion_matrix.png)
- **Receiver Operating Characteristic (ROC) Curves**: [swin_tiny_roc_curves.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_roc_curves.png) and [densenet121_roc_curves.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_roc_curves.png)
- **Precision-Recall (PR) Curves**: [swin_tiny_pr_curves.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_pr_curves.png) and [densenet121_pr_curves.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_pr_curves.png)
