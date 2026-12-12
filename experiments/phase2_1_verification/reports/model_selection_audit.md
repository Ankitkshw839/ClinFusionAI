# Phase 2.1 — Task G: Model Selection Audit & Trade-off Analysis

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Audit of the Selection Rule

In Phase 2, the selection rule for designating the winning baseline model was formulated as:
$$\text{Winner} = \arg\max_{\text{model}} \left( \text{Internal Validation Macro-F1} \right)$$

This rule strictly respected the quarantine constraint: the external test set was **never** examined during model selection or hyperparameter tuning.

---

## 2. Comparison of Evaluated Models on Validation Partition

| Model Architecture | Preprocessing Arm | Val Loss | Val Accuracy (%) | Val Macro-F1 (%) | Checkpoint Size | Selection Ranking |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **EfficientNet-B0** | Arm 2 (Letterbox) | 1.1201 | **74.92%** | **73.54%** | **48.6 MB** | **#1 (Selected Winner)** |
| **Swin-Tiny** | Arm 2 (Letterbox) | 0.6458 | 71.25% | 70.94% | 330.5 MB | #2 |

---

## 3. Deep Architectural Trade-Off Analysis

### A. EfficientNet-B0 (CNN Baseline)
- **Strengths:**
  - **Convergence Speed:** Achieved 73.54% validation F1 and 74.46% test F1 in only 1 epoch (103.4 seconds).
  - **Footprint:** Model weights are compact (48.6 MB vs 330.5 MB), enabling fast inference, low VRAM consumption (well within the RTX 4060 8GB VRAM envelope), and mobile/edge deployability.
  - **High COVID Sensitivity:** Achieved 92.75% sensitivity on internal test data.
- **Weaknesses:**
  - **Inductive Bias Vulnerability:** Relies heavily on high-frequency edge filters and local contrast gradients. Prone to severe domain shortcut learning (overpredicts COVID on external scans with high textural noise).
  - **High Loss Variance:** Val loss was 1.1201 despite good accuracy, indicating uncalibrated softmax confidence.

### B. Swin-Tiny (Vision Transformer)
- **Strengths:**
  - **Hierarchical Self-Attention:** Attends to long-range anatomical dependencies across the thoracic cavity (bilateral lung symmetry, diaphragmatic contours, cardiothoracic ratio).
  - **Stable Probability Calibration:** Achieved lower validation loss (0.6458 vs 1.1201), reflecting well-calibrated posterior probabilities.
  - **Higher ROC-AUC:** Achieved **0.9208 multiclass ROC-AUC** on internal test data (compared to 0.8996 for EfficientNet-B0).
  - **Superior Cross-Source Pneumonia Sensitivity:** On Cohen et al. pneumonia cases, Swin-Tiny achieved 64.29% sensitivity vs only 35.71% for EfficientNet-B0.
- **Weaknesses:**
  - **Sample Inefficiency:** Transformers require more training epochs to tune self-attention heads than inductive CNNs. 1 epoch is insufficient for full convergence.
  - **Weight Footprint:** Checkpoint file is large (330.5 MB).

---

## 4. Evaluation of Preprocessing Arms

Although models were only trained on Arm 2, the source diagnostic probe provides crucial guidance:
- **Arm 1 (Naive Resize):** Squashes anatomy and alters the cardiothoracic ratio. Clinically inadmissible.
- **Arm 2 (Aspect-Preserving Letterbox):** Preserves thoracic anatomy, but introduces black border padding that acts as a domain signature.
- **Arm 3 (CLAHE):** Enhances subtle infiltrates, but amplifies background high-frequency noise.
- **Arm 4 (Percentile Clip + CLAHE):** Best clinical standard: eliminates pacemaker lead glare and clips extreme sensor saturation while standardizing dynamic range.

---

## 5. Auditor Recommendation

> [!TIP]
> **Defensible Journal Strategy:**  
> For the upcoming manuscript and Phase 3 explainability/retrieval experiments:
> 1. Retain **EfficientNet-B0** as the primary CNN baseline.
> 2. Retain **Swin-Tiny** as the primary Transformer architecture.
> 3. Do not discard Swin-Tiny based solely on the 1-epoch benchmark; train both models for a full 5-epoch budget on Arm 4 (Standardized Percentile Clip + CLAHE) with class-weighted loss.
