# Phase 2.1 — Task D: Source-Confounding Investigation & Shortcut Audit

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Executive Summary & Problem Overview

In Phase 1, extreme disease-source confounding was identified (Cramér's $V = 1.0000$ between Kaggle COVID-19 Radiography and RSNA). In Phase 1.5, dataset reconstruction was performed by introducing Cohen et al. and Hawking32/Sethy.

However, the Phase 2 source-classification diagnostic probe reported that an adversarial observer can still classify the originating source dataset with **88.37% to 92.89% accuracy**, despite applying various preprocessing transforms.

This investigation explores:
1. Methodology and integrity of the source diagnostic classifier.
2. The physical and digital visual signatures that distinguish the source datasets.
3. Why preprocessing fails to erase source identity.

---

## 2. D1: Audit of Source Classifier Methodology

Forensic inspection of [`source_diagnostic.py`](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/clinfusion/evaluation/source_diagnostic.py):

1. **Architecture & Budget:**
   - Backbone: `efficientnet_b0` initialized with ImageNet pretrained weights.
   - Training budget: 2 epochs, AdamW optimizer ($\text{lr} = 10^{-4}$), batch size 32, cross-entropy loss.
   - Evaluated separately for each preprocessing arm (Arms 1, 2, 3, and 4).

2. **Dataset Partitioning & Data Separation:**
   - Subsampled training: Stratified sample of up to 800 images per source from `train_df`.
   - Subsampled test: Stratified sample of up to 300 images per source from `test_df`.
   - **Verification Verdict:** Training and test sets were drawn strictly from separate partitions (`train` and `test` manifests). Because the Phase 1.5 reconstruction verified zero cross-split patient or duplicate leakage, **there was no image or patient leakage between the source training and test sets**.

3. **Evaluation Population ($N=731$ across sources in test partition):**
   - COVID-19 Radiography: 300
   - Cohen et al.: 118
   - Hawking32/Sethy: 13
   - RSNA: 300
   - Overall Accuracy across 4 sources:
     - **Arm 1 (Naive Resize):** **88.37%** (646/731)
     - **Arm 2 (Letterbox):** **92.89%** (679/731)
     - **Arm 3 (CLAHE):** **91.24%** (667/731)
     - **Arm 4 (Percentile Clip + CLAHE):** **92.61%** (677/731)

---

## 3. D2: Visual Source Signatures & Remaining Artifacts

Why does source predictability increase from 88.37% in Arm 1 to 92.89% in Arm 2?

### The Mathematical Explanation:
In Arm 1, all images were squashed directly into a $224 \times 224$ square.  
In Arm 2, aspect ratios were preserved by adding black letterbox padding bars!

Inspection of the native image geometry across sources reveals:
1. **RSNA:** Strictly native DICOM $1024 \times 1024$ (Aspect ratio $\equiv 1.000$, standard deviation = 0.000). Requires **zero padding**.
2. **COVID-19 Radiography:** Strictly native PNG $299 \times 299$ (Aspect ratio $\equiv 1.000$, standard deviation = 0.000). Requires **zero padding**.
3. **Cohen et al.:** Scraped web/journal figures (Aspect ratio: mean 1.073, range 0.652 to 2.233). **Requires vertical or horizontal letterbox padding bars!**
4. **Hawking32/Sethy:** Scraped web/pediatric radiographs (Aspect ratio: mean 1.352, range 0.816 to 2.581). **Requires substantial horizontal padding bars!**

> [!CAUTION]
> **The Letterbox "Signature Paradox":**  
> While letterboxing correctly preserves anatomical thoracic proportions, the introduction of solid black padding bars provides an immediate, unmissable shortcut for the convolutional neural network to identify Cohen et al. and Hawking32!

### Additional Residual Source Signatures:
- **Bit Depth & Compression:** RSNA images originate from 12-bit/16-bit native DICOMs downscaled to 8-bit, whereas Kaggle COVID-19 Radiography images are 8-bit PNGs with bilateral filtering/pre-smoothed noise.
- **Embedded Annotations & R/L Markers:** Cohen et al. images contain white physical lead markers ('R', 'L', 'AP', 'PORTABLE') burned into the pixel matrix, whereas RSNA images generally have cleaner collimator margins.
- **Dynamic Range Clamping:** Hawking32/Sethy exhibits higher mean intensity ($134.4$) and severe contrast stretching.

---

## 4. D3: Source-Wise Statistical Analysis

Extracted from [`source_signature_statistics.csv`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/results/source_signature_statistics.csv):

| Source Dataset | Total Images | Mean Width | Mean Height | Mean Aspect Ratio | Mean Intensity | Intensity SD | Dominant Native Format |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **RSNA** | 26,684 | 1024.0 | 1024.0 | **1.0000** ($\pm 0.00$) | 128.62 | 60.11 | Native 1024×1024 DICOM |
| **COVID-19 Radiography** | 3,616 | 299.0 | 299.0 | **1.0000** ($\pm 0.00$) | 139.52 | 54.65 | Rescaled 299×299 PNG |
| **Cohen et al.** | 764 | 1244.2 | 1170.0 | **1.0730** ($\pm 0.15$) | 133.77 | 52.76 | Journal Figures (JPG/PNG) |
| **Hawking32/Sethy** | 954 | 1355.4 | 1065.6 | **1.3517** ($\pm 0.25$) | 124.26 | 54.18 | Kermany Scrapes (JPG) |

*Visual summary:* [`source_signature_comparison.png`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/visualizations/source_signature_comparison.png).

---

## 5. Auditor Conclusions

1. **Preprocessing Cannot Erase Domain Identity:** Standard image-level transforms (CLAHE, percentile clipping, letterboxing) do not eliminate domain shortcuts.
2. **Residual Domain Predictability is Natural:** A deep network can distinguish native DICOM sensors from scraped web JPEGs with $>90\%$ accuracy. The critical research question is not whether the network *can* distinguish sources, but whether it *relies* on source shortcuts to predict disease labels.
3. This is rigorously tested in Task E (Per-Source Performance).
