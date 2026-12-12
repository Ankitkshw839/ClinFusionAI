# Phase 3.1 Corrective Audit: Quantitative Localization Methodology & Annotation Audit
**Document ID:** `CF-P3.1-AUD-02`  
**Audit Phase:** Phase 3.1 — Independent Corrective Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor  
**Primary Focus:** Audit of Pointing Game, Heatmap Mass, Coordinate Transforms, and Bounding-Box vs. Segmentation Overlap  
**Artifact Link:** [localization_recomputed_metrics.csv](file:///D:/ClinFusionAI/experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv)

---

## 1. Executive Summary

Phase 3 reported quantitative localization performance on the RSNA Pneumonia cohort (Pointing Game accuracy: Swin-Tiny 26.11%, DenseNet121 22.19%; Mass inside box: Swin-Tiny 14.23%, DenseNet121 21.51%; Dice: Swin-Tiny 22.32%, DenseNet121 29.65%). 

This corrective audit verified the underlying mathematical formulas, rasterization algorithms, coordinate conversions, and original RSNA annotations:
1. **Annotation Counts Verified**: The RSNA internal test cohort contains **942 images**, corresponding to **942 unique patients** (1:1 mapping) and **1,513 consensus bounding boxes** from `stage_2_train_labels.csv`. Duplicate images = 0; missing annotations = 0.
2. **Correct Target Class Verified**: Grad-CAM heatmaps used in the evaluation were generated using target class $c = 1$ (Non-COVID Pneumonia), matching the ground-truth target pathology.
3. **Critical Scientific Distinction (Box Overlap vs. True Lesion Segmentation)**: The reported Dice metric is an **overlap against rectangular bounding-box envelopes**, *not* against true irregular biological lesion segmentation contours. Calling this "lesion segmentation Dice" in clinical prose is scientifically inaccurate.
4. **Weakly-Supervised Limit Confirmed**: A Pointing Game hit rate of $26.11\%$ confirms that Grad-CAM heatmaps from standard image-level classifiers do not reliably localize focal consolidations without explicit bounding-box or segmentation supervision.

---

## 2. Annotation Cohort Provenance & Integrity Audit

The original RSNA annotation file (`datasets/rsna/stage_2_train_labels.csv`) was cross-referenced against `manifests/test_manifest.csv`:

| Parameter | Audited Value | Ground-Truth Verification | Status |
|:---|:---:|:---|:---:|
| **Total RSNA Test Images** | 4,162 | Exactly 4,162 rows with `source_dataset == "RSNA"` | **PASS** |
| **Pneumonia Target Positive ($Target=1$)** | **942 images** | Exactly 942 unique `patientId` entries have $Target=1$ | **PASS** |
| **Unique Patient IDs** | **942 patients** | Exactly 942 unique patients (1 image per patient) | **PASS** |
| **Total Clinical Bounding Boxes** | **1,513 boxes** | Sum of all bounding box rows for these 942 patients | **PASS** |
| **Missing Annotation Count** | **0** | All 942 patients possess valid $(x, y, w, h)$ coordinates | **PASS** |
| **Duplicate Image / Patient Count** | **0** | No duplicated images or patient IDs in the test set | **PASS** |
| **Non-Pneumonia RSNA Test Images** | 3,220 images | Normal (Target=0) cases without bounding boxes | **PASS** |

### Multi-Box Distribution per Patient
- Patients with 1 bounding box: 457 patients (457 boxes)
- Patients with 2 bounding boxes: 411 patients (822 boxes)
- Patients with 3 bounding boxes: 62 patients (186 boxes)
- Patients with 4 bounding boxes: 12 patients (48 boxes)
- **Total**: $457 + 822 + 186 + 48 = \mathbf{1,513\text{ boxes}}$ across 942 patients.

---

## 3. Mathematical Implementation & Coordinate Conversion Audit

### 3.1 Coordinate Conversion ($1024 \times 1024 \to 224 \times 224$)
RSNA radiographs have native dimensions $W_0 = 1024, H_0 = 1024$. The pipeline applies aspect-preserving letterboxing to $S = 224$:
- Scale factor: $s = 224 / 1024 = 0.21875$.
- Offsets: $\Delta x = 0, \Delta y = 0$.
- Transformed box: $x_{224} = x_0 \times s, y_{224} = y_0 \times s, w_{224} = w_0 \times s, h_{224} = h_0 \times s$.
- **Audit Finding**: Implementation in [phase3_core/localization/metrics.py](file:///D:/ClinFusionAI/experiments/phase3_explainability/phase3_core/localization/metrics.py) is mathematically exact.

### 3.2 Bounding-Box Rasterization
Function `create_binary_mask_from_bboxes`:
```python
x1 = max(0, int(np.floor(x)))
y1 = max(0, int(np.floor(y)))
x2 = min(W, int(np.ceil(x + w)))
y2 = min(H, int(np.ceil(y + h)))
mask[y1:y2, x1:x2] = 1
```
- **Audit Finding**: Uses standard floor/ceiling integer discretization. Correctly accumulates union of multi-box regions into a single binary ground truth mask $M_{\text{GT}} \in \{0, 1\}^{224 \times 224}$.

### 3.3 Pointing Game Formulation
Evaluates whether the single maximum activation location $(y^*, x^*) = \arg\max_{(y, x)} \widetilde{M}(y, x)$ falls inside any annotated box:
$$\text{Hit} = \begin{cases} 1 & \text{if } \exists b \in B : (x_b \le x^* \le x_b + w_b) \land (y_b \le y^* \le y_b + h_b) \\ 0 & \text{otherwise} \end{cases}$$
- **Audit Finding**: Evaluated correctly on unthresholded continuous heatmaps.

### 3.4 Heatmap Mass (Energy) Inside Box
$$\text{Energy Inside} = \frac{\sum_{(x, y) \in M_{\text{GT}}} \widetilde{M}(x, y)}{\sum_{(x, y)} \widetilde{M}(x, y)}$$
- **Audit Finding**: Normalizes by total heatmap activation to measure concentration within the annotated box.

### 3.5 Bounding-Box Overlap Dice vs. Segmentation Mask Dice
$$\text{Dice}_{\text{box}}(\tau=0.50) = \frac{2 \sum_{(x, y)} \mathbb{I}(\widetilde{M}(x, y) \ge 0.50) \cdot M_{\text{GT}}(x, y)}{\sum_{(x, y)} \mathbb{I}(\widetilde{M}(x, y) \ge 0.50) + \sum_{(x, y)} M_{\text{GT}}(x, y)}$$

> [!WARNING]
> **Methodological Clarification**: In clinical literature, "Dice score" denotes voxel- or pixel-wise spatial agreement between predicted and ground-truth biological margins. Here, the ground truth is a **rectangular bounding box** containing both consolidation and surrounding aerated lung, ribs, and vasculature. 
> 
> Therefore, this metric must be termed **Bounding-Box Overlap Dice**, *not* "Lesion Segmentation Dice".

---

## 4. Recomputed Localization Metrics with 95% Bootstrap Confidence Intervals

Metrics were recomputed across all 942 patients with 2,000 bootstrap iterations (seed 42):

| Metric | Swin-Tiny (E08) Mean $\pm$ SD | Swin-Tiny 95% Bootstrap CI | DenseNet121 (DN121) Mean $\pm$ SD | DenseNet121 95% Bootstrap CI | Paired Difference ($\Delta$) | 95% CI on Difference |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Pointing Game Hit Rate** | **26.11%** $\pm 43.95\%$ | **[23.14%, 29.09%]** | 22.19% $\pm 41.57\%$ | [19.53%, 24.84%] | **+3.93%** | **[+0.11%, +7.54%]** |
| **Heatmap Mass Inside Box** | 14.23% $\pm 10.95\%$ | [13.56%, 14.95%] | **21.51%** $\pm 15.34\%$ | **[20.56%, 22.51%]** | **-7.28%** | **[-7.77%, -6.81%]** |
| **BBox Overlap IoU ($\tau=0.5$)** | 13.56% $\pm 11.39\%$ | [12.83%, 14.28%] | **18.82%** $\pm 13.11\%$ | **[18.01%, 19.66%]** | **-5.26%** | **[-6.06%, -4.47%]** |
| **BBox Overlap Dice ($\tau=0.5$)** | 22.32% $\pm 16.94\%$ | [21.25%, 23.40%] | **29.65%** $\pm 18.06\%$ | **[28.51%, 30.82%]** | **-7.33%** | **[-8.42%, -6.23%]** |

---

## 5. Audit Conclusions & Recommendations

1. **Pointing Game Hit Rate Favoring Swin-Tiny**: Swin-Tiny's $+3.93\%$ advantage in Pointing Game accuracy is statistically significant ($95\%$ CI on paired difference: $[+0.11\%, +7.54\%]$). Swin-Tiny's self-attention mechanism focuses peak saliency more frequently on focal lesion targets.
2. **DenseNet121 Provides More Diffuse Coverage**: DenseNet121's convolutional receptive fields distribute mass more diffusely throughout the affected lung, resulting in higher mass inside the box ($21.51\%$ vs $14.23\%$) and higher box overlap Dice ($29.65\%$ vs $22.32\%$).
3. **Clinical Guardrail**: Neither model can be deployed as an autonomous lesion contouring system. Both architectures exhibit Pointing Game failure rates $> 70\%$.
