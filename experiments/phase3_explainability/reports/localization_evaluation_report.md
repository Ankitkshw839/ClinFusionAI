# ClinFusionAI — Phase 3: Quantitative Localization Evaluation Report
**Document ID:** `CF-P3-REP-02`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Annotation Population:** RSNA Pneumonia Detection Cohort (942 test patients, 1,513 clinical consensus bounding boxes)  
**Evaluation Scope:** Swin-Tiny (`swin_tiny_arm2_seed123`) vs. DenseNet121 (`densenet121_arm2_seed456`)

---

## 1. Provenance and Integrity of Ground-Truth Annotations

A fundamental requirement of clinical AI auditing is that quantitative spatial localization metrics must only be calculated against authentic, expert-annotated lesion boundaries.

### 1.1 Dataset Provenance Audit
1. **RSNA Pneumonia Detection Challenge (`stage_2_train_labels.csv`)**:
   - Contains authentic clinical bounding boxes independently annotated by board-certified thoracic radiologists for lung opacities consistent with bacterial or non-COVID pneumonia.
   - Within the frozen ClinFusionAI Internal Test Set (4,828 total images), exactly **942 patients** possess confirmed positive targets (`Target = 1`), accounting for **1,513 individual lung opacity bounding boxes**.
   - This constitutes the *sole valid quantitative localization cohort* in Phase 3.
2. **Cohen et al. COVID-19 Image Data Collection**:
   - The file `imageannotation_ai_lung_bounding_boxes.json` contains gross organ lung field segmentations (whole left lung / whole right lung), not pathological COVID-19 ground-glass or consolidation boundaries.
   - Conflating gross anatomical boundaries with lesion localization would artificially inflate hit rates and constitutes a methodological error. Hence, Cohen boxes were excluded from lesion localization scoring.
3. **COVID-19 Radiography Database & Hawking32/Sethy**:
   - Possess image-level diagnostic labels only; no authentic radiologist lesion bounding boxes exist.
   - No synthetic or pseudo-bounding boxes were generated.

---

## 2. Spatial Coordinate Transformation Pipeline

RSNA radiographs possess native dimensions of $1024 \times 1024$ pixels. To evaluate Grad-CAM heatmaps generated on $224 \times 224$ inputs, ground-truth bounding box coordinates $(x_0, y_0, w_0, h_0)$ were transformed through the canonical Arm 2 letterbox mapping:

Let $W_0 = 1024, H_0 = 1024$ and target size $S = 224$:
1. Aspect scale: $s = \min(S / W_0, S / H_0) = 224 / 1024 = 0.21875$.
2. Scaled dimensions: $W_{\text{new}} = \text{round}(W_0 \times s) = 224, H_{\text{new}} = \text{round}(H_0 \times s) = 224$.
3. Offsets: $\Delta x = (S - W_{\text{new}}) / 2 = 0, \Delta y = (S - H_{\text{new}}) / 2 = 0$.
4. Mapped bounding box:
   $$x_{224} = x_0 \times s + \Delta x, \quad y_{224} = y_0 \times s + \Delta y$$
   $$w_{224} = w_0 \times s, \quad h_{224} = h_0 \times s$$

This transformation was verified in unit tests ([test_coordinate_mapping.py](file:///D:/ClinFusionAI/experiments/phase3_explainability/tests/test_coordinate_mapping.py)) to ensure strict mathematical reversibility and zero clipping distortion.

---

## 3. Quantitative Localization Metrics

For each test image, the Ground-Truth-Class CAM for Pneumonia ($c=1$) was evaluated against the multi-box ground truth mask $M_{\text{GT}} \in \{0, 1\}^{224 \times 224}$:

### 3.1 Pointing Game Accuracy
The Pointing Game evaluates whether the single most salient spatial location identified by the network falls within an annotated clinical lesion:
$$(x^*, y^*) = \arg\max_{(x, y)} \widetilde{M}(x, y)$$
$$\text{Hit} = \begin{cases} 1 & \text{if } (x^*, y^*) \in \bigcup_{b \in B} b \\ 0 & \text{otherwise} \end{cases}$$
$$\text{Pointing Game Accuracy} = \frac{1}{N} \sum_{i=1}^N \text{Hit}_i$$

### 3.2 Heatmap Mass (Energy) Inside Lesion
Measures the proportion of the total continuous activation mass localized inside the lesion boundaries versus background parenchyma or extraneous structures:
$$\text{Energy Inside} = \frac{\sum_{(x, y) \in M_{\text{GT}}} \widetilde{M}(x, y)}{\sum_{(x, y)} \widetilde{M}(x, y)}$$

### 3.3 Thresholded Overlap (IoU and Dice at $\tau = 0.50$)
The continuous heatmap is binarized at $\tau = 0.50$ of its peak activation:
$$M_{\tau} = \mathbb{I}(\widetilde{M} \ge 0.50)$$
$$\text{IoU} = \frac{|M_{\tau} \cap M_{\text{GT}}|}{|M_{\tau} \cup M_{\text{GT}}|}, \quad \text{Dice} = \frac{2 |M_{\tau} \cap M_{\text{GT}}|}{|M_{\tau}| + |M_{\text{GT}}|}$$

---

## 4. Quantitative Results & Comparison

Exhaustive evaluation across all 942 test patients with confirmed pneumonia bounding boxes yielded the following results (cached in [rsna_pneumonia_localization_results.csv](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/localization/rsna_pneumonia_localization_results.csv) and [localization_summary_metrics.json](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/localization/localization_summary_metrics.json)):

| Localization Metric | Swin-Tiny (E08, Seed 123) | DenseNet121 (DN121, Seed 456) | Absolute Difference ($\Delta$) | Superior Architecture |
|:---|:---:|:---:|:---:|:---:|
| **Pointing Game Accuracy** | **26.11%** (246 / 942) | 22.19% (209 / 942) | +3.92% | **Swin-Tiny** |
| **Heatmap Mass Inside Lesion** | 14.23% | **21.51%** | -7.28% | **DenseNet121** |
| **Mean IoU ($\tau = 0.50$)** | 13.56% | **18.82%** | -5.26% | **DenseNet121** |
| **Mean Dice ($\tau = 0.50$)** | 22.32% | **29.65%** | -7.33% | **DenseNet121** |
| **Total Evaluated Cohort** | 942 patients | 942 patients | 0 | Identical |
| **Total Clinical Bounding Boxes**| 1,513 boxes | 1,513 boxes | 0 | Identical |

---

## 5. In-Depth Clinical Interpretation & Audit Insights

### 5.1 The Attention Resolution Paradox
1. **Swin-Tiny's Focal Precision**:
   - Swin-Tiny achieves a higher Pointing Game Accuracy (+3.92 percentage points higher than DenseNet121: 26.11% vs. 22.19%).
   - The shifted-window self-attention mechanism produces sharp, localized token clusters. When Swin-Tiny attends to pneumonia, its peak activation frequently lands directly within focal consolidations.
2. **DenseNet121's Diffuse Spatial Coverage**:
   - DenseNet121 achieves significantly higher total energy inside the lesion (21.51% vs. 14.23%) and higher mean Dice overlap (29.65% vs. 22.32%).
   - Due to dense skip connections and standard 2D convolutions with broad receptive fields, DenseNet121 spreads activation diffusely across the entire affected hemithorax. While this lowers peak pointing accuracy, it captures a greater proportion of multi-focal infiltrates.

### 5.2 Critical Clinical Reality Check: Weakly-Supervised Localization Limits
A critical finding of Phase 3 is that **neither architecture functions as a reliable stand-alone lesion detector**:
- A Pointing Game Accuracy of 26.11% (Swin-Tiny) means that in **73.89% of confirmed pneumonia cases**, the single most salient Grad-CAM pixel falls outside the radiologist-annotated consolidation box (often on the cardiac border, diaphragm, clavicle, or contralateral lung).
- In medical practice, presenting raw Grad-CAM heatmaps to a clinician with the claim that they "highlight the pneumonia lesion" would be clinically misleading in roughly 3 out of 4 cases.
- **Auditor Verdict**: Grad-CAM heatmaps are valuable for auditing model attention, verifying absence of shortcut learning (e.g. text markers), and providing coarse contextual saliency. However, **they cannot substitute for dedicated object detection (e.g. Faster R-CNN, YOLO) or semantic segmentation (UNet) architectures trained with direct bounding-box or pixel-level loss functions.**
