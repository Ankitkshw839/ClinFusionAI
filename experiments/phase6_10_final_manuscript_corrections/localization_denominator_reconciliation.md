# Correction A — RSNA Localization Denominator Reconciliation

## Phase 6.10 | ClinFusionAI Final Manuscript Corrections

---

## 1. Issue Statement

The Phase 6 manuscript (`manuscript_draft_v1.md`) describes the localization evaluation sample as:

> "N = 942 expert-annotated pneumonia bounding boxes" (Sections 3.6, 4.4, Table 3)

This conflates the number of **images evaluated** with the number of **bounding boxes**. The user flagged that the actual counts may be 942 images with 1,513 total bounding boxes.

## 2. Evidence Sources

| Source | Path | Key Finding |
|:---|:---|:---|
| RSNA localization results CSV | `experiments/phase3_explainability/results/localization/rsna_pneumonia_localization_results.csv` | 942 rows (one per patient), `num_bboxes` column sums to 1,513 |
| Localization evaluation script | `experiments/phase3_explainability/scripts/run_phase3_pipeline.py` (lines 237–324) | Iterates over `patient_boxes_dict` keyed by patient ID; each entry contains a list of bboxes |
| Localization metrics module | `experiments/phase3_explainability/phase3_core/localization/metrics.py` | `compute_pointing_game_hit()` checks peak against **all** bboxes for one image; `create_binary_mask_from_bboxes()` merges all bboxes into a single binary mask |
| Recomputed metrics CSV | `experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv` | Contains per-metric means and CIs computed across the 942 image-level observations |

## 3. Verified Counts

| Quantity | Value | Source |
|:---|:---:|:---|
| Unique patient images evaluated | **942** | `rsna_pneumonia_localization_results.csv` row count; `len(patient_boxes_dict)` |
| Total radiologist bounding boxes | **1,513** | `sum(num_bboxes)` across all 942 rows |
| Unique patient IDs | **942** | All patient_id values are unique |

### Bounding Box Distribution

| Boxes per Image | Number of Images |
|:---:|:---:|
| 1 | 389 |
| 2 | 537 |
| 3 | 14 |
| 4 | 2 |

**Total:** 389×1 + 537×2 + 14×3 + 2×4 = 389 + 1,074 + 42 + 8 = **1,513 boxes** ✓

## 4. Metric Computation Methodology

The evaluation script computes metrics at the **image level** (one observation per patient), not at the box level:

1. **Pointing Game:** All bboxes for one patient are passed as a list. A hit is recorded if the CAM peak falls inside **any** of the bboxes. → Binary outcome per image.
2. **Energy Mass Inside Box:** All bboxes are merged into a single binary mask using `create_binary_mask_from_bboxes()`. The heatmap energy fraction inside the union mask is computed. → One scalar per image.
3. **IoU and Dice:** Computed between the thresholded CAM and the same merged binary mask. → One scalar per image.

**Conclusion:** The unit of analysis is the **image** (N = 942), not the bounding box. All reported means, standard deviations, and confidence intervals in `localization_recomputed_metrics.csv` are averaged over 942 image-level observations.

## 5. Required Manuscript Corrections

### Section 3.6 (Methods — Explainability and Localization)

**Original:** "Localization concordance was evaluated on $N = 942$ expert-annotated pneumonia bounding boxes from the RSNA cohort"

**Corrected:** "Localization concordance was evaluated on $N = 942$ RSNA test images containing a total of 1,513 radiologist-annotated pneumonia bounding boxes [17]. For each image, all bounding boxes were merged into a single ground-truth region for metric computation."

### Section 4.4 (Results — Explainability, Table 3 caption)

**Original:** "Grad-CAM Quantitative Localization on Expert Bounding Boxes ($N=942$)"

**Corrected:** "Grad-CAM Quantitative Localization on RSNA Pneumonia Images ($N=942$ images, 1,513 total bounding boxes)"

### Abstract

**Original:** "942 radiologist-annotated RSNA pneumonia bounding boxes"

**Corrected:** "942 RSNA test images containing 1,513 radiologist-annotated pneumonia bounding boxes"

## 6. Verdict

**CONFIRMED ERROR — CORRECTABLE.** The manuscript incorrectly described N = 942 as the count of bounding boxes when it is actually the count of images. The true bounding box count is 1,513. All metrics were correctly computed at the image level (N = 942); only the textual description needs correction.
