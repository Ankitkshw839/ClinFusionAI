# Phase 2.2 — Pre-Training Verification & Test Population Reconciliation Report

**Author:** Medical Imaging ML Research Engineer & Experimental Reproducibility Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_2_corrective_training/`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training)

---

## 1. Executive Summary

Prior to launching the Phase 2.2 controlled multi-seed corrective training experiment matrix (12 independent runs), this verification audit addresses two mandatory pre-training requirements:
1. **Reconciliation of the internal test population discrepancy** between the complete $N = 4,828$ manifest and the balanced $N = 1,200$ evaluation subset.
2. **Structural and state validation** of existing model checkpoints and preprocessing pipelines.

---

## 2. Part A: Internal Test Population Forensic Reconciliation

### 2.1 Problem Identification
In Phase 1.6 and the dataset reconstruction manifests, [`test_manifest.csv`](file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv) contains **4,828 records**.  
In Phase 2 and Phase 2.1 independent metric recomputation, internal test evaluations were reported on a population of **1,200 images** ($400$ per class).

### 2.2 Forensic Investigation of Subset Selection
Inspection of [`run_benchmarks.py`](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/scripts/run_benchmarks.py#L125-L127) revealed the exact deterministic sampling logic:
```python
sub_test = test_df.groupby('harmonized_class_id', group_keys=False).apply(
    lambda x: x.sample(min(len(x), 400), random_state=42)
).reset_index(drop=True)
```

**Key Findings:**
1. **Subset Membership:** Every single one of the 1,200 images is confirmed to be an authentic record of the verified 4,828-image test manifest (`is_subset = True`, 100.0% overlap).
2. **Stratification Mechanism:** The subset was formed via stratified random sampling without replacement conditioned on `harmonized_class_id`, drawing up to 400 images per class with a fixed pseudo-random seed (`random_state=42`).
3. **No Subjective / Manual Filtering:** No images were cherry-picked or manually filtered based on quality, brightness, or diagnostic difficulty.
4. **Distributional Disparity:**
   - **Full Test Manifest ($N = 4,828$):** Reflects natural prevalence skew across reconstructed sources:
     - Normal: $3,221$ images ($66.71\%$)
     - Non-COVID Pneumonia: $979$ images ($20.28\%$)
     - COVID-19: $628$ images ($13.01\%$)
   - **Sub-Test ($N = 1,200$):** Artificially balanced benchmark cohort:
     - Normal: $400$ images ($33.33\%$)
     - Non-COVID Pneumonia: $400$ images ($33.33\%$)
     - COVID-19: $400$ images ($33.33\%$)

### 2.3 Reconciliation Artifact
An image-ID-level mapping file has been generated at [`test_population_reconciliation.csv`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training/results/test_population_reconciliation.csv), explicitly tagging each of the 4,828 test images with the boolean flag `in_sub_test_1200`.

### 2.4 Dual Evaluation Mandate for Phase 2.2
In strict compliance with the audit directive:
- **Evaluation Stream 1:** Historical benchmark comparison on the balanced $N = 1,200$ sub-test.
- **Evaluation Stream 2:** Full-scale generalization evaluation across all $N = 4,828$ images of the internal test manifest.
The two populations will never be conflated or reported as equivalent.

---

## 3. Part B: Checkpoint and Configuration Integrity Validation

Both reference checkpoints from Phase 2 were loaded and validated:

| Checkpoint Identifier | File Size | Epochs | Stated Val F1 | Architecture | Load Status | Input Geometry | Output Shape | Label Ordering |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `efficientnet_b0_arm2` | 48.6 MB | 1 | 0.7354 | `efficientnet_b0` | **PASS** | $[B, 3, 224, 224]$ | $[B, 3]$ | `[0: Normal, 1: Pneumonia, 2: COVID-19]` |
| `swin_tiny_arm2` | 330.5 MB | 1 | 0.7094 | `swin_tiny_patch4_window7_224` | **PASS** | $[B, 3, 224, 224]$ | $[B, 3]$ | `[0: Normal, 1: Pneumonia, 2: COVID-19]` |

No corruptions, missing keys, or tensor dimension mismatches were detected.

---

## 4. Part C: Preprocessing Verification & Parameter Audit

The two preprocessing strategies under study in Phase 2.2 were visually and numerically verified:
1. **Arm 2 (Aspect-Preserving Letterbox):**
   - Padding: Dynamic symmetric zero-padding to square canvas ($1:1$).
   - Downsampling: Bicubic interpolation to $224 \times 224$.
   - Normalization: ImageNet mean ($[0.485, 0.456, 0.406]$) and std ($[0.229, 0.224, 0.225]$).
2. **Arm 4 (Robust Standardized Percentile Clip + CLAHE):**
   - Outlier Clipping: 1st–99th percentile intensity clipping applied **strictly per individual image** on raw grayscale array.
   - Contrast Enhancement: CLAHE ($\text{clip\_limit}=2.0, \text{tile\_grid}=(8,8)$) applied on uint8 intensity representation.
   - Padding & Normalization: Identical letterbox to $224 \times 224$ and ImageNet z-score normalization.

*Visual verification artifact:* [`preprocessing_comparison.png`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training/visualizations/preprocessing_comparison.png).

**Audit Confirmation:** Percentile clipping parameters ($1.0\%, 99.0\%$) are computed dynamically per-image; no parameters are derived, fit, or leaked from either the development validation set or the quarantined external test set.
