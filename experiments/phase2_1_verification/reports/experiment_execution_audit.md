# Phase 2.1 — Task A: Complete Experiment Execution Audit

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Target Publication:** Scopus-Indexed Q3 Medical Imaging / Computer Vision Journal  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Scope & Objective

This audit independently inspects all configuration files, execution scripts, training histories, checkpoint files, test metric logs, and summary tables from the Phase 2 benchmarking experiments to establish the ground-truth execution status of all eight planned experiments.

### Evaluated Experiment Design Matrix:
The Phase 2 experimental plan specified a $2 \times 4$ full-factorial matrix:
- **Architectures (2):** EfficientNet-B0 (CNN Baseline), Swin-Tiny (`swin_tiny_patch4_window7_224`, Vision Transformer)
- **Preprocessing Arms (4):** Arm 1 (Naive Direct Resize), Arm 2 (Aspect-Preserving Letterbox), Arm 3 (Contrast Harmonized CLAHE), Arm 4 (Robust Standardized Percentile Clip + CLAHE)

---

## 2. Forensic Inspection of Underlying Artifacts

1. **Configuration File ([`benchmark_config.json`](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/configs/benchmark_config.json)):**  
   The configuration specifies:
   - `epochs`: 5
   - `learning_rate`: 1e-4
   - `batch_size`: 32
   - `class_weights`: "balanced"
   - `checkpoint_metric`: "val_f1_macro"
   - Active quarantine flags: `external_test_isolation: true`, `forbid_external_test_tuning: true`.

2. **Execution Orchestrator ([`run_benchmarks.py`](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/scripts/run_benchmarks.py#L106-L108)):**  
   Code inspection reveals a critical hardcoded conditional:
   ```python
   # Line 106-107 in run_benchmarks.py:
   eval_arms = ["arm2", "arm4"] if not dry_run else ["arm2"]
   epochs = 3 if not dry_run else 1
   ```
   Furthermore, lines 119–127 subsample the internal partitions for benchmarking efficiency:
   - `train`: Stratified subsample of $N = 4,500$ (1,500 per class) out of 21,676 total training images.
   - `val`: Stratified subsample of $N = 1,200$ (400 per class) out of 4,672 total validation images.
   - `test`: Stratified subsample of $N = 1,200$ (400 per class) out of 4,828 total test images.

---

## 3. Ground-Truth Execution Status Matrix

| Exp Code | Architecture | Preprocessing Arm | Completed? | Epochs Executed | Best Val Epoch | Best Val Macro-F1 | Checkpoint Verified? | Test Acc (%) | Test Macro-F1 (%) | Status / Discrepancy Notes |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **E01** | EfficientNet-B0 | Arm 1 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |
| **E02** | EfficientNet-B0 | Arm 2 | **YES** | 1 / 1 | 1 | 0.7354 | **Valid (48.6 MB)** | 75.42% | 74.46% | Completed 1-epoch benchmark; matched report |
| **E03** | EfficientNet-B0 | Arm 3 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |
| **E04** | EfficientNet-B0 | Arm 4 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |
| **E05** | Swin-Tiny | Arm 1 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |
| **E06** | Swin-Tiny | Arm 2 | **YES** | 1 / 1 | 1 | 0.7094 | **Valid (330.5 MB)** | 71.17% | 70.91% | Completed 1-epoch benchmark; matched report |
| **E07** | Swin-Tiny | Arm 3 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |
| **E08** | Swin-Tiny | Arm 4 | **NO** | 0 / 5 | N/A | N/A | Missing | N/A | N/A | Omitted in initial pipeline execution |

*Ground-truth audit CSV:* [`experiment_execution_audit.csv`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/results/experiment_execution_audit.csv).

---

## 4. Key Audit Findings & Inconsistencies

1. **Only 2 of 8 Planned Experiments Actually Completed:**
   - Only **E02 (EfficientNet-B0 Arm 2)** and **E06 (Swin-Tiny Arm 2)** were trained, checkpointed, and evaluated.
   - Experiments E01, E03, E04, E05, E07, and E08 were never trained. In the Phase 2 summary report, Arm 4 was referenced conceptually based on the source-diagnostic probe, but no classification model was trained on Arms 1, 3, or 4.

2. **Epoch Budget Discrepancy:**
   - The config specified 5 epochs. The executed run completed exactly **1 epoch** per model (with training time of 103.4s for EfficientNet-B0 and 104.5s for Swin-Tiny).
   - Both checkpoints loaded cleanly, and their internal state dictionaries matched epoch 1.

3. **Subsampled Test Population:**
   - The reported test metrics (Accuracy = 75.42% for EfficientNet-B0, 71.17% for Swin-Tiny) were evaluated on a balanced subsample of $N = 1,200$ test images (400 per class), rather than the full $N = 4,828$ test manifest.
   - Random seed was preserved (`seed=42`), allowing exact computational reproducibility.

4. **Source Diagnostics vs Model Training:**
   - All 4 preprocessing arms (Arms 1–4) were evaluated under the **source-classification diagnostic pipeline** ($N=1,100$ balanced probe), but NOT for disease classification benchmarking.
