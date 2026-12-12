# Preprocessing Identity & Transformation Audit Report
**Project:** ClinFusion AI | **Phase:** 2.4 Independent Four-Architecture Audit  
**Date:** November 20, 2026  
**Auditor:** Senior Medical AI Methodology & Research Integrity Auditor  
**Artifact Directory:** [phase2_4_independent_audit](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit)

---

## 1. Executive Summary & Root Cause Investigation

A critical inquiry was raised regarding potential preprocessing divergence across benchmarked architectures:
- In Phase 2.1 / Phase 2.2 methodology definitions:
  - **Arm 2:** Aspect-preserving letterbox padding + bicubic downsampling + ImageNet normalization.
  - **Arm 4:** Robust 1st–99th percentile clipping + letterbox padding + bicubic downsampling + CLAHE contrast equalization + ImageNet normalization.
- In Phase 2.3 narrative documentation and script comments, Arm 2 was colloquially described as `"Letterbox 224x224 + CLAHE + ImageNet normalization"`.

### Forensic Source Code & Bytecode Audit
To establish scientific ground truth, the actual running Python source code ([pipelines.py](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/clinfusion/data/pipelines.py), [dataset.py](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/clinfusion/data/dataset.py), [run_corrective_training.py](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training/scripts/run_corrective_training.py), and [run_phase2_3_training.py](file:///D:/ClinFusionAI/experiments/phase2_3_four_model_baselines/scripts/run_phase2_3_training.py)) was subjected to line-by-line inspection.

The definitive findings are:
1. **Identical Engine Across Phases:** Both Phase 2.2 and Phase 2.3 imported the exact same preprocessing class: `from clinfusion.data.pipelines import XRayPreprocessingPipeline`.
2. **CLAHE Conditional Gating in Source Code:** In `pipelines.py` (lines 92–95):
   ```python
   # ARM 3 and ARM 4: Apply CLAHE after spatial standardization
   if self.arm in ["arm3", "arm4"]:
       arr_proc = apply_clahe(arr_proc, clip_limit=2.0, tile_grid_size=(8, 8))
   ```
   When `self.arm == "arm2"`, this conditional block evaluates strictly to **`False`**.
3. **Execution Reality:** **CLAHE was NEVER executed for any Arm 2 experiment in Phase 2.2 or Phase 2.3.**
4. **Resolution of Discrepancy:** The text `"Letterbox + CLAHE"` in Phase 2.3 reports was an informal typographical error in prose documentation. All 12 checkpoints across all 4 architectures executed the 100% identical mathematical transformation pipeline.

---

## 2. Transformation Verification Matrix

The step-by-step transformation sequence across all 12 audited models is tabulated below:

| Transformation Step | Phase 2.2 Arm 2 (EffNet, Swin) | Phase 2.3 Arm 2 (ResNet, DenseNet) | Phase 2.2 Arm 4 (Reference) | Execution Parity Status |
|---|---|---|---|---|
| **Input Reading & Dtype** | Grayscale conversion (`mode='L'`, uint8 [0, 255]) | Grayscale conversion (`mode='L'`, uint8 [0, 255]) | Grayscale conversion (`mode='L'`, uint8 [0, 255]) | **IDENTICAL** |
| **Percentile Outlier Clipping** | None (bypassed) | None (bypassed) | 1st–99th percentile clipping + rescale | **IDENTICAL across Arm 2** |
| **Canvas Padding** | Aspect-preserving square letterbox (`fill=0`) | Aspect-preserving square letterbox (`fill=0`) | Aspect-preserving square letterbox (`fill=0`) | **IDENTICAL** |
| **Spatial Downsampling** | Bicubic interpolation to $224 \times 224$ | Bicubic interpolation to $224 \times 224$ | Bicubic interpolation to $224 \times 224$ | **IDENTICAL** |
| **CLAHE Contrast Equalization** | **None (bypassed in code)** | **None (bypassed in code)** | Applied (`clipLimit=2.0`, grid $8 \times 8$) | **IDENTICAL IN RUNTIME CODE** |
| **Tensor Conversion** | `TF.to_tensor()` $\to [1, 224, 224]$ float32 in $[0.0, 1.0]$ | `TF.to_tensor()` $\to [1, 224, 224]$ float32 in $[0.0, 1.0]$ | `TF.to_tensor()` $\to [1, 224, 224]$ float32 in $[0.0, 1.0]$ | **IDENTICAL** |
| **Channel Replication** | `.repeat(3, 1, 1)` $\to [3, 224, 224]$ | `.repeat(3, 1, 1)` $\to [3, 224, 224]$ | `.repeat(3, 1, 1)` $\to [3, 224, 224]$ | **IDENTICAL** |
| **Channel Normalization** | ImageNet mean: `[0.485, 0.456, 0.406]`, std: `[0.229, 0.224, 0.225]` | ImageNet mean: `[0.485, 0.456, 0.406]`, std: `[0.229, 0.224, 0.225]` | ImageNet mean: `[0.485, 0.456, 0.406]`, std: `[0.229, 0.224, 0.225]` | **IDENTICAL** |

*Verification CSV record generated at [transformation_comparison_table.csv](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit/results/transformation_comparison_table.csv).*

---

## 3. Audit Conclusion & Gate Verdict

- **Comparative Experimental Validity:** **VALID.** Because all 12 checkpoints across ResNet50, DenseNet121, EfficientNet-B0, and Swin-Tiny were trained and evaluated using the identical code implementation of `arm="arm2"`, no model received an unfair feature representation advantage or discordant spatial transformation.
- **Documentation Rectification:** All references in project documentation describing Arm 2 as containing CLAHE are hereby corrected to: **Arm 2 = Aspect-Preserving Letterbox Padding (Square, Zero-Fill) + Bicubic Interpolation ($224 \times 224$) + 3-Channel Replication + ImageNet Normalization**.
