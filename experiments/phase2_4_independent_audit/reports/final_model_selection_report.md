# Final Model Selection & Architecture-Freezing Report
**Project:** ClinFusion AI | **Phase:** 2.4 Independent Four-Architecture Audit  
**Date:** November 20, 2026  
**Auditor:** Senior Medical AI Methodology & Research Integrity Auditor  
**Artifact Directory:** [phase2_4_independent_audit](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit)

---

## 1. Verified Four-Architecture Benchmark Table

The following table synthesizes the audited, bitwise-reproduced metrics across all 12 experimental runs evaluated under Preprocessing Arm 2 on the complete 4,828 internal test images:

| Architecture | Parameters | Mean Validation Macro-F1 (%) | Validation F1 SD (%) | Mean Full-Test Macro-F1 (%) | Full-Test F1 SD (%) | Multi-Class Macro ROC-AUC | ROC-AUC SD | Generalization Gap (Val $\to$ Test) |
|---|---|---|---|---|---|---|---|---|
| **Swin-Tiny** | 27,521,661 | **82.65%** | ± 1.27% | **80.42%** | ± 0.80% | **0.9318** | ± 0.0031 | -2.23% |
| **DenseNet121** | 6,956,931 | 81.11% | ± 0.78% | 79.72% | **± 0.52%** | 0.9194 | ± 0.0023 | **-1.39%** |
| **EfficientNet-B0** | 4,011,391 | 78.85% | ± 1.20% | 77.43% | ± 0.56% | 0.9005 | ± 0.0048 | -1.42% |
| **ResNet50** | 23,514,179 | 79.35% | **± 0.60%** | 76.60% | ± 1.44% | 0.9097 | ± 0.0047 | -2.75% |

*CSV record saved at [final_verified_four_model_table.csv](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit/results/final_verified_four_model_table.csv).*

---

## 2. Multi-Criteria Trade-Off Analysis: Swin-Tiny vs DenseNet121

The evaluation highlights **Swin-Tiny** and **DenseNet121** as the two primary contenders. A holistic clinical AI decision cannot rely solely on a raw test metric difference of $0.70$ percentage points. The multi-dimensional trade-off is summarized below:

```
+------------------------------------+------------------------------------+
|             SWIN-TINY              |            DENSENET121             |
+------------------------------------+------------------------------------+
| Validation F1: 82.65% (+1.54%)     | Validation F1: 81.11%              |
| Full-Test F1: 80.42% (+0.70%)      | Full-Test F1: 79.72%               |
| Test SD: 0.80%                     | Test SD: 0.52% (Superior Stability)|
| Parameters: 27.5M (3.96x heavier)  | Parameters: 6.96M (Compact)        |
| Checkpoint Size: 105.1 MB          | Checkpoint Size: 27.1 MB           |
| Highest Non-COVID Pneumonia Sens.  | Highest COVID-19 Sensitivity       |
| (76.30% vs 69.49%)                 | (94.59% vs 93.10%)                 |
| Hierarchical Vision Transformer    | Dense Multi-Scale Feature Reuse    |
+------------------------------------+------------------------------------+
```

### Detailed Evaluation Dimensions:
1. **Validation-Governed Performance:**
   - Under the mandated decision protocol where model selection is governed strictly by internal validation performance, **Swin-Tiny** achieves the highest mean validation macro-F1 (**82.65%** vs 81.11% for DenseNet121).
   - The individual champion validation checkpoint across all experiments is **E08 (`swin_tiny_arm2_seed123`)** with a validation macro-F1 of **83.58%**.
2. **Statistical Significance & Seed Stability:**
   - As established in [statistical_methodology_audit.md](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit/reports/statistical_methodology_audit.md), the performance gap between Swin-Tiny and DenseNet121 is **not statistically significant** in 2 out of 3 seeds (Seed 42: $p=0.0720$; Seed 456: $p=0.1960$). In Seed 456, DenseNet121 actually outperformed Swin-Tiny (80.17% vs 79.51%).
   - DenseNet121 exhibits tighter multi-seed consistency on test F1 (SD = $0.52\%$ vs $0.80\%$ for Swin-Tiny).
3. **Clinical Diagnostic Safety Profiles:**
   - **DenseNet121** provides superior protection against missing COVID-19 cases: COVID sensitivity of **94.59%** (vs 93.10% for Swin-Tiny) and Cohen COVID sensitivity of **77.92%** (vs 73.75% for Swin-Tiny).
   - **Swin-Tiny** provides superior protection against misclassifying viral/bacterial pneumonia: Non-COVID Pneumonia sensitivity of **76.30%** (vs 69.49% for DenseNet121).
4. **Computational Footprint & Explainability Readiness:**
   - DenseNet121 requires only **6.96M parameters** (nearly $4\times$ smaller than Swin-Tiny's 27.52M).
   - DenseNet121's convolutional feature maps (`features.denseblock4`, shape $1024 \times 7 \times 7$) offer native, high-fidelity Grad-CAM explainability with zero patch-token interpolation artifacts.
   - However, Swin-Tiny's hierarchical shifted-window attention (`layers.3.blocks.1.norm2`) provides self-attention rollout and token saliency, bridging modern vision transformer explainability with clinical imaging.

---

## 3. Formal Model-Freezing Recommendation

### Decision Rule
The primary model must be selected according to:
1. Internal validation performance primacy ($\text{val\_macro\_f1}$).
2. Diagnostic sensitivity balance across COVID-19 and Non-COVID Pneumonia.
3. High explainability resolution for Phase 3.

### Freeze Verdict: Dual-Track Architecture Strategy
- **Primary Frozen Champion: Swin-Tiny (Checkpoint E08: `swin_tiny_arm2_seed123`)**
  - **Validation Macro-F1:** **83.58%** (Highest validation checkpoint under Arm 2).
  - **Full Internal Test Macro-F1:** **81.01%** (Highest full-test checkpoint).
  - **Full Internal Test ROC-AUC:** **0.9348**.
  - **Role:** Primary production classifier and flagship Vision Transformer for ClinFusion AI.
- **Reference Edge/Convolutional Baseline: DenseNet121 (Checkpoint DN121_S456: `densenet121_arm2_seed456`)**
  - **Validation Macro-F1:** **81.83%** (Highest DenseNet validation checkpoint).
  - **Full Internal Test Macro-F1:** **80.17%**.
  - **Full Internal Test COVID Sensitivity:** **95.25%**.
  - **Role:** Secondary, highly efficient convolutional anchor for comparative Grad-CAM and resource-constrained deployment.

---

## 4. Final Phase 2.4 Audit Status

# **AUDIT GATE DECISION: PASS**

### Justification Summary:
1. **Preprocessing Integrity:** Verified. All 12 checkpoints received 100% identical transformations in runtime execution. The Phase 2.3 narrative typo has been formally documented and corrected.
2. **Reproducibility:** 100.00% exact bitwise match (0 prediction mismatches across 57,936 inferences).
3. **Partition & Selection Integrity:** All checkpoints were chosen strictly by validation metrics. The quarantined external cohort remained untouched.
4. **Statistical Rigor:** Distinctions between fixed-test discordance, multi-seed variance, and sampling uncertainty have been established.

> [!IMPORTANT]
> In accordance with user instructions, execution **pauses here**. No Phase 3 steps will proceed automatically until user review and formal approval.
