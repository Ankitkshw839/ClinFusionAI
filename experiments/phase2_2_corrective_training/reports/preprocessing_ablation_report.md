# Phase 2.2 — Preprocessing Ablation Report: Arm 2 vs Arm 4

**Author:** Medical Imaging ML Research Engineer & Experimental Reproducibility Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 18, 2026  
**Artifact Directory:** [`experiments/phase2_2_corrective_training/`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training)

---

## 1. Objective of the Ablation

A core goal of Phase 2.2 was to determine whether **Arm 4** (Dynamic 1st–99th percentile clipping + CLAHE + Letterbox padding) provides measurable diagnostic improvements over **Arm 2** (Pure Aspect-Preserving Letterbox padding), or whether the additional non-linear contrast adjustments introduce confounding distortions.

---

## 2. Statistical Comparison Across Seeds

| Comparison Metric | EfficientNet-B0 Arm 2 | EfficientNet-B0 Arm 4 | $\Delta$ (Arm 4 - Arm 2) | Swin-Tiny Arm 2 | Swin-Tiny Arm 4 | $\Delta$ (Arm 4 - Arm 2) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Validation Macro-F1** | 78.85% $\pm 1.20\%$ | 78.52% $\pm 0.62\%$ | **-0.33%** | 82.65% $\pm 1.27\%$ | 82.70% $\pm 1.78\%$ | **+0.05%** |
| **Sub-Test Accuracy** | 79.44% $\pm 0.54\%$ | 78.64% $\pm 0.76\%$ | **-0.80%** | 83.67% $\pm 1.74\%$ | 83.61% $\pm 0.29\%$ | **-0.06%** |
| **Sub-Test Macro-F1** | 79.56% $\pm 0.55\%$ | 78.89% $\pm 0.68\%$ | **-0.67%** | 83.78% $\pm 1.61\%$ | 83.64% $\pm 0.30\%$ | **-0.14%** |
| **Full-Test Accuracy** | 77.98% $\pm 0.73\%$ | 76.87% $\pm 1.02\%$ | **-1.11%** | 80.53% $\pm 1.01\%$ | 80.44% $\pm 1.09\%$ | **-0.09%** |
| **Full-Test Macro-F1** | 77.43% $\pm 0.56\%$ | 76.60% $\pm 0.75\%$ | **-0.83%** | 80.42% $\pm 0.80\%$ | 80.07% $\pm 0.61\%$ | **-0.35%** |
| **Full-Test ROC-AUC** | 0.9005 $\pm 0.0048$ | 0.8982 $\pm 0.0029$ | **-0.0023** | 0.9318 $\pm 0.0031$ | 0.9299 $\pm 0.0010$ | **-0.0019** |

---

## 3. Cross-Source Generalization Evaluation

Extracted from [`per_source_metrics.csv`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training/results/per_source_metrics.csv):

| Source Dataset | Test Samples | EffNet-B0 Arm 2 Acc | EffNet-B0 Arm 4 Acc | Swin-Tiny Arm 2 Acc | Swin-Tiny Arm 4 Acc | Source Benefit of Arm 4? |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **RSNA** | 4,162 | **76.30%** $\pm 0.96\%$ | 75.32% $\pm 1.01\%$ | **79.02%** $\pm 1.04\%$ | 78.74% $\pm 1.48\%$ | No ($\approx -0.3\%$ to $-1.0\%$) |
| **COVID-19 Radiography** | 535 | **96.88%** $\pm 0.78\%$ | 95.20% $\pm 0.39\%$ | 96.20% $\pm 3.74\%$ | **97.45%** $\pm 1.63\%$ | Slight (+1.25% in Swin) |
| **Cohen et al.** | 118 | **52.82%** $\pm 1.76\%$ | 50.28% $\pm 4.27\%$ | 62.43% $\pm 3.53\%$ | **63.28%** $\pm 1.29\%$ | Slight (+0.85% in Swin) |
| **Hawking32/Sethy** | 13 | **64.10%** $\pm 11.75\%$ | 61.54% $\pm 13.32\%$ | **84.62%** $\pm 7.69\%$ | 82.05% $\pm 4.44\%$ | No ($-2.5\%$ in Swin) |

*Visualization:* [`per_source_performance.png`](file:///D:/ClinFusionAI/experiments/phase2_2_corrective_training/visualizations/per_source_performance.png).

---

## 4. Auditor Conclusion on Preprocessing

> [!IMPORTANT]
> **Ablation Finding: Arm 4 Fails to Justify Additional Complexity**  
> 1. On primary validation Macro-F1, Arm 4 offers no statistically significant advantage over Arm 2 ($+0.05\%$ on Swin, $-0.33\%$ on EfficientNet).
> 2. On the full internal test set, Arm 4 causes a slight performance reduction across both architectures ($-0.83\%$ Macro-F1 on EfficientNet, $-0.35\%$ Macro-F1 on Swin).
> 3. CLAHE amplifies high-frequency noise and local edge gradients in native DICOMs (RSNA), which offsets the marginal benefits on low-contrast web images.
> 
> **Scientific Recommendation:** In accordance with the pre-specified protocol rules (*"If Arm 4 does not improve validation or cross-source performance, retain Arm 2"*), **Arm 2 (Aspect-Preserving Letterbox) must be retained as the canonical preprocessing pipeline.**
