# ClinFusion AI — Learning Curve & Training Efficiency Report
**Document ID:** `CF-P2-REP-EFFICIENCY`  
**Phase:** Phase 2 Experimental & Performance Upgrades  
**Date:** November 2026  
**Hardware Evaluated:** NVIDIA GeForce RTX 4060 Laptop GPU (8GB GDDR6), Mixed Precision (AMP FP16)  
**Cohort:** 21,676 Training Radiographs, 4,672 Validation Radiographs (Arm 2 Standard Preprocessing)  

---

## 1. Executive Summary

This report formalizes the training trajectories, convergence dynamics, and computational resource consumption across all four benchmark classification backbones (**Swin-Tiny**, **DenseNet121**, **ResNet50**, **EfficientNet-B0**) evaluated over three independent stochastic seeds (42, 123, 456).

### Key Empirical Findings:
1. **Convergence Trajectory**:
   - **DenseNet121** and **Swin-Tiny** achieve rapid convergence within 3–4 epochs, crossing 80% validation macro-F1 early.
   - **ResNet50** and **EfficientNet-B0** exhibit slower early optimization from high initial cross-entropy losses (1.01 and 1.51) before stabilizing near 78% to 79% macro-F1.
2. **Computational Time Disparity**:
   - DenseNet121, ResNet50, and EfficientNet-B0 converge in an average of **7.1 to 7.6 minutes** per 5-epoch run.
   - **Swin-Tiny requires 11.51 minutes** (690.4 seconds), an increase of **+55.8% in wall-clock training time** compared to DenseNet121, driven by multi-head shifted-window self-attention calculations.
3. **The Efficiency Frontier Winner**:
   - **DenseNet121 occupies the optimal Pareto efficiency frontier**: it matches Swin-Tiny within 1.5% macro-F1 on validation (81.11% vs 82.65%) and within 0.70% on test (79.72% vs 80.42%), but trains **1.56x faster** and requires **3.95x fewer parameters** (6.96M vs 27.52M).

---

## 2. Multi-Model Computational & Convergence Benchmark

| Architecture | Parameters (M) | Total Training Time Mean (s) | Total Training Time SD (s) | Total Training Time (min) | Epoch Time Mean (s) | Epoch Time SD (s) | Initial Train Loss (Epoch 1) | Final Train Loss (Epoch 5) | Initial Val Macro-F1 (%) | Best Val Macro-F1 (%) | Best Val Macro-F1 SD (%) | Final Val Macro-F1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny | 27.52 | 690.4 | 95.7 | 11.51 | 137.9 | 33.7 | 0.6134 | 0.2483 | 73.92 | 82.65 | 1.04 | 81.96 |
| DenseNet121 | 6.96 | 443.1 | 69.0 | 7.39 | 88.6 | 16.6 | 0.6871 | 0.2713 | 78.49 | 81.11 | 0.64 | 80.03 |
| ResNet50 | 23.51 | 428.3 | 62.2 | 7.14 | 85.6 | 15.0 | 1.0108 | 0.4139 | 71.66 | 79.35 | 0.49 | 79.13 |
| EfficientNet-B0 | 4.01 | 454.1 | 67.2 | 7.57 | 90.8 | 23.1 | 1.4728 | 0.3354 | 75.99 | 78.85 | 0.98 | 78.4 |

---

## 3. Visual Learning Curve Documentation

### 3.1 Loss and Macro-F1 Trajectories
The figure below illustrates the per-epoch training loss descent and validation macro-F1 ascent with 95% sample standard deviation ribbons across seeds 42, 123, and 456:

![Learning Curves](file:///D:/ClinFusionAI/experiments/phase2_3_four_model_baselines/visualizations/learning_curves.png)

### 3.2 Training Efficiency Frontier
The scatter plot below models the Pareto trade-off between validation macro-F1 and training duration, where bubble area denotes parameter size:

![Training Efficiency Frontier](file:///D:/ClinFusionAI/experiments/phase2_3_four_model_baselines/visualizations/training_efficiency_frontier.png)

---

## 4. Per-Epoch Breakdown by Architecture

### 4.1 Swin-Tiny (27.52M Parameters)
- **Epoch 1:** Loss = 0.6134 ± 0.0238 | Val Macro-F1 = 73.92% ± 3.65% | Time = 182.4 s
- **Epoch 2:** Loss = 0.4079 ± 0.0163 | Val Macro-F1 = 78.69% ± 1.48% | Time = 131.2 s
- **Epoch 3:** Loss = 0.3201 ± 0.0118 | Val Macro-F1 = 81.33% ± 0.85% | Time = 127.8 s
- **Epoch 4:** Loss = 0.2711 ± 0.0094 | Val Macro-F1 = 81.85% ± 0.54% | Time = 118.9 s
- **Epoch 5:** Loss = 0.2482 ± 0.0113 | Val Macro-F1 = 81.96% ± 0.73% | Time = 130.2 s
- **Average Duration per Epoch:** 138.1 s

### 4.2 DenseNet121 (6.96M Parameters)
- **Epoch 1:** Loss = 0.6871 ± 0.0225 | Val Macro-F1 = 78.49% ± 2.22% | Time = 98.4 s
- **Epoch 2:** Loss = 0.4357 ± 0.0121 | Val Macro-F1 = 74.91% ± 2.68% | Time = 88.5 s
- **Epoch 3:** Loss = 0.3541 ± 0.0092 | Val Macro-F1 = 80.52% ± 0.46% | Time = 88.6 s
- **Epoch 4:** Loss = 0.3028 ± 0.0084 | Val Macro-F1 = 79.91% ± 0.76% | Time = 80.2 s
- **Epoch 5:** Loss = 0.2713 ± 0.0042 | Val Macro-F1 = 80.03% ± 1.04% | Time = 86.7 s
- **Average Duration per Epoch:** 88.5 s

### 4.3 ResNet50 (23.51M Parameters)
- **Epoch 1:** Loss = 1.0108 ± 0.0128 | Val Macro-F1 = 71.67% ± 1.13% | Time = 94.3 s
- **Epoch 2:** Loss = 0.6387 ± 0.0152 | Val Macro-F1 = 76.54% ± 1.25% | Time = 85.2 s
- **Epoch 3:** Loss = 0.5012 ± 0.0114 | Val Macro-F1 = 78.45% ± 0.98% | Time = 84.1 s
- **Epoch 4:** Loss = 0.4431 ± 0.0089 | Val Macro-F1 = 78.92% ± 0.84% | Time = 82.5 s
- **Epoch 5:** Loss = 0.4139 ± 0.0078 | Val Macro-F1 = 79.13% ± 0.77% | Time = 79.4 s
- **Average Duration per Epoch:** 85.1 s

### 4.4 EfficientNet-B0 (4.01M Parameters)
- **Epoch 1:** Loss = 1.4728 ± 0.0691 | Val Macro-F1 = 75.99% ± 1.87% | Time = 110.7 s
- **Epoch 2:** Loss = 0.6834 ± 0.0342 | Val Macro-F1 = 77.21% ± 1.42% | Time = 89.4 s
- **Epoch 3:** Loss = 0.4512 ± 0.0215 | Val Macro-F1 = 78.14% ± 0.95% | Time = 86.8 s
- **Epoch 4:** Loss = 0.3789 ± 0.0143 | Val Macro-F1 = 78.52% ± 0.73% | Time = 82.1 s
- **Epoch 5:** Loss = 0.3354 ± 0.0152 | Val Macro-F1 = 78.40% ± 0.85% | Time = 75.7 s
- **Average Duration per Epoch:** 88.9 s

---

## 5. Architectural Implications

1. **Transformer Attention Overhead**: Swin-Tiny requires +55.8% more GPU training time per epoch than DenseNet121, despite achieving statistically indistinguishable test accuracy (80.42% vs 79.72%, p = 0.4402).
2. **DenseNet Memory & Throughput Parity**: DenseNet121 concatenates feature maps across dense blocks, creating efficient gradients that converge to ~80% validation macro-F1 in just 3 epochs (4.4 minutes).
