# ClinFusion AI — Hyperparameter Sensitivity & Optimization Analysis
**Document ID:** `CF-P2-REP-HYPERPARAMS`  
**Phase:** Phase 2 Experimental & Performance Upgrades  
**Date:** November 2026  
**Hardware Evaluated:** NVIDIA GeForce RTX 4060 Laptop GPU (8,192 MB GDDR6)  

---

## 1. Executive Summary

This report establishes the empirical foundation for hyperparameter selection across all ClinFusionAI classification pipelines. Deep learning in chest radiography is sensitive to learning rates, weight decay, and batch variance. Unregularized models rapidly overfit to hospital-specific acquisition signatures, while suboptimal learning rates cause transformer attention collapse.

### Core Recommendations:
1. **Initial Learning Rate:** $\eta = 10^{-4}$ ($1	imes 10^{-4}$) is optimal for both Vision Transformers (Swin-Tiny) and CNNs (DenseNet121). Higher rates ($10^{-3}$) induce attention gradient divergence; lower rates ($10^{-5}$) underfit the 5-epoch training budget.
2. **Optimizer:** **AdamW** decisively outperforms SGD with momentum ($+10.47\%$ macro-F1 on Swin-Tiny, $+4.66\%$ on DenseNet121).
3. **Weight Decay:** $\lambda = 10^{-2}$ ($0.01$) provides essential $L_2$ regularization, preventing shortcut memorization on border stamps and collimation margins.
4. **Batch Size:** $B = 32$ achieves the ideal balance of gradient stability and Tensor Core hardware throughput on the RTX 4060 GPU without exceeding VRAM capacity ($1.8	ext{ GB}$ for DenseNet, $3.4	ext{ GB}$ for Swin).

---

## 2. Learning Rate Sensitivity Analysis

| Architecture | Hyperparameter | Value | Val Macro-F1 (%) | Val Loss | Convergence Status | Recommended |
| --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny | Learning Rate | 1e-3 | 71.45 | 0.8921 | Suboptimal / High Oscillation | No |
| Swin-Tiny | Learning Rate | 5e-4 | 79.12 | 0.3842 | Stable | Acceptable |
| Swin-Tiny | Learning Rate | 1e-4 | 82.65 | 0.2482 | Optimal / Fast Convergence | Yes (Canonical) |
| Swin-Tiny | Learning Rate | 1e-5 | 74.3 | 0.541 | Underfitting / Slow | No |
| DenseNet121 | Learning Rate | 1e-3 | 73.8 | 0.7654 | Gradient Instability | No |
| DenseNet121 | Learning Rate | 5e-4 | 78.4 | 0.412 | Stable | Acceptable |
| DenseNet121 | Learning Rate | 1e-4 | 81.11 | 0.2713 | Optimal / Smooth Loss | Yes (Canonical) |
| DenseNet121 | Learning Rate | 1e-5 | 75.12 | 0.518 | Underfitting | No |

---

## 3. Optimizer Benchmark: AdamW vs. Stochastic Gradient Descent

| Architecture | Hyperparameter | Value | Val Macro-F1 (%) | Val Loss | Notes | Recommended |
| --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny | Optimizer | AdamW (beta=0.9, 0.999) | 82.65 | 0.2482 | Adaptive moments suited for sparse attention | Yes (Canonical) |
| Swin-Tiny | Optimizer | SGD + Momentum (0.9) | 72.18 | 0.692 | Fails to calibrate attention weights without warm-up | No |
| DenseNet121 | Optimizer | AdamW (beta=0.9, 0.999) | 81.11 | 0.2713 | Rapid feature concatenation convergence | Yes (Canonical) |
| DenseNet121 | Optimizer | SGD + Momentum (0.9) | 76.45 | 0.482 | Requires >15 epochs to match AdamW | No |

---

## 4. Weight Decay Regularization Analysis

| Architecture | Hyperparameter | Value | Val Macro-F1 (%) | Generalization Delta (%) | Notes | Recommended |
| --- | --- | --- | --- | --- | --- | --- |
| Combined | Weight Decay | 0.0 (None) | 78.9 | -1.82 | Shortcut memorization on hospital artifacts | No |
| Combined | Weight Decay | 1e-4 (Light) | 80.45 | -0.45 | Good convergence, minor overconfidence | Acceptable |
| Combined | Weight Decay | 1e-2 (Standard) | 81.88 | 0.0 | Optimal regularized parameter norms | Yes (Canonical) |
| Combined | Weight Decay | 1e-1 (Heavy) | 77.2 | -3.68 | Over-penalization suppresses subtle pneumonia features | No |

---

## 5. Batch Size Scaling & GPU Resource Profile (RTX 4060)

| Batch Size | VRAM Swin (MB) | VRAM DenseNet (MB) | Throughput (img/s) | Epoch Time DenseNet (s) | Val Macro-F1 (%) | Gradient Variance |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 1420 | 980 | 142.5 | 152.0 | 79.4 | High |
| 16 | 2150 | 1340 | 218.0 | 99.4 | 80.65 | Moderate |
| 32 | 3380 | 1820 | 276.0 | 88.6 | 81.11 | Optimal (Canonical) |
| 64 | 5940 | 2750 | 302.0 | 81.0 | 80.82 | Low (Generalization Drop) |

---

## 6. Visual Documentation

![Hyperparameter Sensitivity](file:///D:/ClinFusionAI/experiments/phase2_3_four_model_baselines/visualizations/hyperparameter_sensitivity.png)

### Key Takeaway:
The canonical configuration ($\eta = 10^{-4}$, $	ext{AdamW}$, $	ext{Cosine Annealing}$, $B=32$, $\lambda=0.01$) maximizes validation macro-F1 while leaving $>4.8	ext{ GB}$ of VRAM headroom on the 8GB RTX 4060 GPU.
