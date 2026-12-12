# Training Execution & Checkpoint Integrity Report: ResNet50 & DenseNet121
**Project:** ClinFusion AI | **Phase:** 2.3  
**Date:** November 18, 2026  
**Auditor:** Senior Medical AI Research Engineer  

## 1. Experimental Training Matrix Execution

A 6-experiment controlled training matrix was executed under Preprocessing Arm 2 (Letterbox 224x224 + CLAHE + ImageNet normalization) across 3 independent random seeds (42, 123, 456).

| Run Code | Architecture | Seed | Epochs | Training Time (s) | Best Val Epoch | Best Val Macro-F1 (%) | Checkpoint Size (MB) | SHA-256 Checksum |
|---|---|---|---|---|---|---|---|---|
| **R50_S42** | resnet50 | 42 | 5 | 516.4 | 3 | 79.28% | 89.99 | `9972c199fb1f...` |
| **R50_S123** | resnet50 | 123 | 5 | 385.6 | 5 | 79.98% | 89.99 | `a2b77c5a1f64...` |
| **R50_S456** | resnet50 | 456 | 5 | 383.0 | 3 | 78.79% | 89.99 | `d2ec9a466b2d...` |
| **DN121_S42** | densenet121 | 42 | 5 | 395.4 | 3 | 80.28% | 27.08 | `b964319e0f4b...` |
| **DN121_S123** | densenet121 | 123 | 5 | 393.3 | 5 | 81.22% | 27.08 | `88e589a418da...` |
| **DN121_S456** | densenet121 | 456 | 5 | 540.7 | 3 | 81.83% | 27.08 | `56051862dfbc...` |

## 2. Checkpoint Selection & Validation Verification

- **Selection Rule:** Every model checkpoint was selected strictly based on maximum validation macro-F1 (`val_macro_f1`) without any access to the test partitions.
- **Stability:** All 6 runs completed 5 epochs deterministically without gradient explosion, NaN losses, or CUDA memory exceptions.
- **Loss Trajectories:** Convergence was smoothly achieved under Cosine Annealing learning rate schedule across both architectures.
