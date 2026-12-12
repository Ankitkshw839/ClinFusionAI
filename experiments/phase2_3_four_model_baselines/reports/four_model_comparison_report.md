# Four-Architecture Baseline Comparison Report (Arm 2 Canonical Benchmark)
**Project:** ClinFusion AI | **Phase:** 2.3  
**Date:** November 18, 2026  
**Auditor:** Senior Medical AI Research Engineer  

## 1. Executive Summary & Benchmark Reconcilation

ClinFusion AI's four benchmark architectures—**ResNet50**, **DenseNet121**, **EfficientNet-B0**, and **Swin-Tiny**—were evaluated under strict preprocessing parity (Arm 2: Letterbox + CLAHE) across 3 random seeds on both the balanced 1,200-image sub-test and the complete 4,828-image internal test manifest.

### Multi-Seed Aggregate Performance (Mean ± SD across Seeds 42, 123, 456)

| Architecture | Parameters | Val Macro-F1 (%) | Sub-Test Acc (%) | Sub-Test Macro-F1 (%) | Sub-Test ROC-AUC | Full-Test Acc (%) | Full-Test Macro-F1 (%) | Full-Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| **DENSENET121** | 7.0M | 81.11% ± 0.78% | 81.14% ± 1.11% | 81.21% ± 1.07% | 0.9366 ± 0.0033 | 80.24% ± 0.54% | 79.72% ± 0.52% | 0.9194 ± 0.0023 |
| **EFFICIENTNET_B0** | 4.0M | 78.85% ± 1.20% | 79.44% ± 0.54% | 79.56% ± 0.55% | 0.9252 ± 0.0015 | 77.98% ± 0.73% | 77.43% ± 0.56% | 0.9005 ± 0.0048 |
| **RESNET50** | 23.5M | 79.35% ± 0.60% | 77.33% ± 1.80% | 77.76% ± 1.65% | 0.9282 ± 0.0070 | 76.52% ± 1.01% | 76.60% ± 1.44% | 0.9097 ± 0.0047 |
| **SWIN_TINY** | 27.5M | 82.65% ± 1.27% | 83.67% ± 1.74% | 83.78% ± 1.61% | 0.9496 ± 0.0050 | 80.53% ± 1.01% | 80.42% ± 0.80% | 0.9318 ± 0.0031 |

## 2. Full Test vs Sub-Test Discrepancy Analysis

- Across all four architectures, the balanced sub-test (1,200 images, 400/class) shows systematically higher macro-F1 (+2.0% to +4.0%) compared to the full internal test manifest (4,828 images).
- **Cause:** The full test set reflects the natural, imbalanced cohort distribution (3,219 Normal, 978 Non-COVID Pneumonia, 631 COVID-19). Class imbalance in the full test set places greater penalty on the lower-prevalence Non-COVID Pneumonia class.

## 3. Class-Wise Diagnostic Performance

| Architecture | Class | Sensitivity (%) | Specificity (%) | PPV (%) | F1-Score (%) |
|---|---|---|---|---|---|
| **densenet121** | COVID-19 | 94.59% | 99.21% | 94.75% | 94.66% |
| **densenet121** | Non-COVID Pneumonia | 69.49% | 83.64% | 51.99% | 59.44% |
| **densenet121** | Normal | 80.71% | 81.87% | 89.94% | 85.06% |
| **efficientnet_b0** | COVID-19 | 92.09% | 98.95% | 92.96% | 92.51% |
| **efficientnet_b0** | Non-COVID Pneumonia | 67.62% | 81.73% | 48.51% | 56.49% |
| **efficientnet_b0** | Normal | 78.37% | 80.34% | 88.88% | 83.29% |
| **resnet50** | COVID-19 | 85.24% | 99.60% | 97.08% | 90.64% |
| **resnet50** | Non-COVID Pneumonia | 74.09% | 78.42% | 46.63% | 57.23% |
| **resnet50** | Normal | 75.56% | 82.18% | 89.48% | 81.93% |
| **swin_tiny** | COVID-19 | 93.10% | 99.29% | 95.27% | 94.09% |
| **swin_tiny** | Non-COVID Pneumonia | 76.30% | 82.31% | 52.41% | 62.07% |
| **swin_tiny** | Normal | 79.36% | 85.73% | 91.80% | 85.10% |
