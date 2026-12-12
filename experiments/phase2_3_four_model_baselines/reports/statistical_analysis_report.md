# Statistical Significance Analysis: Four-Architecture Benchmark
**Project:** ClinFusion AI | **Phase:** 2.3  
**Date:** November 18, 2026  
**Auditor:** Senior Medical AI Research Engineer  

## 1. Paired McNemar Tests (Full Test Manifest: 4,828 Images)

McNemar's test evaluates paired discordance in classification correctness between architectures.

| Model A | Model B | n (A correct, B wrong) | n (B correct, A wrong) | Chi-Square (df=1) | p-value | Significance (α = 0.05) |
|---|---|---|---|---|---|---|
| **swin_tiny** | **resnet50** | 479 | 303 | 39.16 | 3.8998e-10 | Statistically Significant (p < 0.05) |
| **swin_tiny** | **densenet121** | 287 | 310 | 0.81 | 0.3679 | Not Significant (p >= 0.05) |
| **swin_tiny** | **efficientnet_b0** | 452 | 348 | 13.26 | 2.7095e-04 | Statistically Significant (p < 0.05) |
| **resnet50** | **densenet121** | 209 | 408 | 63.54 | 1.5717e-15 | Statistically Significant (p < 0.05) |
| **resnet50** | **efficientnet_b0** | 418 | 490 | 5.55 | 0.0185 | Statistically Significant (p < 0.05) |
| **densenet121** | **efficientnet_b0** | 462 | 335 | 19.92 | 8.0764e-06 | Statistically Significant (p < 0.05) |

## 2. Non-Parametric Bootstrap 95% Confidence Intervals (1,000 Resamples)

| Comparison (Model A vs Model B) | Mean Macro-F1 Difference (%) | 95% Bootstrap CI Lower (%) | 95% Bootstrap CI Upper (%) | Empirical p-value |
|---|---|---|---|---|
| **swin_tiny vs resnet50** | +3.79% | +2.70% | +4.88% | 0.0000 |
| **swin_tiny vs densenet121** | +0.91% | -0.14% | +1.92% | 0.0720 |
| **swin_tiny vs efficientnet_b0** | +3.01% | +1.90% | +4.08% | 0.0000 |
| **resnet50 vs densenet121** | -2.88% | -3.85% | -1.93% | 0.0000 |
| **resnet50 vs efficientnet_b0** | -0.78% | -1.91% | +0.44% | 0.2040 |
| **densenet121 vs efficientnet_b0** | +2.10% | +0.96% | +3.23% | 0.0000 |
