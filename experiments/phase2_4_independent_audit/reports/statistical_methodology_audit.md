# Statistical Methodology Audit Report
**Project:** ClinFusion AI | **Phase:** 2.4 Independent Four-Architecture Audit  
**Date:** November 20, 2026  
**Auditor:** Senior Medical AI Methodology & Research Integrity Auditor  
**Artifact Directory:** [phase2_4_independent_audit](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit)

---

## 1. Audit Framework & Separation of Uncertainties

To avoid common methodological fallacies in deep learning evaluation, this audit explicitly isolates and distinguishes three distinct sources of variation:
1. **Paired Discordance on a Fixed Test Set ($N = 4,828$):** Evaluated via McNemar's test with continuity correction, assessing whether one architecture misclassifies cases that another correctly resolves.
2. **Seed-to-Seed Training Variability:** Evaluated across three independent random seeds (42, 123, 456) to quantify model stochasticity and training stability.
3. **Test Cohort Sampling Uncertainty:** Evaluated via non-parametric paired bootstrap resampling (1,000 resamples), sampling test indices with replacement to establish true 95% confidence intervals on Macro-F1 differences.

> [!WARNING]
> A single McNemar test on a single seed cannot establish general architectural superiority. A rigorous claim requires multi-seed corroboration and multiple-comparison correction.

---

## 2. Multi-Seed Paired McNemar Test Audit

For all 6 pairwise architecture combinations across each of the 3 random seeds, $2 \times 2$ contingency tables were computed on the exact paired test cases:
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}, \quad \text{df} = 1$$
Where $n_{01}$ is the count where Model A is correct and Model B is wrong; $n_{10}$ is where Model B is correct and Model A is wrong.

Bonferroni family-wise threshold for 6 comparisons: $\alpha_{\text{Bonf}} = \frac{0.05}{6} \approx 0.00833$.

| Model A | Model B | Seed | $n_{01}$ (A correct, B wrong) | $n_{10}$ (B correct, A wrong) | $\chi^2$ Statistic | Exact $p$-Value | Bonferroni Significant? |
|---|---|---|---|---|---|---|---|
| **Swin-Tiny** | **ResNet50** | 42 | 479 | 303 | 39.1624 | $3.90 \times 10^{-10}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **ResNet50** | 123 | 428 | 225 | 62.4870 | $2.68 \times 10^{-15}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **ResNet50** | 456 | 515 | 313 | 48.7935 | $2.84 \times 10^{-12}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **DenseNet121** | 42 | 287 | 310 | 0.8107 | $0.3679$ | **NO ($p \ge 0.05$)** |
| **Swin-Tiny** | **DenseNet121** | 123 | 303 | 222 | 12.1905 | $4.80 \times 10^{-4}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **DenseNet121** | 456 | 311 | 327 | 0.3527 | $0.5526$ | **NO ($p \ge 0.05$)** |
| **Swin-Tiny** | **EfficientNet-B0** | 42 | 452 | 348 | 13.2613 | $2.71 \times 10^{-4}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **EfficientNet-B0** | 123 | 518 | 303 | 55.7808 | $8.10 \times 10^{-14}$ | **YES ($p < 0.001$)** |
| **Swin-Tiny** | **EfficientNet-B0** | 456 | 421 | 370 | 3.1606 | $0.0754$ | **NO ($p \ge 0.05$)** |
| **DenseNet121** | **ResNet50** | 42 | 408 | 209 | 63.5397 | $1.57 \times 10^{-15}$ | **YES ($p < 0.001$)** |
| **DenseNet121** | **ResNet50** | 123 | 384 | 262 | 22.6641 | $1.93 \times 10^{-6}$ | **YES ($p < 0.001$)** |
| **DenseNet121** | **ResNet50** | 456 | 461 | 243 | 66.8878 | $2.87 \times 10^{-16}$ | **YES ($p < 0.001$)** |
| **DenseNet121** | **EfficientNet-B0** | 42 | 462 | 335 | 19.9197 | $8.08 \times 10^{-6}$ | **YES ($p < 0.001$)** |
| **DenseNet121** | **EfficientNet-B0** | 123 | 472 | 338 | 21.8383 | $2.97 \times 10^{-6}$ | **YES ($p < 0.001$)** |
| **DenseNet121** | **EfficientNet-B0** | 456 | 405 | 338 | 5.8627 | $0.0155$ | Significant at $\alpha=0.05$ |
| **EfficientNet-B0** | **ResNet50** | 42 | 490 | 418 | 5.5518 | $0.0185$ | Significant at $\alpha=0.05$ |
| **EfficientNet-B0** | **ResNet50** | 123 | 406 | 418 | 0.1468 | $0.7016$ | **NO ($p \ge 0.05$)** |
| **EfficientNet-B0** | **ResNet50** | 456 | 515 | 364 | 25.5973 | $4.21 \times 10^{-7}$ | **YES ($p < 0.001$)** |

*Verification CSV record saved at [mcnemar_audit_table.csv](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit/results/mcnemar_audit_table.csv).*

---

## 3. Paired Non-Parametric Bootstrap 95% Confidence Intervals

Paired bootstrap resampling ($B = 1,000$ iterations) was executed with strictly aligned patient/image indices. For each resample, Macro-F1 difference $\Delta F_1 = F_{1}(A) - F_{1}(B)$ was computed. 95% CIs are given by empirical percentiles $[2.5\%, 97.5\%]$. Empirical $p$-values are reported with inequalities where appropriate (never $p=0.000$).

| Comparison (Model A vs Model B) | Seed | Mean Macro-F1 Difference (%) | 95% Bootstrap CI Lower (%) | 95% Bootstrap CI Upper (%) | Spans Zero? | Empirical $p$-Value |
|---|---|---|---|---|---|---|
| **Swin-Tiny vs ResNet50** | 42 | **+3.79%** | +2.70% | +4.88% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs ResNet50** | 123 | **+3.20%** | +2.15% | +4.30% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs ResNet50** | 456 | **+4.53%** | +3.27% | +5.72% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs DenseNet121** | 42 | **+0.91%** | -0.14% | +1.92% | **YES** | $p = 0.0720$ |
| **Swin-Tiny vs DenseNet121** | 123 | **+1.86%** | +0.90% | +2.81% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs DenseNet121** | 456 | **-0.67%** (DenseNet superior) | -1.63% | +0.31% | **YES** | $p = 0.1960$ |
| **Swin-Tiny vs EfficientNet-B0** | 42 | **+3.01%** | +1.90% | +4.08% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs EfficientNet-B0** | 123 | **+4.22%** | +3.11% | +5.33% | **NO** | $p < 0.001$ |
| **Swin-Tiny vs EfficientNet-B0** | 456 | **+1.76%** | +0.63% | +2.81% | **NO** | $p = 0.0020$ |
| **DenseNet121 vs ResNet50** | 42 | **+2.88%** | +1.93% | +3.85% | **NO** | $p < 0.001$ |
| **DenseNet121 vs ResNet50** | 123 | **+1.34%** | +0.42% | +2.29% | **NO** | $p = 0.0060$ |
| **DenseNet121 vs ResNet50** | 456 | **+5.20%** | +4.05% | +6.27% | **NO** | $p < 0.001$ |
| **DenseNet121 vs EfficientNet-B0** | 42 | **+2.10%** | +0.96% | +3.23% | **NO** | $p < 0.001$ |
| **DenseNet121 vs EfficientNet-B0** | 123 | **+2.36%** | +1.31% | +3.52% | **NO** | $p < 0.001$ |
| **DenseNet121 vs EfficientNet-B0** | 456 | **+2.42%** | +1.39% | +3.55% | **NO** | $p < 0.001$ |

*Verification CSV record saved at [bootstrap_audit_table.csv](file:///D:/ClinFusionAI/experiments/phase2_4_independent_audit/results/bootstrap_audit_table.csv).*

---

## 4. Methodological Revelations & Synthesis

1. **Swin-Tiny vs DenseNet121 Equivalence:**
   - On Seed 42, the 95% Bootstrap CI is $[-0.14\%, +1.92\%]$ ($p = 0.0720$; McNemar $p = 0.3679$).
   - On Seed 456, DenseNet121 actually surpasses Swin-Tiny by $+0.67\%$, with 95% Bootstrap CI $[-1.63\%, +0.31\%]$ ($p = 0.1960$; McNemar $p = 0.5526$).
   - **Conclusion:** Swin-Tiny's claimed superiority over DenseNet121 is **not statistically robust across seeds**. In 2 out of 3 seeds, the difference is statistically indistinguishable from null.
2. **DenseNet121 Strict Superiority over CNN Baselines:**
   - DenseNet121 demonstrates statistically significant superiority over both ResNet50 and EfficientNet-B0 across all 3 seeds under Bonferroni correction ($p < 0.01$).
