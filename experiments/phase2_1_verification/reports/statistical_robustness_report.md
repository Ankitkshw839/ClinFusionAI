# Phase 2.1 — Task H: Statistical Robustness, Paired Bootstrap & Reproducibility Report

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Objective

To provide rigorous, publishable statistical significance testing and uncertainty quantification for the internal model comparison between **EfficientNet-B0 (Arm 2)** and **Swin-Tiny (Arm 2)** on the verified test partition ($N=1,200$).

---

## 2. Statistical Methodology

1. **Non-Parametric Paired Bootstrap (1,000 Iterations):**
   - Both models were evaluated on the exact same test instances.
   - For each bootstrap replicate $b \in \{1, \dots, 1000\}$, $N=1,200$ test cases were sampled with replacement.
   - Overall accuracy, macro-F1, and the paired differences ($\Delta_{\text{Acc}} = \text{Acc}_{\text{Eff}} - \text{Acc}_{\text{Swin}}$ and $\Delta_{\text{F1}} = \text{F1}_{\text{Eff}} - \text{F1}_{\text{Swin}}$) were computed.
   - Two-sided empirical 95% confidence intervals were obtained using the 2.5th and 97.5th percentiles.

2. **McNemar's Paired Discordance Test (With Continuity Correction):**
   - Evaluated the contingency table of paired prediction outcomes:
     - $b$: EfficientNet-B0 correct, Swin-Tiny incorrect ($b = 147$)
     - $c$: EfficientNet-B0 incorrect, Swin-Tiny correct ($c = 96$)
   - Test Statistic:
     $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|147 - 96| - 1)^2}{147 + 96} = \frac{50^2}{243} = 10.2881$$
   - Degrees of freedom: $df = 1$.

---

## 3. Statistical Test Results

| Performance Dimension | Model / Comparison | Point Estimate | Bootstrap 95% CI Lower | Bootstrap 95% CI Upper | Statistical Significance |
|---|---|:---:|:---:|:---:|:---:|
| **Test Accuracy** | **EfficientNet-B0** | **75.42%** | **72.92%** | **77.92%** | $p < 0.05$ |
| | **Swin-Tiny** | **71.17%** | **68.50%** | **73.75%** | $p < 0.05$ |
| **Test Macro-F1** | **EfficientNet-B0** | **74.46%** | **71.85%** | **76.89%** | $p < 0.05$ |
| | **Swin-Tiny** | **70.91%** | **68.32%** | **73.44%** | $p < 0.05$ |
| **Paired Accuracy Difference** | **EffNet - Swin** | **+4.25%** | **+1.83%** | **+6.75%** | **Statistically Significant** |
| **Paired Macro-F1 Difference** | **EffNet - Swin** | **+3.55%** | **+1.07%** | **+6.14%** | **Statistically Significant** |
| **McNemar Paired Test** | Discordance ($147$ vs $96$) | $\chi^2 = 10.2881$ | — | — | **$p = 1.339 \times 10^{-3}$ ($p < 0.01$)** |

*Numerical artifact:* [`statistical_robustness_summary.json`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/results/statistical_robustness_summary.json); *Visualization:* [`model_comparison.png`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/visualizations/model_comparison.png).

---

## 4. Auditor Analysis: Statistical vs Practical Significance

1. **Rejection of the Null Hypothesis:**  
   Because the 95% confidence interval for the paired difference in accuracy ($[+1.83\%, +6.75\%]$) and macro-F1 ($[+1.07\%, +6.14\%]$) strictly excludes zero, and McNemar's test yields $p = 0.00134$, the superiority of EfficientNet-B0 over Swin-Tiny on this specific test sample is **statistically significant at the 1-epoch stage**.

2. **Crucial Scientific Caveat on Random Seeds & Epoch Budget:**
   > [!WARNING]
   > **Seed and Epoch Confounding:**  
   > This statistical significance applies strictly to a **single training run of 1 epoch with seed 42**.  
   > It does NOT establish that EfficientNet-B0 is inherently superior across random weight initializations, data sampling seeds, or fully converged training schedules (e.g., 5–10 epochs).  
   > Transformers typically exhibit slower early learning curves than CNNs. Therefore, claiming that CNNs outperform Transformers in chest radiograph diagnosis would be scientifically premature without multi-seed, fully-converged training.
