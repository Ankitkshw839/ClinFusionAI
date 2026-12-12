# Phase 3.1 Corrective Audit: Paired Statistical Methodology & Significance Re-Audit
**Document ID:** `CF-P3.1-AUD-04`  
**Audit Phase:** Phase 3.1 — Independent Corrective Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor  
**Primary Focus:** McNemar Contingency Verification, Bootstrap Paired Differences, and Reconciling Discordant Significance Conclusions  
**Artifact Link:** [statistical_recomputed_results.csv](file:///D:/ClinFusionAI/experiments/phase3_1_corrective_audit/statistical_recomputed_results.csv)

---

## 1. Executive Summary

This audit recomputed and verified the paired statistical tests comparing the primary Vision Transformer (**Swin-Tiny**, `swin_tiny_arm2_seed123`) against the reference CNN (**DenseNet121**, `densenet121_arm2_seed456`) across the exact same 4,828 internal test images.

### Key Audit Conclusions
1. **McNemar Test Verified**: The contingency table is verified ($n_{01} = 307$ vs. $n_{10} = 226$, net difference $+81$ correct images). With Edwards' continuity correction, $\chi^2 = 12.0075$ and exact $\mathbf{p = 5.29868 \times 10^{-4}}$ ($p < 0.001$). Overall sample-level accuracy is **statistically significantly superior** for Swin-Tiny.
2. **Bootstrap Macro-F1 95% Confidence Interval Includes Zero**: 2,000 paired bootstrap resamples (seed 42, patient-image resampling unit) yielded a mean Macro-F1 advantage of $\mathbf{+0.84\%}$ for Swin-Tiny with a 95% bootstrap confidence interval of **$[-0.10\%, +1.79\%]$** (empirical two-tailed $p = 0.0810$).
3. **Mandatory Statistical Correction**: Because the 95% bootstrap confidence interval spans zero, **the difference in Macro-F1 is NOT statistically significant at the standard $\alpha = 0.05$ threshold.** Any previous claim that the Macro-F1 lead is statistically significant is incorrect and hereby officially corrected.

---

## 2. Recomputed McNemar Contingency Table ($N = 4,828$)

Paired classification outcomes across all 4,828 internal test radiographs are partitioned below:

| | DenseNet121 Correct | DenseNet121 Incorrect | Marginal Totals |
|:---|:---:|:---:|:---:|
| **Swin-Tiny Correct** | $n_{00} = 3,633$ | **$n_{01} = 307$** (Swin Wins) | 3,940 (81.61% accuracy) |
| **Swin-Tiny Incorrect** | **$n_{10} = 226$** (DN Wins) | $n_{11} = 662$ (Both Fail) | 888 (18.39% error rate) |
| **Marginal Totals** | 3,859 (79.93% accuracy) | 969 (20.07% error rate) | **4,828 (100.0%)** |

### Mathematical Verification of McNemar Statistic
Using Edwards' continuity correction to account for discrete binomial discordance:
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}} = \frac{(|307 - 226| - 1)^2}{307 + 226} = \frac{(81 - 1)^2}{533} = \frac{6400}{533} = \mathbf{12.00750}$$

Degrees of freedom $df = 1$:
$$\mathbf{p = 5.29868 \times 10^{-4}} \quad (p < 0.001)$$
- **Conclusion**: Null hypothesis of equal marginal accuracy is rejected at $\alpha = 0.05, 0.01,$ and $0.001$.

---

## 3. Recomputed Paired Bootstrap Resampling Audit

| Parameter | Audited Value |
|:---|:---:|
| **Bootstrap Repetitions** | 2,000 iterations |
| **Resampling Unit** | Paired patient radiograph ($N = 4,828$) |
| **Pseudorandom Generator Seed** | 42 |
| **Mean Macro-F1 Difference ($\Delta$)** | **+0.00844 (+0.84%)** |
| **Standard Error of Difference** | $\pm 0.00481$ ($\pm 0.48\%$) |
| **95% Bootstrap Percentile Confidence Interval** | **[-0.00101, +0.01788] ([-0.10%, +1.79%])** |
| **Confidence Interval Includes Zero?** | **YES (Includes Zero)** |
| **Empirical Bootstrap P-Value** | **p = 0.0810** |
| **Statistically Significant at $\alpha = 0.05$?** | **NO (Fails standard significance threshold)** |

---

## 4. Reconciling Discordant Statistical Conclusions

Why does the paired McNemar test indicate strong statistical significance ($p = 0.00053$) while the paired bootstrap Macro-F1 difference fails significance ($p = 0.0810$)?

### 1. Differing Mathematical Formulations
- **McNemar evaluates overall correct/incorrect predictions on $N = 4,828$ cases**.
  - In our dataset, the Normal class dominates ($N = 3,210$, $66.5\%$ of the cohort).
  - Swin-Tiny correctly classified **108 more Normal radiographs** than DenseNet121, while committing only slightly fewer Pneumonia errors.
  - In raw sample counts, an advantage of $+81$ net correct classifications ($307$ vs. $226$) on $4,828$ trials has less than a $0.06\%$ probability of occurring by random chance ($p = 0.00053$).
- **Macro-F1 unweights sample sizes and averages per-class harmonic means**:
  $$\text{Macro-F1} = \frac{1}{3} \left( \text{F1}_{\text{Normal}} + \text{F1}_{\text{Pneumonia}} + \text{F1}_{\text{COVID-19}} \right)$$
  - Normal Class ($N=3,210$): Swin-Tiny leads in F1 (**86.18% vs 84.48%**, $\Delta = +1.70\%$).
  - Pneumonia Class ($N=952$): Swin-Tiny leads in F1 (**62.09% vs 59.84%**, $\Delta = +2.25\%$).
  - COVID-19 Class ($N=666$): DenseNet121 leads in F1 (**96.20% vs 94.75%**, $\Delta = -1.45\%$).
  - When all three classes are averaged equally, DenseNet121's higher COVID-19 sensitivity (+22 captured cases) counterbalances Swin-Tiny's gains on the much larger Normal cohort.
  - Consequently, the net Macro-F1 advantage narrows to $+0.84\%$, and across 2,000 bootstrap resamples, the lower $2.5\%$ bound falls slightly below zero ($-0.10\%$).

### 2. Clinical and Scientific Reporting Requirement
Researchers must not conflate **accuracy significance** with **Macro-F1 significance**:
> [!IMPORTANT]
> **Audited Policy**: It is scientifically valid to report that Swin-Tiny achieves a statistically significant reduction in overall classification error on the internal test cohort ($\chi^2 = 12.01, p < 0.001$). However, **it is invalid to claim that the Macro-F1 advantage (+0.84%) is statistically significant**, as its 95% bootstrap confidence interval $[-0.10\%, +1.79\%]$ includes zero ($p = 0.081$).
