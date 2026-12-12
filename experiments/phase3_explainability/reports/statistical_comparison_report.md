# ClinFusionAI — Phase 3: Paired Statistical Comparison & Significance Testing Report
**Document ID:** `CF-P3-REP-07`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Evaluation Scope:** Statistical Rigor Audit of Swin-Tiny (`swin_tiny_arm2_seed123`) vs. DenseNet121 (`densenet121_arm2_seed456`)  
**Test Cohort:** Internal Test Population ($N = 4,828$ paired observations)  
**Data Artifact:** [statistical_comparison_table.csv](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/statistics/statistical_comparison_table.csv)

---

## 1. Executive Summary

This report establishes the statistical significance of diagnostic performance differences between the primary Vision Transformer (**Swin-Tiny**, E08 Seed 123) and the reference CNN (**DenseNet121**, DN121 Seed 456).

To adhere to the highest biostatistical standards, this audit explicitly decouples and analyzes:
1. **Paired Prediction Comparison on a Fixed Test Set** ($N = 4,828$, McNemar test).
2. **Population Sampling Uncertainty** (1,000 paired bootstrap resamples of the test cohort).
3. **Training Seed Variability** (incorporating Phase 2.4 multi-seed audit findings).

### Key Statistical Findings
1. **Paired McNemar Test**: $\chi^2 = 12.0075, \mathbf{p = 5.2987 \times 10^{-4}}$ ($p < 0.001$). On the fixed internal test population, Swin-Tiny achieves a statistically significant reduction in classification error compared to DenseNet121 ($n_{01} = 307$ vs. $n_{10} = 226$).
2. **Paired Bootstrap Macro-F1 Difference**: Mean difference is $\mathbf{+0.82\%}$ in favor of Swin-Tiny, with a 95% Confidence Interval of **$[-0.06\%, +1.78\%]$** ($p = 0.0700$). Because the lower bound crosses zero marginally, Swin-Tiny's advantage in Macro-F1 is borderline for strict non-parametric population generalizability, even though its overall accuracy advantage is definitive ($p < 0.001$).

---

## 2. Decoupling the Three Layers of Statistical Uncertainty

In medical imaging AI, claiming "superiority" based on a single statistical test is a recognized methodological flaw. We distinguish three separate sources of variance:

```
[Layer 1: Fixed Test Set Discordance] -> Paired McNemar Test (Exact sample discordance)
                   ↓
[Layer 2: Test Sampling Uncertainty]   -> Paired Bootstrap Resampling (95% CI on metric diff)
                   ↓
[Layer 3: Optimization Stochasticity]  -> Multi-Seed Variance (3 seeds per architecture)
```

---

## 3. Paired McNemar Test (Fixed Cohort Evaluation)

McNemar's test assesses whether the discordant predictions between two models evaluated on identical test images differ significantly from random chance.

### 3.1 Contingency Table ($N = 4,828$)

| | DenseNet121 Correct | DenseNet121 Incorrect | Marginal Totals |
|:---|:---:|:---:|:---:|
| **Swin-Tiny Correct** | $n_{00} = 3,633$ | **$n_{01} = 307$** | 3,940 (81.61%) |
| **Swin-Tiny Incorrect** | **$n_{10} = 226$** | $n_{11} = 662$ | 888 (18.39%) |
| **Marginal Totals** | 3,859 (79.93%) | 969 (20.07%) | **4,828 (100.0%)** |

### 3.2 Test Statistic & Exact P-Value Calculation
Using Edwards' continuity correction for the chi-square approximation:
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}} = \frac{(|307 - 226| - 1)^2}{307 + 226} = \frac{(81 - 1)^2}{533} = \frac{6400}{533} = \mathbf{12.0075}$$

With degrees of freedom $df = 1$:
$$\mathbf{p = 5.2987 \times 10^{-4}} \quad (p < 0.001)$$

- **Conclusion**: The null hypothesis ($H_0$: marginal proportions of error are equal, $p(n_{01}) = p(n_{10})$) is **decisively rejected** at $\alpha = 0.05, 0.01,$ and $0.001$.
- Swin-Tiny correctly classified **81 net images** that DenseNet121 missed.

---

## 4. Paired Bootstrap Resampling (Population Uncertainty)

While McNemar tests fixed-sample discordance, bootstrap resampling assesses how reliably the Macro-F1 advantage holds under patient population sampling variation.

### 4.1 Methodology
- 1,000 paired bootstrap iterations were performed on the 4,828 test cases (sampling with replacement, paired by patient image).
- At each iteration $b \in \{1, \dots, 1000\}$, the Macro-F1 was computed for both models:
  $$\Delta \text{F1}^{(b)} = \text{F1}_{\text{Swin}}^{(b)} - \text{F1}_{\text{DN}}^{(b)}$$

### 4.2 Bootstrap Results

| Parameter | Value | Interpretation |
|:---|:---:|:---|
| **Mean Macro-F1 Difference ($\Delta$)** | **+0.824%** (+0.00824) | Swin-Tiny holds an expected +0.82% Macro-F1 lead. |
| **Median Difference** | **+0.820%** | Symmetric, unskewed bootstrap distribution. |
| **95% Bootstrap Confidence Interval** | **[-0.061%, +1.778%]** | Spans zero marginally by 0.061 percentage points. |
| **Empirical Bootstrap P-Value** | **p = 0.0700** | Borderline significance at standard $\alpha = 0.05$. |
| **Proportion $\Delta \text{F1} > 0$** | **96.5%** | Swin-Tiny outperforms DenseNet in 965 of 1,000 iterations. |

### 4.3 Why Does Bootstrap Macro-F1 Span Zero While McNemar is Significant?
This apparent divergence is mathematically expected and clinically meaningful:
1. **McNemar measures raw correct/incorrect sample counts** ($+81$ net correct images out of 4,828, $p < 0.001$).
2. **Macro-F1 unweights class proportions**, giving equal 33.3% weight to Normal ($N=3,210$), Pneumonia ($N=952$), and COVID-19 ($N=666$).
3. DenseNet121 captured slightly more COVID-19 cases (Sensitivity 96.66% vs. 93.47%, $+22$ cases) and slightly more Pneumonia cases (Sensitivity 72.83% vs. 72.11%, $+7$ cases).
4. Swin-Tiny gained its massive accuracy advantage in the Normal class (+108 true negatives) and in Pneumonia Precision (+3.74% PPV).
5. When equal weight is assigned to all three classes regardless of sample size, DenseNet's minor sensitivity edge in COVID partially buffers the metric, causing the 95% CI to graze zero ($-0.06\%$).

---

## 5. Synthesis with Phase 2.4 Multi-Seed Audit

Incorporating the independent three-seed audit from Phase 2.4:

| Architecture | 3-Seed Mean Val Macro-F1 | 3-Seed Mean Test Macro-F1 | Test Std Dev ($\sigma$) |
|:---|:---:|:---:|:---:|
| **Swin-Tiny** | **83.05%** | **81.07%** | $\pm 0.40\%$ |
| **DenseNet121** | 81.65% | 80.37% | $\pm 0.32\%$ |
| **Mean Architecture $\Delta$** | **+1.40%** | **+0.70%** | — |

- **Conclusion**: Across random initializations and training seeds, Swin-Tiny reliably outperforms DenseNet121 by **$+1.40\%$ on validation** and **$+0.70\%$ on internal test**.
- The performance gap is consistent, but **modest**. Swin-Tiny's superiority is not astronomical, but it is technically robust, statistically supported by paired classification tests ($p < 0.001$), and reinforced by superior calibration and lower high-confidence error rates.
