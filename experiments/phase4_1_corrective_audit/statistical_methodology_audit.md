# Phase 4.1: Statistical Methodology & Hypothesis Testing Audit
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Target:** Statistical Comparison of Swin-Tiny vs. DenseNet121 ($N = 842$)  

---

## 1. Executive Summary

This audit independently verifies the statistical testing methodology used in Phase 4 to contrast the Primary model (**Swin-Tiny**, Seed 123) against the Reference model (**DenseNet121**, Seed 456) on the 842-image external cohort.

All reported statistical metrics in [statistical_recomputed_results.csv](file:///D:/ClinFusionAI/experiments/phase4_1_corrective_audit/statistics/statistical_recomputed_results.csv) were replicated with 100% exact numerical precision:
- **Discordant Sample Counts:** Exactly $n_{01} = 148$ (Swin correct, DenseNet wrong) and $n_{10} = 85$ (DenseNet correct, Swin wrong).
- **McNemar Chi-Square Statistic:** Exactly $\chi^2 = 16.4979$ ($p = 4.8705 \times 10^{-5}$ with Edwards continuity correction).
- **Exact Binomial Two-Sided Test:** $p = 4.4102 \times 10^{-5}$.
- **Paired Bootstrap Macro-F1 Difference (2,000 resamples, `np.random.default_rng(42)`):**
  - Mean difference: **+6.62 percentage points** (+0.06624).
  - 95% Percentile Confidence Interval: **[+3.82%, +9.57%]** ([+0.03824, +0.09573]).
  - Empirical bootstrap $p$-value: $p < 0.001$ ($0 / 2,000$ resamples had difference $\le 0$).

---

## 2. Contingency Table & Hypothesis Testing Verification

The empirical $2 \times 2$ paired classification outcomes across the $N = 842$ external test images are:

| | DenseNet121 Correct | DenseNet121 Incorrect | Row Marginal |
| :--- | :---: | :---: | :---: |
| **Swin-Tiny Correct** | $n_{00} = 173$ | $n_{01} = 148$ | **321** (38.12%) |
| **Swin-Tiny Incorrect** | $n_{10} = 85$ | $n_{11} = 436$ | **521** (61.88%) |
| **Column Marginal** | **258** (30.64%) | **584** (69.36%) | **842** (100.0%) |

### 2.1 McNemar Test Implementation Audit
- **Continuity Correction:** The Phase 4 implementation correctly incorporated Edwards continuity correction:
  $$\chi^2 = \frac{(|148 - 85| - 1)^2}{148 + 85} = \frac{(63 - 1)^2}{233} = \frac{3,844}{233} = 16.497854$$
- **Asymptotic Assumption:** With discordant count $b + c = 233 \gg 25$, the asymptotic chi-square approximation with 1 degree of freedom is fully valid.
- **Exact Binomial Confirmation:** Exact two-sided binomial test ($H_0: p = 0.5$ on $b = 148, n = 233$) yields $p = 4.41 \times 10^{-5}$, affirming that the asymptotic test did not produce an anti-conservative artifact.

---

## 3. Bootstrap Resampling Audit & Clustered Data Vulnerability

### 3.1 Replication of Paired Bootstrap
- **Resampling Specifications:** $B = 2,000$ iterations, sample size $N = 842$, paired image sampling with replacement, seeded with NumPy PCG64 (`np.random.default_rng(42)`).
- **Exact Reproduction:** Recomputed mean difference $= 0.06624$, 2.5th percentile $= 0.03824$, 97.5th percentile $= 0.09573$. Every single figure matches the Phase 4 report.

### 3.2 Methodological Critique: The Image-Level Resampling Fallacy
A critical statistical limitation must be documented:
1. **Uncorrelated Assumption in Standard Bootstrap:** The standard bootstrap treats every image as an independent and identically distributed (i.i.d.) observation.
2. **Patient Clustered Observations:** In the Kermany pediatric subcohort, multiple radiographs frequently originate from the same pediatric patient (evidenced by filename groupings such as `person100_bacteria_475.jpeg`, `person100_bacteria_477.jpeg`). 
3. **Variance Underestimation:** When multiple correlated images from the same patient are sampled independently, standard errors are underestimated, resulting in **artificially narrow confidence intervals** and inflated test statistics.
4. **Audit Finding:** Because genuine hospital accession numbers and DICOM headers were stripped from the public Kermany and Sethy distributions, a true cluster-bootstrap at the certified patient level cannot be executed. The reported confidence intervals must therefore be understood as **image-level empirical uncertainty**, which likely underestimates the true patient-level generalization variance.

---

## 4. Scope of Superiority: Dataset-Specific vs. General Superiority

> [!IMPORTANT]
> **Statistical Caution:** Demonstrating that Swin-Tiny achieved higher Macro-F1 than DenseNet121 on this specific 842-image external cohort ($p < 0.0001$) **does NOT prove general architectural superiority across clinical populations**.
> 
> Because this cohort is 96.1% pediatric and 100% confounded by hospital acquisition site, Swin-Tiny's statistical advantage on this dataset merely indicates that Swin-Tiny's hierarchical self-attention representations suffered *slightly less degradation* under severe out-of-distribution domain shift than DenseNet121. It cannot be extrapolated to adult populations or other healthcare systems.
