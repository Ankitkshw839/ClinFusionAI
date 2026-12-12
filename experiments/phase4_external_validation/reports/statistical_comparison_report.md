# Phase 4: Statistical Comparison & Hypothesis Testing Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor / Researcher:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Protocol:** Locked, Zero-Leakage External Evaluation  

---

## 1. Executive Summary

This report delivers the rigorous paired statistical comparison between **Swin-Tiny** and **DenseNet121** on the complete, locked external test cohort ($N = 842$). 

Two primary hypothesis tests were executed:
1. **Paired McNemar's Test with Continuity Correction:** Evaluating overall prediction discordance at the individual image level.
2. **Paired Non-Parametric Bootstrap Resampling (2,000 Iterations):** Deriving 95% percentile confidence intervals for individual model metrics and the exact paired metric differences ($\Delta = \text{Swin} - \text{DenseNet}$).

Key findings:
- **Superior Predictive Accuracy for Swin-Tiny:** McNemar's test yielded $\chi^2 = 16.4979$ ($p = 4.87 \times 10^{-5}$), rejecting the null hypothesis of equal performance at the $\alpha = 0.001$ significance level.
- **Significant Macro-F1 Advantage:** The paired bootstrap 95% confidence interval for Macro-F1 difference is **[+3.82%, +9.57%]** (mean difference: **+6.62%**), which strictly excludes zero ($p_{\text{boot}} < 0.001$).
- **Statistical Power Limitations for COVID-19:** With only $N = 33$ COVID-19 cases in the external cohort, statistical power for COVID-specific comparisons is restricted; each misclassification causes a 3.03% swing in sensitivity.

---

## 2. Paired McNemar Test on External Predictions

From [statistical_comparison.csv](file:///D:/ClinFusionAI/experiments/phase4_external_validation/metrics/statistical_comparison.csv), the $2 \times 2$ paired contingency table across all $N = 842$ test cases is:

| | DenseNet121 Correct | DenseNet121 Incorrect | Row Marginal |
| :--- | :---: | :---: | :---: |
| **Swin-Tiny Correct** | $n_{00} = 173$ | $n_{01} = 148$ | **321** (38.12%) |
| **Swin-Tiny Incorrect** | $n_{10} = 85$ | $n_{11} = 436$ | **521** (61.88%) |
| **Column Marginal** | **258** (30.64%) | **584** (69.36%) | **842** (100.0%) |

### McNemar Statistic Calculation:
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}} = \frac{(|148 - 85| - 1)^2}{148 + 85} = \frac{(63 - 1)^2}{233} = \frac{3,844}{233} \approx 16.4979$$

- **Degrees of freedom ($df$):** 1
- **Asymptotic $p$-value:** $4.8705 \times 10^{-5}$ ($p < 0.0001$)
- **Discordant Sample Ratio:** Swin-Tiny was exclusively correct on 148 images, whereas DenseNet121 was exclusively correct on only 85 images (discordance ratio: $1.74 : 1$).

**Statistical Conclusion:** Swin-Tiny demonstrates a statistically significant improvement in overall prediction correctness over DenseNet121 on the external cohort.

---

## 3. Paired Non-Parametric Bootstrap Evaluation (2,000 Iterations)

To evaluate sampling variability without making restrictive parametric assumptions, 2,000 paired bootstrap resamples of size $N = 842$ were drawn with replacement. The results from [confidence_intervals.csv](file:///D:/ClinFusionAI/experiments/phase4_external_validation/metrics/confidence_intervals.csv) are summarized below:

| Metric | Swin-Tiny [95% CI] | DenseNet121 [95% CI] | Paired Difference ($\Delta = \text{Swin} - \text{DN}$) [95% CI] | CI Excludes 0? | Bootstrap $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 38.19% [35.04%, 41.21%] | 30.63% [27.55%, 33.61%] | **+7.56% [+4.16%, +11.05%]** | **Yes** | $p < 0.001$ |
| **Macro-F1** | 32.63% [30.15%, 35.24%] | 26.00% [23.49%, 28.69%] | **+6.62% [+3.82%, +9.57%]** | **Yes** | $p < 0.001$ |

### Interpretation:
1. The 95% confidence intervals for individual model accuracies and Macro-F1 scores show modest overlap due to marginal variance, but the **paired difference confidence interval strictly excludes zero**.
2. Out of 2,000 paired bootstrap resamples, Swin-Tiny achieved higher Macro-F1 than DenseNet121 in **100% of replicates** ($p_{\text{boot}} = 0.0000$).
3. This confirms that Swin-Tiny's performance advantage over DenseNet121 is robust and not an artifact of test sample selection.

---

## 4. Class-Wise Statistical Considerations & Power Limits

The table below provides class-stratified metrics and sample sizes:

| Class | Support ($N$) | Proportion of Cohort | Swin-Tiny Sensitivity | DenseNet121 Sensitivity | 95% Wilson Score CI (Swin Sensitivity) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 304 | 36.10% | 14.14% | 11.51% | [10.66%, 18.52%] |
| **Non-COVID Pneumonia** | 505 | 59.98% | 50.69% | 40.00% | [46.34%, 55.03%] |
| **COVID-19** | 33 | 3.92% | 66.67% | 63.64% | [49.63%, 80.43%] |

### COVID-19 Sample Size Constraints:
- With $N = 33$, the standard error of sensitivity is $\text{SE} \approx \sqrt{\frac{0.667 \times 0.333}{33}} \approx 8.2\%$.
- The 95% confidence interval for Swin-Tiny's COVID-19 sensitivity spans **over 30 percentage points** ([49.6%, 80.4%]).
- Between Swin-Tiny (22 / 33) and DenseNet121 (21 / 33), the difference of a single correctly classified image changes sensitivity by 3.03%.
- **Audit Caution:** While the overall cohort size ($N = 842$) provides high statistical power for aggregate metrics and for the Normal and Pneumonia classes, it is underpowered to statistically separate Swin-Tiny and DenseNet121 on the COVID-19 class alone.

---

## 5. Summary Conclusion

The paired statistical analysis confirms with high confidence ($p < 0.0001$) that **Swin-Tiny retains significantly greater discriminative capability than DenseNet121 under out-of-distribution conditions**. However, both architectures remain severely impaired by pediatric anatomical shift, precluding standalone clinical usage.
