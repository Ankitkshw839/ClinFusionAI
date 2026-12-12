# Phase 2.1 — Task C: External Statistical Correction (Wilson 95% Confidence Intervals)

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Problem Statement & Audit Finding

In the Phase 2 comparison report, the external test cohort evaluation for the selected model (`efficientnet_b0_arm2`) correctly reported:
$$\text{COVID-19 Sensitivity} = \frac{27}{33} = 81.82\%$$

However, the report erroneously copied the uncertainty annotation from Phase 1.6:
> *"Wilson 95% CI: $\pm 10.22\%$"*

That $\pm 10.22\%$ margin applied to a $30/33$ observation ($90.91\%$), where the binomial variance is smaller. Re-using that margin for $27/33$ violated standard statistical reporting. This Task provides the exact corrected confidence intervals for all classes.

---

## 2. Mathematical Formulation: Wilson Score Interval

The Wilson score interval with continuity adjustment/standard formulation for a sample proportion $p = \frac{x}{n}$ with critical value $z$ ($z = 1.95996$ for $95\%$ confidence) is defined as:

$$w = \frac{p + \frac{z^2}{2n} \pm z \sqrt{\frac{p(1-p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

---

## 3. External Cohort Confusion Matrix Verification ($N=842$)

From the verified external test log [`external_test_metrics.json`](file:///D:/ClinFusionAI/experiments/phase2_benchmarking/results/efficientnet_b0_arm2/external_test_metrics.json):

$$\begin{pmatrix} 45 & 60 & 199 \\ 16 & 163 & 326 \\ 4 & 2 & 27 \end{pmatrix} \quad \begin{matrix} \text{Normal (True: 304)} \\ \text{Non-COVID Pneumonia (True: 505)} \\ \text{COVID-19 (True: 33)} \end{matrix}$$

- **COVID-19 True Positives ($TP$):** 27
- **COVID-19 False Negatives ($FN$):** $4 + 2 = 6$ (4 misclassified as Normal, 2 misclassified as Pneumonia)
- **COVID-19 False Positives ($FP$):** $199 + 326 = 525$ (Massive overprediction of COVID-19 due to domain shift)
- **COVID-19 True Negatives ($TN$):** 284

---

## 4. Corrected External Diagnostic Statistics & Wilson 95% Intervals

| Diagnostic Metric | Class | Point Estimate | Wilson 95% CI Lower | Wilson 95% CI Upper | CI Width (pp) | Clinical Interpretation |
|---|---|:---:|:---:|:---:|:---:|---|
| **COVID-19 Sensitivity** | COVID-19 | **81.82%** (27/33) | **65.61%** | **91.39%** | **25.78%** | Broad interval reflects small sample size ($N=33$) |
| **COVID-19 Specificity** | COVID-19 | **35.11%** (284/809) | **31.89%** | **38.46%** | **6.56%** | High false-positive rate on pediatric scans |
| **COVID-19 PPV** | COVID-19 | **4.89%** (27/552) | **3.38%** | **7.02%** | **3.64%** | Unusable as standalone detector without calibration |
| **COVID-19 NPV** | COVID-19 | **97.93%** (284/290) | **95.56%** | **99.05%** | **3.49%** | Negative scan rules out COVID-19 effectively |
| **Pneumonia Sensitivity** | Non-COVID Pneumonia | **32.28%** (163/505) | **28.35%** | **36.48%** | **8.13%** | Major sensitivity degradation on pediatric cases |
| **Pneumonia Specificity** | Non-COVID Pneumonia | **81.60%** (275/337) | **77.12%** | **85.38%** | **8.26%** | Moderate specificity |
| **Normal Sensitivity** | Normal | **14.80%** (45/304) | **11.25%** | **19.23%** | **7.98%** | Extreme under-call of normal pediatric anatomy |
| **Normal Specificity** | Normal | **96.28%** (518/538) | **94.33%** | **97.58%** | **3.25%** | High specificity |

*Corrected numerical table saved to:* [`external_confidence_intervals.csv`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/results/external_confidence_intervals.csv).

---

## 5. Sensitivity to Single Misclassifications (Vulnerability Analysis)

Because $N = 33$ for the external COVID-19 cohort:
- Each single image represents $\frac{1}{33} \approx 3.0303$ percentage points!
- If **1 additional scan** were misclassified ($26/33$): Sensitivity drops from **81.82%** to **78.79%** (Wilson 95% CI: $[62.25\%, 89.32\%]$).
- If **2 additional scans** were misclassified ($25/33$): Sensitivity drops to **75.76%** (Wilson 95% CI: $[58.98\%, 87.17\%]$).

> [!WARNING]
> **Manuscript Reporting Requirement:**  
> In any publication submission, COVID-19 external sensitivity must be stated as **81.82% (95% CI: 65.61% – 91.39%)**.  
> The authors must explicitly state that the wide 25.78 percentage-point confidence interval is due to sample scarcity ($N=33$) and that claims of high external COVID generalization cannot be justified without an expanded external validation set.
