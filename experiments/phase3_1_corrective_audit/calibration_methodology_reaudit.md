# Phase 3.1 Corrective Audit: Prediction Confidence & Calibration Methodology Re-Audit
**Document ID:** `CF-P3.1-AUD-03`  
**Audit Phase:** Phase 3.1 — Independent Corrective Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor  
**Primary Focus:** Temperature Scaling Integrity, Metric Recomputation, Binning Sensitivities, and Retraction of Unsupported Clinical Claims  
**Artifact Link:** [calibration_recomputed_metrics.csv](file:///D:/ClinFusionAI/experiments/phase3_1_corrective_audit/calibration_recomputed_metrics.csv)

---

## 1. Executive Summary

This audit examined the methodology, optimization constraints, data split isolation, and quantitative metrics for prediction calibration reported in Phase 3.

### Audit Findings
1. **Split Isolation Verified**: Scalar temperature parameters ($T_{\text{Swin}} = 1.2688, T_{\text{DN}} = 1.1301$) were optimized exclusively on the independent validation cohort ($N = 4,672$, `val_manifest.csv`). Neither test manifest data ($N = 4,828$) nor external test data ($N = 842$) were leaked or utilized during parameter estimation.
2. **Metric Recomputations Verified**: ECE, Brier score, and NLL metrics recomputed across the 4,828 internal test images match the Phase 3 tables within numerical precision.
3. **Mandatory Retractions**:
   - **Retraction 1 (ECE "Gold Standard" Claim)**: The assertion that an ECE below 1.8% represents a "universal gold standard" in clinical AI is scientifically unsupported and hereby retracted. ECE is highly sensitive to bin count, binning strategy (equal-width vs equal-frequency), and sample density; there is no formal regulatory body (FDA, CE, or WHO) that defines $< 1.8\%$ as a universal benchmark.
   - **Retraction 2 (Speculative 0.80 Triage Threshold)**: The recommendation to establish an operational clinical second-read flag at $\hat{p} < 0.80$ is unsupported by formal Decision Curve Analysis (DCA) or clinical utility weighting. Operational thresholds cannot be set arbitrarily based on error histograms alone and must be formally evaluated in a dedicated decision analysis.

---

## 2. Temperature Scaling Optimization & Leakage Audit

### 2.1 Optimization Protocol Inspection
In `phase3_core/calibration/metrics.py`, `ModelCalibrator.fit` optimizes a scalar parameter $T > 0$ by minimizing cross-entropy loss on logits:
$$\mathcal{L}(T) = - \frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \log \left( \frac{\exp(z_{i, y_i} / T)}{\sum_{j=1}^K \exp(z_{i, j} / T)} \right)$$

- **Optimizer**: L-BFGS with learning rate $\eta = 0.01$, max iterations $100$.
- **Validation Dataset Input**: 4,672 validation logits and ground-truth targets.
- **Test Dataset Input**: Evaluated post-hoc strictly as a forward inference pass:
  $$\hat{\mathbf{p}}_{\text{cal}} = \text{softmax}(\mathbf{z}_{\text{test}} / T^*)$$
- **Leakage Check**: Passed. The test logits were never passed to `.fit()`, and the external test split was never accessed.

---

## 3. Recomputed Calibration Metrics with 95% Bootstrap Confidence Intervals

Evaluating the internal test cohort ($N = 4,828$) with $M = 15$ equal-width bins across 2,000 bootstrap iterations (seed 42) yielded:

| Architecture | Calibration State | Temperature ($T$) | Expected Calibration Error (ECE) [95% CI] | Maximum Calibration Error (MCE) | Multi-Class Brier Score [95% CI] | Negative Log-Likelihood (NLL) [95% CI] | Mean Confidence | Accuracy |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Swin-Tiny** | Raw (Uncalibrated) | 1.000 | 3.44% [2.63%, 4.48%] | 61.67% | 0.2511 [0.2391, 0.2634] | 0.3951 [0.3767, 0.4132] | 84.88% | 81.61% |
| **Swin-Tiny** | **Calibrated (Val $T$)** | **1.269** | **1.78% [1.45%, 3.00%]** | 62.72% | **0.2480 [0.2374, 0.2591]** | **0.3909 [0.3759, 0.4061]** | 81.58% | 81.61% |
| **DenseNet121** | Raw (Uncalibrated) | 1.000 | 2.26% [1.85%, 3.57%] | 26.42% | 0.2798 [0.2680, 0.2922] | 0.4429 [0.4262, 0.4609] | 81.82% | 79.93% |
| **DenseNet121** | **Calibrated (Val $T$)** | **1.130** | **1.68% [1.33%, 3.02%]** | 23.77% | **0.2786 [0.2676, 0.2904]** | **0.4434 [0.4285, 0.4595]** | 79.75% | 79.93% |

---

## 4. Methodological Audit of Binning & Reliability Diagrams

### 4.1 Equal-Width Binning Sensitivity
- The implemented ECE partitions the probability range $[0.0, 1.0]$ into 15 equal intervals of width $\Delta = 1/15 \approx 0.0667$.
- In clinical multi-class tasks where the majority of predictions reside in high-confidence bins ($> 0.80$), equal-width binning leaves lower bins ($< 0.40$) sparsely populated (often 0 to 5 cases). 
- While standard in computer vision literature (Guo et al., ICML 2017), reporting an isolated ECE without showing MCE or Brier score conceals extreme calibration error in sparse bins (as evidenced by Swin-Tiny's MCE of $\sim 62\%$ in the lowest confidence interval).
- Therefore, the Brier score ($0.2480$ for Swin-Tiny vs $0.2786$ for DenseNet121) is a more stable, strictly proper scoring rule for overall probabilistic quality.

---

## 5. Formal Retraction of Unsupported Claims

### 5.1 Retraction of "Universal Gold Standard" Prose
- **Audited Statement**: *"After calibration, both architectures exhibit outstanding calibration (<1.8% ECE), matching gold-standard clinical calibration thresholds."*
- **Audit Correction**: There is no universal clinical threshold declaring ECE $< 1.8\%$ a "gold standard". The appropriate statement is:
  > *"Validation-fit temperature scaling reduced test ECE from 3.44% to 1.78% in Swin-Tiny and from 2.26% to 1.68% in DenseNet121 under 15 equal-width bins, aligning test confidence with empirical accuracy across high-density bins."*

### 5.2 Retraction of Unvalidated 0.80 Clinical Triage Threshold
- **Audited Statement**: *"Softening the logit distributions via T=1.269 shifts borderline cases away from misleading certainty, enabling clinical threshold gating (e.g. flagging cases with confidence < 0.80 for mandatory human radiologist second-read)."*
- **Audit Correction**: Recommending an operational cutoff of $0.80$ without a formal clinical utility analysis (such as assessing the trade-off between radiologist workload vs. missed false negatives under varying disease prevalence) is premature and scientifically unvalidated. 
- **Recommendation**: Operational decision thresholds must be deferred to Phase 4 under a structured Decision Curve Analysis (DCA) and net benefit framework.
