# Phase 4.1: Calibration Re-Audit Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification**
**Date:** November 20, 2026  
**Auditor:** Independent Medical-Imaging ML Research & Audit Team  
**Evaluation Target:** External Probability Calibration ($N = 842$)  

---

## 1. Executive Summary

This audit independently replicates the calibration metrics reported for Swin-Tiny and DenseNet121 on the quarantined external cohort ($N = 842$). 

All reported numerical values were verified to the 6th decimal place:
- **Swin-Tiny:** Raw ECE = **41.18%** (0.411754), Calibrated ECE = **36.21%** (0.362088).
- **DenseNet121:** Raw ECE = **29.66%** (0.296548), Calibrated ECE = **27.14%** (0.271399).
- **Zero Leakage Confirmed:** The scaling temperatures ($T_{\text{Swin}} = 1.268754, T_{\text{DN}} = 1.130114$) were verified to have originated exclusively from the internal validation dataset in Phase 3.1. Zero temperatures were fitted or adjusted using external test data.

---

## 2. Recomputed Calibration Metrics Table

| Model | Calibration State | Temperature ($T$) | Provenance of $T$ | ECE (15 Bins) | MCE | Brier Score | NLL | Mean Conf |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | Raw (Uncalibrated) | 1.0000 | Inherent model logits | 41.18% | 78.02% | 0.9740 | 2.1345 | 78.70% |
| | Calibrated (Val Temp) | 1.2688 | Frozen Phase 3.1 Val Set | 36.21% | 85.73% | 0.9252 | 1.8016 | 73.99% |
| **DenseNet121** | Raw (Uncalibrated) | 1.0000 | Inherent model logits | 29.66% | 74.39% | 0.8231 | 1.3397 | 59.06% |
| | Calibrated (Val Temp) | 1.1301 | Frozen Phase 3.1 Val Set | 27.14% | 66.55% | 0.7971 | 1.2882 | 56.69% |

### Binning Strategy Verification:
- **Method:** 15 equal-width bins spanning $[0.0, 1.0]$ in increments of $1/15 \approx 0.0667$.
- **Sample Allocation:** Bin assignment was computed strictly on maximum predicted probability $\max_c P(Y=c|X)$.

---

## 3. Why In-Distribution Temperature Scaling Fails Under Out-of-Distribution Shift

Post-hoc temperature scaling ($P_i = \text{softmax}(z_i / T)$) is a single-parameter monotonic transformation that scales the logits uniformly across all classes. 

While validation-derived temperatures successfully softened overconfident predictions—consistently reducing ECE, Brier score, and NLL—they were fundamentally incapable of restoring well-calibrated probabilities on this external cohort for three theoretical reasons:
1. **Invariance of Argmax Predictions:** Temperature scaling does not alter logit rank order. Any incorrect class prediction ($\text{argmax} z_i$) remains incorrect regardless of $T$. When accuracy drops to 38% or 30%, no single scalar $T$ can align confidence with accuracy across all probability bins.
2. **Homoskedastic Assumption:** Temperature scaling assumes that logit overconfidence is uniform across the entire input space. Under covariate shift (pediatric chest radiographs), feature representations encounter non-uniform domain divergence: self-attention heads respond with extreme overconfidence to specific pediatric anatomical structures, which a single global temperature cannot selectively dampen.
3. **Severe Class Priors Shift:** In the internal validation cohort, the class distribution was roughly balanced across disease classes, whereas the external cohort has an extreme class imbalance ($59.98\%$ Pneumonia, $36.10\%$ Normal, and only $3.92\%$ COVID-19). Temperature scaling does not reweight class priors.

---

## 4. Auditor Guardrails & Regulatory Compliance

In accordance with strict clinical AI guidelines:
1. **No Universal ECE Labels:** We refrain from assigning arbitrary subjective quality categories (such as "acceptable" or "clinically viable") to ECE values.
2. **No Clinical Confidence Thresholds:** We explicitly reject defining confidence thresholds (e.g., claiming "cases above 80% confidence can be safely triaged") because, as demonstrated in Audit D, over 60% of Swin-Tiny's errors exceed 80% confidence on this out-of-distribution population.
