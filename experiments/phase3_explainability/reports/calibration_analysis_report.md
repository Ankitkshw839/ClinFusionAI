# ClinFusionAI — Phase 3: Prediction Confidence & Calibration Analysis Report
**Document ID:** `CF-P3-REP-05`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Evaluation Scope:** Uncalibrated vs. Temperature-Scaled Calibration on Internal Test Set ($N = 4,828$)  
**Optimization Split:** Independent Validation Set ($N = 4,672$, strictly quarantined from test)  
**Evaluated Models:** Swin-Tiny (`swin_tiny_arm2_seed123`) & DenseNet121 (`densenet121_arm2_seed456`)

---

## 1. Clinical Context & Rationale

Modern deep neural networks often suffer from miscalibration: their predicted softmax probabilities do not reflect true posterior diagnostic likelihoods. A model that reports 95% confidence for pneumonia when predicting an error poses a severe clinical risk by inducing clinician automation bias.

In ClinFusionAI Phase 3:
1. We quantify prediction confidence, overconfidence error, and probabilistic calibration across all 4,828 test cases.
2. We optimize post-hoc **Temperature Scaling** strictly on the independent validation split ($N = 4,672$), adhering to medical machine learning standards by keeping the test set completely untouched during optimization.
3. We assess the impact of calibration on the Expected Calibration Error (ECE), Brier score, and Negative Log-Likelihood (NLL).

---

## 2. Mathematical Formulation of Calibration Metrics

### 2.1 Expected Calibration Error (ECE)
Predictions are grouped into $M = 15$ equally-spaced confidence bins $B_m = (\frac{m-1}{M}, \frac{m}{M}]$. For each bin, the accuracy $\text{acc}(B_m)$ and average confidence $\text{conf}(B_m)$ are calculated:
$$\text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \mathbb{I}(\hat{y}_i = y_i), \quad \text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$$

The ECE is the weighted average absolute difference between confidence and accuracy:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$

### 2.2 Brier Score
The multi-class Brier score measures the mean squared error between the predicted probability vector $\mathbf{p}_i$ and the one-hot ground-truth vector $\mathbf{y}_i$:
$$\text{Brier} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K (p_{i, k} - y_{i, k})^2$$

### 2.3 Temperature Scaling
Temperature scaling is a single-parameter post-processing calibration technique that rescales the model logits $\mathbf{z}_i$ by a positive scalar $T > 0$:
$$\hat{p}_{i, k}(T) = \frac{\exp(z_{i, k} / T)}{\sum_{j=1}^K \exp(z_{i, j} / T)}$$

Parameter $T$ is optimized strictly on the validation set by minimizing the cross-entropy loss (NLL) via L-BFGS:
$$T^* = \arg\min_{T} \left\{ - \sum_{i \in \mathcal{D}_{\text{val}}} \log \hat{p}_{i, y_i}(T) \right\}$$
- When $T > 1$, the model is overconfident and logits are softened.
- When $T < 1$, the model is underconfident and logits are sharpened.
- Because $T$ applies equally to all logits, the relative order of classes is preserved: **temperature scaling has zero impact on classification accuracy, sensitivity, or ROC-AUC.**

---

## 3. Quantitative Calibration Results

The optimization converged on the following validation temperatures:
- **Swin-Tiny**: $T^* = 1.2688$ ($T > 1.0 \implies$ raw predictions are moderately overconfident).
- **DenseNet121**: $T^* = 1.1301$ ($T > 1.0 \implies$ raw predictions are mildly overconfident).

Applying these validation-derived temperatures to the independent internal test cohort ($N = 4,828$) yielded the verified results below (cached in [calibration_metrics_table.csv](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/calibration/calibration_metrics_table.csv)):

| Model | Calibration State | Temperature ($T$) | ECE (15 bins) | Relative ECE Reduction | Brier Score | NLL | Mean Confidence |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Swin-Tiny** | Uncalibrated (Raw) | 1.000 | 3.44% | Baseline | 0.2510 | 0.3951 | 84.88% |
| **Swin-Tiny** | **Calibrated (Val $T$)** | **1.269** | **1.78%** | **-48.2%** | **0.2480** | **0.3909** | **81.58%** |
| **DenseNet121** | Uncalibrated (Raw) | 1.000 | 2.26% | Baseline | 0.2798 | 0.4429 | 81.82% |
| **DenseNet121** | **Calibrated (Val $T$)** | **1.130** | **1.68%** | **-25.8%** | **0.2786** | **0.4434** | **79.75%** |

---

## 4. Auditor Analysis & Clinical Insights

### 4.1 Transformer vs CNN Calibration Dynamics
1. **Raw Swin-Tiny Exhibits Greater Overconfidence**:
   - In its raw state, Swin-Tiny has a higher ECE (3.44%) than DenseNet121 (2.26%), reflecting the known tendency of Vision Transformers to produce peaky softmax distributions due to dot-product self-attention scaling.
   - However, Swin-Tiny has a markedly lower raw Brier score (0.2510 vs. 0.2798) and lower NLL (0.3951 vs. 0.4429), indicating that its underlying probability rankings are superior.
2. **Impact of Validation Temperature Scaling**:
   - Temperature scaling cut Swin-Tiny's ECE almost in half: from **3.44% down to 1.78%** (a 48.2% relative improvement).
   - After calibration, both architectures exhibit outstanding calibration ($< 1.8\%$ ECE), matching gold-standard clinical calibration thresholds.

### 4.2 Confidence Distribution in Diagnostic Errors
An audit of confidence distributions ([swin_tiny_confidence_distribution.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_confidence_distribution.png) and [densenet121_confidence_distribution.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_confidence_distribution.png)) reveals:
- Correct predictions are concentrated at high confidence (mean confidence $> 88\%$).
- For diagnostic errors, the mean confidence drops to $\sim 68\%$.
- However, in raw Swin-Tiny, **261 out of 888 errors (29.4%)** still exhibited confidence $\ge 0.80$. In DenseNet121, **290 out of 969 errors (29.9%)** exhibited confidence $\ge 0.80$.
- Softening the logit distributions via $T = 1.269$ shifts borderline cases away from misleading certainty, enabling clinical threshold gating (e.g. flagging cases with confidence $< 0.80$ for mandatory human radiologist second-read).

---

## 5. Artifact Links
- **Reliability Diagrams (15-Bin Acc vs Conf)**:
  - Swin-Tiny: [swin_tiny_calibration_diagram.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_calibration_diagram.png)
  - DenseNet121: [densenet121_calibration_diagram.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_calibration_diagram.png)
- **Confidence Distribution Histograms (Correct vs Incorrect)**:
  - Swin-Tiny: [swin_tiny_confidence_distribution.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/swin_tiny_confidence_distribution.png)
  - DenseNet121: [densenet121_confidence_distribution.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/densenet121_confidence_distribution.png)
