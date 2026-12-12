# Phase 5: Preregistered Statistical Analysis Plan (SAP)
**ClinFusionAI — Multi-Modal Diagnostic System Ablation Study**  
**Document ID:** `CF-P5-SAP-01`  
**Preregistration Date:** November 20, 2026  
**Auditor & Lead Statistician:** Independent Medical AI Research Auditor & Experimental Statistician  
**Status:** PREREGISTERED & LOCKED PRIOR TO COMPUTATION  

---

## 1. Study Rationale and Objectives

The objective of Phase 5 is to conduct an independent statistical ablation of ClinFusionAI's components. Prior phases established that while individual modules demonstrate promising capabilities, several claims require formal uncertainty quantification, multiplicity control, and verification against confounding factors.

This analysis plan is preregistered before running statistical calculations to prevent post-hoc hypothesis generation, p-hacking, or selective reporting.

---

## 2. Hypothesis Families & Statistical Specifications

### Family 1: Classifier Architecture Comparison (Internal Test Cohort, $N=4,828$)
- **Primary Hypothesis $H_{1,1}$:** Swin-Tiny achieves significantly higher macro-F1 than DenseNet121 on the internal test set under identical Arm2 preprocessing.
- **Secondary Hypotheses:**
  - $H_{1,2}$: DenseNet121 achieves significantly higher macro-F1 than ResNet50.
  - $H_{1,3}$: ResNet50 achieves significantly higher macro-F1 than EfficientNet-B0.
  - $H_{1,4}$: Swin-Tiny achieves significantly higher macro-F1 than ResNet50.
  - $H_{1,5}$: Swin-Tiny achieves significantly higher macro-F1 than EfficientNet-B0.
  - $H_{1,6}$: DenseNet121 achieves significantly higher macro-F1 than EfficientNet-B0.
- **Statistical Test:** Paired bootstrap test on macro-F1 ($B = 2,500$ resamples, seed 42) preserving pairing across images. Paired McNemar test on overall classification accuracy ($2 \times 2$ discordant pairs).
- **Multiplicity Correction:** Holm-Bonferroni step-down correction applied across the 6 pairwise architectural comparisons ($\alpha = 0.05$).

### Family 2: Preprocessing Ablation (Arm2 vs. Arm4)
- **Primary Hypothesis $H_{2,1}$:** Arm4 (Percentile clipping + CLAHE + Letterbox + ImageNet norm) improves macro-F1 over Arm2 (Letterbox + ImageNet norm) across model seeds.
- **Statistical Test:** Seed-matched paired differences in validation macro-F1, internal test macro-F1, and per-class recall for EfficientNet-B0 and Swin-Tiny across seeds 42, 123, 456 ($N=6$ matched pairs).
- **Evaluation Criteria:** If the 95% confidence interval of the macro-F1 difference $(\text{Arm4} - \text{Arm2})$ spans zero or is negative, CLAHE is classified as ineffective or detrimental.

### Family 3: Visual Radiograph Retrieval Ablation ($N=600$ Queries, $6,000$ Gallery)
- **Primary Hypothesis $H_{3,1}$:** DenseNet121 embeddings achieve higher Precision@1 than Swin-Tiny embeddings.
- **Secondary Hypothesis $H_{3,2}$:** Swin-Tiny embeddings achieve higher Precision@1 than the Spatial Intensity Descriptor baseline.
- **Statistical Test:** Paired bootstrap test ($B = 2,500$ resamples, seed 42) and McNemar's exact test on paired top-1 match outcomes.
- **Multiplicity Correction:** Holm-Bonferroni correction across the 3 pairwise retrieval comparisons.

### Family 4: Medical Literature Retrieval Ablation ($N=24$ Answerable Questions)
- **Primary Hypothesis $H_{4,1}$:** Lexical BM25 achieves higher Mean Average Precision (mAP) than Dense MiniLM on the 12-document medical corpus.
- **Secondary Hypotheses:**
  - $H_{4,2}$: Lexical BM25 achieves higher mAP than Hybrid RRF.
  - $H_{4,3}$: Hybrid RRF achieves higher mAP than Dense MiniLM.
- **Statistical Test:** Paired question-level bootstrap ($B = 2,500$ resamples, seed 42) on mAP, nDCG@10, and Recall@5.
- **Multiplicity Correction:** Holm-Bonferroni correction across retrieval metrics.

### Family 5: Generative RAG Factuality & Abstention
- **Primary Hypothesis $H_{5,1}$:** Evidence-Constrained RAG (Config D) significantly reduces unsupported claim rates compared to unconstrained cited RAG (Config C).
- **Secondary Hypothesis $H_{5,2}$:** Config D achieves significantly higher abstention accuracy on out-of-corpus queries than Configs A, B, and C.
- **Statistical Test:** Fisher's exact test and two-proportion z-test on atomic claim support ratios ($59/69$ vs $68/88$) and unanswerable query abstention counts ($4/6$ vs $0/6$).

### Family 6: Explainability Localization Quality
- **Analysis Scope:** Pointing Game hit rates, energy mass inside ground-truth bounding boxes, and Adebayo parameter randomization spearman rank correlation.
- **Evaluation Standard:** Evaluate whether Grad-CAM heatmaps satisfy basic sanity checks (sensitivity to model weights) and whether localization proxies reflect genuine causal pathology detection or non-causal visual correlation.

### Family 7: End-to-End System Cascading Error Risk
- **Analysis Scope:** Empirical probability of error propagation:
  $$P(\text{False Clinical Impression in Report} \mid \text{Classifier Error}) = 1.0$$
- Evaluate the risk of generative language models fabricating evidence-supported explanations for incorrect upstream vision diagnoses.

---

## 3. General Statistical Methodology

1. **Bootstrap Parameters:** Exactly $B = 2,500$ bootstrap iterations using NumPy's `RandomState(42)`.
2. **Confidence Intervals:** Non-parametric percentile bootstrap confidence intervals $[q_{0.025}, q_{0.975}]$.
3. **Paired Structure:** All resamples draw paired indices $i \in \{1, \dots, N\}$, ensuring identical test cases are compared across models.
4. **Patient Clustering Note:** Where authentic patient identifiers exist (RSNA, Cohen, Sethy), patient-cluster resampling is conducted. For records lacking patient identifiers (`COVID-19 Radiography`), unclustered image-level resampling is documented as a lower-bound estimate of empirical uncertainty.
5. **Multiplicity Control:** Holm-Bonferroni step-down procedure:
   $$p_{(k)} \le \frac{\alpha}{m - k + 1}$$
6. **Classification of Claims:**
   - **Confirmatory:** Hypotheses specified in this plan before computation.
   - **Exploratory / Post-Hoc:** Any secondary subgroup or post-hoc observation.

---

## 4. Execution Authorization

This statistical analysis plan is formally locked. Execution of computational scripts will proceed strictly following these specifications.
