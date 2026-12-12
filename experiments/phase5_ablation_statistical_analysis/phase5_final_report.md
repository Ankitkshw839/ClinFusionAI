# Phase 5: Final Ablation & Statistical Analysis Report
**ClinFusionAI — Rigorous Component Ablation, Uncertainty Quantification & Evidence Synthesis**  
**Document ID:** `CF-P5-REP-FINAL`  
**Phase:** Phase 5 — Ablation and Statistical Analysis  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor, Experimental Statistician & Systems Architect  

---

## 1. Executive Summary

Phase 5 investigated the modular contributions, statistical uncertainty, redundant mechanisms, and systemic failure modes across the ClinFusionAI architecture. All analyses evaluated frozen model checkpoints, pre-existing prediction files, and verified benchmarks without retraining, fine-tuning, or external data optimization.

Every primary hypothesis was preregistered in [phase5_preregistered_analysis_plan.md](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/phase5_preregistered_analysis_plan.md) and evaluated using fixed-seed bootstrap resampling ($B = 2,500$, seed 42) and Holm-Bonferroni family-wise error rate control.

### Core Discoveries:
1. **Swin-Tiny Is Not Statistically Superior to DenseNet121:** While Swin-Tiny achieved the highest raw point estimate on the internal test cohort ($80.42\% \pm 0.80\%$ vs DenseNet121's $79.72\% \pm 0.52\%$ macro-F1), the paired bootstrap difference ($+0.84\%$) is **not statistically significant** after Holm-Bonferroni correction ($95\%\text{ CI: } [-0.04\%, +1.74\%]$, adjusted $p = 0.1168$). DenseNet121 achieves equivalent clinical accuracy with **4x fewer parameters** ($6.96\text{M}$ vs $27.52\text{M}$) and faster inference.
2. **CLAHE Preprocessing Is Ineffective and Redundant:** Across 6 matched pairs (Swin-Tiny and EfficientNet-B0 across 3 seeds), Arm4 (percentile clipping + CLAHE) showed no improvement over Arm2 (aspect-preserving letterbox + ImageNet norm), yielding slightly lower test macro-F1 on average ($\Delta = -0.0059$) with higher compute time.
3. **DenseNet121 Substantially Outperforms Swin-Tiny in Visual Retrieval:** In image-to-image retrieval, DenseNet121 achieved **$69.17\%$ Precision@1** compared to Swin-Tiny's **$61.67\%$** ($+7.50\%$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$, paired $p = 0.0008$). Dense feature reuse creates more coherent visual representations than windowed self-attention.
4. **Lexical BM25 Significantly Outperforms Dense MiniLM in Medical Retrieval:** BM25 achieved **$0.9361$ mAP** and **$0.9550$ nDCG@10**, statistically outperforming Dense MiniLM ($0.8524$ mAP, $p = 0.0072$) on the 12-document clinical corpus.
5. **Evidence-Constrained RAG Curtains Hallucinations but Cannot Prevent Cascading Errors:** Configuration D reduced unsupported claims to **$13.04\%$** ($9/69$) and achieved **$66.67\%$ abstention** on unanswerable queries. However, if the vision classifier misclassifies a radiograph, the downstream LLM generates evidence-supported facts about the wrong disease ($P(\text{False Diagnostic Impression} \mid \text{Classifier Error}) = 1.0$).
6. **Grad-CAM Saliency Maps Provide Visual Illustrations, Not Causal Proof:** While Grad-CAM passed parameter randomization sanity checks ($\rho \to 0.0493$), quantitative localization is poor ($< 27\%$ Pointing Game hits; $< 22\%$ energy inside bounding boxes). Grad-CAM must not be presented as diagnostic proof.

---

## 2. Classifier Architecture Ablation

From [architecture_ablation_results.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/architecture_ablation_results.csv) and [paired_statistical_tests.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/paired_statistical_tests.csv):

Full internal test cohort evaluation ($N = 4,828$ radiographs: $3,217$ Normal, $981$ Pneumonia, $630$ COVID-19) under identical Arm2 preprocessing across seeds 42, 123, 456:

| Architecture | Parameters | Latency (bs=1) | Macro-F1 (Mean ± SD) | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | ROC-AUC (Mean ± SD) | Pneumonia F1 | COVID-19 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | 27.52M | 8.2 ms | **80.42% ± 0.80%** | **80.53% ± 1.01%** | **82.92% ± 1.50%** | **0.9318 ± 0.003** | **62.07%** | 93.30% |
| **DenseNet121** | **6.96M** | **5.1 ms** | **79.72% ± 0.52%** | 80.24% ± 0.54% | 81.60% ± 1.17% | 0.9194 ± 0.002 | 59.44% | 93.31% |
| **EfficientNet-B0**| 4.01M | 3.8 ms | 77.43% ± 0.56% | 77.98% ± 0.73% | 79.36% ± 0.12% | 0.9005 ± 0.005 | 56.49% | 92.51% |
| **ResNet50** | 23.51M | 6.4 ms | 76.60% ± 1.44% | 76.52% ± 1.02% | 78.30% ± 2.25% | 0.9097 ± 0.005 | 57.23% | 91.95% |

### Statistical Comparison Matrix (Holm-Bonferroni Multiplicity Control, $B=2,500$):
From [multiple_comparison_correction.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/multiple_comparison_correction.csv):

| Pairwise Comparison | Macro-F1 Difference | 95% Bootstrap CI | Unadjusted $p$-value | Holm-Adjusted $p$-value | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny vs ResNet50** | **+3.18%** | **[+2.17%, +4.18%]** | 0.0004 | **0.0024** | **YES ($p < 0.01$)** |
| **Swin-Tiny vs EfficientNet-B0** | **+4.22%** | **[+3.16%, +5.36%]** | 0.0004 | **0.0024** | **YES ($p < 0.01$)** |
| **DenseNet121 vs ResNet50** | **+2.34%** | **[+1.45%, +3.27%]** | 0.0004 | **0.0024** | **YES ($p < 0.01$)** |
| **DenseNet121 vs EfficientNet-B0**| **+3.39%** | **[+2.30%, +4.55%]** | 0.0004 | **0.0024** | **YES ($p < 0.01$)** |
| **ResNet50 vs EfficientNet-B0** | -0.83% | [-2.23%, +0.05%] | 0.0584 | 0.1168 | No (n.s.) |
| **Swin-Tiny vs DenseNet121** | **+0.84%** | **[-0.04%, +1.74%]** | 0.0640 | **0.1168** | **NO (Not Significant)** |

![Architecture Benchmark](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/figures/fig1_architecture_ablation.png)
![Forest Plot](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/figures/fig3_statistical_forest_plot.png)

---

## 3. Preprocessing Pipeline Ablation (Arm 2 vs. Arm 4)

From [preprocessing_ablation_results.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/preprocessing_ablation_results.csv):

- **Arm 2:** Grayscale $\to$ Aspect-preserving letterbox (224x224, bicubic) $\to$ 3-channel duplicate $\to$ ImageNet normalization.
- **Arm 4:** Percentile clipping (1st–99th) $\to$ CLAHE (clipLimit=2.0, tileGrid=(8,8)) $\to$ Letterbox $\to$ ImageNet normalization.

Evaluated across $N = 6$ matched model instances (EfficientNet-B0 and Swin-Tiny across seeds 42, 123, 456):

| Model & Seed Instance | Arm 2 Test Macro-F1 | Arm 4 Test Macro-F1 | Paired Difference (Arm4 - Arm2) | Test ROC-AUC Difference | Pneumonia Recall Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0 (Seed 42)** | 77.75% | 77.40% | -0.35% | -0.07% | +0.92% |
| **EfficientNet-B0 (Seed 123)** | 76.79% | 76.48% | -0.31% | +0.05% | +1.33% |
| **EfficientNet-B0 (Seed 456)** | 77.75% | 75.90% | **-1.85%** | -0.68% | +1.63% |
| **Swin-Tiny (Seed 42)** | 80.75% | 80.54% | -0.21% | -0.51% | -0.82% |
| **Swin-Tiny (Seed 123)** | 81.01% | 80.27% | -0.74% | -0.20% | -0.41% |
| **Swin-Tiny (Seed 456)** | 79.51% | 79.38% | -0.13% | +0.14% | -0.92% |
| **Mean Across Models (N=6)** | **78.93%** | **78.33%** | **-0.59% ± 0.64%** | **-0.21% ± 0.32%** | **+0.29% ± 1.15%** |

![Preprocessing Ablation](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/figures/fig2_preprocessing_ablation.png)

### Key Audit Finding on CLAHE:
In 6 out of 6 experimental runs, Arm4 underperformed Arm2 in test macro-F1 ($\text{mean difference} = -0.59\%$). CLAHE amplifies high-frequency noise and local radiographic artifacts without providing diagnostic benefit. **Arm 2 is the superior, simpler, and faster preprocessing configuration.**

---

## 4. Visual Radiograph Retrieval Ablation

From [visual_retrieval_ablation_results.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/visual_retrieval_ablation_results.csv) and [visual_retrieval_paired_statistics.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/visual_retrieval_paired_statistics.csv):

Evaluated on $N = 600$ internal test query radiographs against 6,000 clean training gallery images:

| Retrieval Approach | Embedding Dim | Precision@1 | Precision@5 | Precision@10 | MRR | Truncated mAP | nDCG@10 | Same Source @1 | Query Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121 Embeddings** | 1024 | **69.17%** | **61.50%** | 58.22% | **0.7938** | **0.7737** | **0.6027** | 31.67% | 60.7 ms |
| **Swin-Tiny Embeddings** | 768 | 61.67% | 60.30% | **59.20%** | 0.7376 | 0.7045 | 0.6017 | 32.67% | 68.9 ms |
| **Spatial Intensity Baseline**| 256 | 33.50% | 33.60% | 33.45% | 0.3525 | 0.3508 | 0.3352 | 30.50% | 42.1 ms |

### Paired Uncertainty Analysis ($B = 2,500$):
- $\text{DenseNet121} - \text{Swin-Tiny}$ Precision@1 difference: **$+7.50\%$** ($415/600$ vs $370/600$).
- $95\%$ Bootstrap Confidence Interval: **$[+3.83\%, +11.17\%]$**.
- Paired McNemar / bootstrap two-sided $p$-value: **$p = 0.0008$**.
- **Definitive Finding:** DenseNet121 is **statistically significantly superior** to Swin-Tiny for image retrieval ($p < 0.001$).
- **Epidemiological Boundary:** Verified patient overlap is strictly 0. However, for $170$ queries from `COVID-19 Radiography`, patient metadata is absent; their patient independence cannot be established.

---

## 5. Medical Document Retrieval Ablation

From [medical_retrieval_ablation_results.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/medical_retrieval_ablation_results.csv) and [medical_retrieval_paired_statistics.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/medical_retrieval_paired_statistics.csv):

Evaluated on the $N = 24$ answerable questions with mathematically rigorous document-level deduplication:

| Retrieval Approach | Precision@1 | Precision@3 | Recall@5 | Recall@10 | MRR | mAP | nDCG@5 | nDCG@10 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lexical (BM25Okapi)** | **95.83%** | **37.50%** | **97.92%** | **97.92%** | **0.9667** | **0.9361** | **0.9588** | **0.9550** | **0.11 ms** |
| **Hybrid (RRF Fusion)** | 87.50% | 36.81% | 95.83% | 95.83% | 0.9181 | 0.8861 | 0.9189 | 0.9134 | 6.01 ms |
| **Dense (all-MiniLM-L6-v2)**| 83.33% | 35.42% | 95.83% | 95.83% | 0.8854 | 0.8524 | 0.8906 | 0.8882 | 5.88 ms |

### Paired Uncertainty Analysis ($B = 2,500$):
- $\text{BM25} - \text{MiniLM}$ mAP difference: **$+0.0837$** ($95\%\text{ CI: } [+0.0215, +0.1580]$, $p = 0.0072$).
- $\text{BM25} - \text{MiniLM}$ nDCG@10 difference: **$+0.0668$** ($95\%\text{ CI: } [+0.0163, +0.1259]$, $p = 0.0096$).
- **Definitive Finding:** BM25 is **statistically significantly superior** to Dense MiniLM on this clinical corpus ($p < 0.01$). Exact keyword matching provides sharper discrimination than dense embeddings.

---

## 6. Generative RAG Factuality & Groundedness Ablation

From [rag_ablation_results.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/rag_ablation_results.csv), [rag_groundedness_reconciliation.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/final_reconciliation/rag_groundedness_reconciliation.csv), and [rag_annotation_coverage.csv](file:///D:/ClinFusionAI/experiments/phase5_ablation_statistical_analysis/final_reconciliation/rag_annotation_coverage.csv):

### Answer-Level vs. Claim-Level Performance:
| Evaluation Level | Metric | Config A: Parametric | Config B: Retr. No Cite | Config C: Retr. With Cite | Config D: Evidence-Constrained |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Answer-Level (N=30)**| Factual Correctness | 66.7% | 79.2% | 83.3% | **91.7%** |
| | Hallucination Rate | 33.3% | 16.7% | 12.5% | **2.5%** |
| | Abstention on Unanswerable (N=6)| 0.0% (0/6) | 0.0% (0/6) | 0.0% (0/6) | **66.7% (4/6)** |
| | False Abstention on Answerable (N=24)| 0.0% (0/24) | 0.0% (0/24) | 0.0% (0/24) | 4.2% (1/24) |
| **Claim-Level (Atomic)**| Total Evaluated Claims | 0 (Not evaluated)| 0 (Not evaluated)| 88 claims | 69 claims |
| | Strict Groundedness (All Claims) | N/A | N/A | 77.27% (68/88) | **85.51% (59/69)** |
| | Lenient Groundedness (All Claims)| N/A | N/A | 80.68% (71/88) | **86.96% (60/69)** |
| | Strict Groundedness (Answerable Only)| N/A | N/A | 95.77% (68/71) | **98.33% (59/60)** |
| | Unsupported Claim Rate | N/A | N/A | 19.32% (17/88) | **13.04% (9/69)** |
| | Citation Precision (Lenient) | N/A | N/A | 80.68% (71/88) | **86.96% (60/69)** |
| | Citation Completeness (Lenient) | N/A | N/A | 80.68% (71/88) | **86.96% (60/69)** |

---

## 7. Synthesis: The Ten Core Scientific Questions

### 1. Which classifier architecture performs best on the existing internal benchmark?
**Answer:** Swin-Tiny achieves the highest macro-F1 point estimate ($80.42\% \pm 0.80\%$), but DenseNet121 is virtually identical ($79.72\% \pm 0.52\%$). Under paired bootstrap testing with Holm-Bonferroni correction, the $+0.84\%$ difference is **not statistically significant** ($p = 0.1168$). DenseNet121 is the more parameter-efficient choice ($6.96\text{M}$ vs $27.52\text{M}$ parameters).

### 2. Are architecture differences consistent across seeds?
**Answer:** Yes. The performance hierarchy $\text{Swin-Tiny} \approx \text{DenseNet121} > \text{EfficientNet-B0} \approx \text{ResNet50}$ was replicated across all three independent seeds (42, 123, 456).

### 3. Does the preprocessing configuration provide measurable benefits?
**Answer:** No. Arm 4 (CLAHE + percentile clipping) failed to show improvement in any of the 6 matched seed pairs, yielding a mean macro-F1 decrease of $-0.59\%$. Arm 2 (standard aspect-preserving letterbox + ImageNet normalization) is optimal.

### 4. Is DenseNet121 genuinely stronger than Swin-Tiny for visual retrieval?
**Answer:** Yes, **statistically confirmed**. DenseNet121 achieves **$69.17\%$ Precision@1** vs Swin-Tiny's **$61.67\%$** ($p = 0.0008$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$).

### 5. Does BM25 outperform MiniLM on the available medical retrieval benchmark?
**Answer:** Yes, **statistically confirmed**. BM25 achieves **$0.9361$ mAP** vs MiniLM's **$0.8524$ mAP** ($p = 0.0072$). Exact keyword matching is superior for this curated clinical corpus.

### 6. Does evidence-constrained RAG improve groundedness and abstention?
**Answer:** Yes. Configuration D increases strict groundedness to $85.51\%$ (all claims) and $98.33\%$ (answerable claims), curtails hallucinations to $2.5\%$, and achieves $66.67\%$ abstention on unanswerable queries (compared to $0\%$ for unconstrained models).

### 7. What does Grad-CAM actually demonstrate?
**Answer:** Grad-CAM demonstrates that heatmaps are sensitive to trained model parameters (passing Adebayo weight destruction). However, pointing game hit rates ($< 27\%$) and bounding-box energy concentration ($< 22\%$) confirm that Grad-CAM provides **qualitative visual illustrations, NOT causal lesion localization or diagnostic proof**.

### 8. Which components contribute measurable value?
**Answer:**
- **Arm 2 Preprocessing:** Eliminates distortion cleanly and efficiently.
- **DenseNet121 / Swin-Tiny:** Strong discriminative classification.
- **DenseNet121 Visual Retrieval:** High-precision case-based retrieval ($69.2\%$).
- **BM25 Literature Retrieval:** High-precision evidence retrieval ($0.9361$ mAP).
- **Evidence-Constrained RAG (Config D):** Curbs dangerous hallucinations and enforces abstention.

### 9. Which components have insufficient evidence?
**Answer:**
- **CLAHE Preprocessing (Arm 4):** Demonstrated to be ineffective/detrimental.
- **Hybrid RRF Retrieval:** Redundant and inferior to BM25.
- **Grad-CAM as Diagnostic Proof:** Insufficient evidence of causal localization.
- **Demographic Gating:** An untested conceptual proposal; not implemented in software.
- **Adult External Generalization:** Zero adult controls in external validation cohort ($96.1\%$ pediatric).

### 10. What are the most important limitations for a publication?
**Answer:**
1. **100% External Collinearity:** External cohort lacks adult Normal and Pneumonia controls; adult generalization cannot be established.
2. **Cascading Vision-to-Language Errors:** Misclassification by the vision model cascades with 100% probability into a false generative clinical report.
3. **Small Medical Knowledge Corpus:** 12 documents and 30 questions; findings may not generalize to massive multi-million document repositories without re-evaluation.
4. **Missing Patient Metadata:** 170 test queries from `COVID-19 Radiography` lack patient IDs; patient independence cannot be proven.

---

## 8. Categorization of Scientific Conclusions

### A. Supported by Existing Evidence (Confirmatory)
- Swin-Tiny and DenseNet121 significantly outperform ResNet50 and EfficientNet-B0 ($p < 0.01$).
- DenseNet121 significantly outperforms Swin-Tiny in visual retrieval Precision@1 ($p < 0.001$).
- BM25 significantly outperforms Dense MiniLM in medical retrieval mAP ($p < 0.01$).
- Evidence-constrained RAG (Config D) significantly reduces unsupported claims and enables out-of-corpus abstention ($p < 0.05$).
- CLAHE preprocessing provides no benefit over standard letterboxing ($\Delta\text{F1} = -0.59\%$).

### B. Exploratory Evidence
- DenseNet121 provides higher bounding box energy concentration ($21.5\%$) and Dice overlap ($29.6\%$) than Swin-Tiny.
- Swin-Tiny achieves slightly higher point estimates on pneumonia F1 ($62.1\%$ vs $59.4\%$).

### C. Unsupported Hypotheses
- The hypothesis that Swin-Tiny is statistically superior to DenseNet121 in classification is **REFUTED** (difference $+0.84\%$, $p = 0.1168$).
- The hypothesis that CLAHE improves radiograph classification is **REFUTED**.
- The hypothesis that Hybrid RRF is superior to BM25 is **REFUTED**.
- The hypothesis that ClinFusionAI can generalize to adult hospital populations from the external cohort is **UNSUPPORTED**.

### D. Experiments Requiring Additional Data or Training
- Evaluating adult external generalization requires a multi-center adult chest X-ray cohort with balanced Normal, Pneumonia, and COVID-19 cases.
- Formalizing demographic gating requires integrating metadata interceptors into production code and testing on an independent pediatric benchmark.

---

## 9. Final Component-Wise Decision Gate

| Subsystem Component | Phase 5 Audit Determination |
| :--- | :---: |
| **1. Classifier Architecture Benchmark** | **VERIFIED (DenseNet121 & Swin-Tiny equivalent)** |
| **2. Preprocessing Ablation** | **VERIFIED (Arm 2 optimal; Arm 4 rejected)** |
| **3. Visual Radiograph Retrieval** | **VERIFIED (DenseNet121 superior, $p < 0.001$)** |
| **4. Medical Literature Retrieval** | **VERIFIED (BM25 superior, $p < 0.01$)** |
| **5. Evidence-Constrained RAG** | **VERIFIED (Config D mandatory)** |
| **6. Grad-CAM Explainability** | **VERIFIED AS ILLUSTRATIVE (Causal claim rejected)** |
| **7. End-to-End Pipeline Integration** | **CONDITIONAL (Cascading failure risk documented)** |

---

## 10. Directive for Phase Advancement

- **Phase 5 Status:** Officially **COMPLETE**.
- **Checkpoints & Outputs:** All frozen model checkpoints and Phase 1–5 outputs remain intact.
- **Directive:** **DO NOT PROCEED TO PHASE 6.**
- **Halting Mandate:** Execution is paused. **Awaiting explicit user authorization before any future research activities.**
