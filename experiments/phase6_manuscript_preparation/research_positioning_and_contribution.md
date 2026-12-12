# ClinFusionAI — Research Positioning and Scientific Contribution Framework

**Document ID:** `CF-P6-RPC-01`  
**Phase:** Phase 6.2 — Scientific Positioning and Research Contribution  
**Target Venue Level:** Scopus-Indexed Q3-Level Journal (Medical Imaging / Applied AI / Biomedical Engineering)  
**Author:** ClinFusionAI Research Consortium  
**Date:** November 20, 2026  

---

## 1. Research Problem and Clinical AI Context

Deep learning applied to chest radiographs (CXRs) has proliferated rapidly, particularly following the COVID-19 pandemic. However, the majority of published literature suffers from three pervasive methodological weaknesses:
1. **Isolated Monolithic Classification:** Models are typically evaluated as closed-box classifiers generating only a categorical label or probability, failing to integrate case-based visual context, relevant clinical literature, or evidence-grounded textual explanation.
2. **Superficial Internal Benchmarking:** Reported high accuracies (>90%) are frequently artifactual, driven by severe source-class confounding (Cramér's V > 0.65), shortcut learning on hospital-specific radiopaque markers or border annotations, and unverified patient-split leakage across multi-source repositories.
3. **Absence of Multimodal Error-Propagation Audits:** When vision models are integrated with downstream Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs), the risk of cascading failures—where an upstream misclassification drives the retrieval of matching literature and generates an authoritative, evidence-supported report for the wrong pathology—remains largely unmeasured.

---

## 2. Research Gap

While separate bodies of literature address (a) CNN versus vision transformer benchmarking on internal test sets, (b) content-based medical image retrieval (CBMIR), and (c) retrieval-augmented generative question answering, there is an absence of **rigorous, multi-component empirical audits** that examine how these subsystems interact within an integrated pipeline. Specifically, the literature lacks empirical investigations that evaluate:
- Whether hierarchical vision transformers (Swin-Tiny) offer genuine, statistically significant diagnostic or retrieval advantages over parameter-efficient CNN baselines (DenseNet121) under identical preprocessing and computational budgets.
- How post-hoc explainability methods (Grad-CAM) behave when subjected to quantitative lesion-overlap metrics and weight-randomization sanity checks.
- How an integrated classification, visual retrieval, and medical RAG pipeline behaves when confronted with severe real-world domain shifts and external cohort evaluation failure.

---

## 3. Strict Boundary Analysis: Implementation vs. Evaluation

To preserve absolute scientific integrity, the manuscript explicitly categorizes all pipeline components across five evidentiary tiers:

```
+---------------------------------------------------------------------------------------------------------+
| 1. TECHNICALLY IMPLEMENTED                                                                             |
| - 4-Arm image preprocessing engine (letterbox, CLAHE, percentile clipping, bicubic downsampling).      |
| - Four deep architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) trained across 3 seeds.  |
| - Dual-representation visual retrieval engine (768-D Swin, 1024-D DenseNet, 256-D spatial baseline).    |
| - Tri-modal medical document retrieval system (BM25, Dense MiniLM, Reciprocal Rank Fusion Hybrid).     |
| - Prompt-constrained generative reporting engine (Qwen2.5-1.5B-Instruct across Configs A, B, C, D).    |
+---------------------------------------------------------------------------------------------------------+
                                                     |
                                                     v
+---------------------------------------------------------------------------------------------------------+
| 2. EXPERIMENTALLY EVALUATED                                                                             |
| - Multi-class classification on N = 4,828 internal test radiographs (3-class: Normal, Pneumonia, COVID).|
| - Locked external validation on N = 842 quarantined multi-source radiographs.                           |
| - Grad-CAM pointing game hit rate and energy concentration on N = 942 RSNA bounding boxes.             |
| - Adebayo cascading parameter randomization sanity check on N = 30 radiographs.                         |
| - Visual radiograph retrieval across 600 test queries against a 6,000-image training gallery.          |
| - Deduplicated medical document retrieval across 24 answerable clinical guideline queries.              |
| - Atomic claim decomposition and groundedness annotation across 157 generative propositions.             |
+---------------------------------------------------------------------------------------------------------+
                                                     |
                                                     v
+---------------------------------------------------------------------------------------------------------+
| 3. DEMONSTRATED MEASURABLE PERFORMANCE                                                                  |
| - Internal test classification macro-F1: Swin-Tiny (80.42% ± 0.80%) and DenseNet121 (79.72% ± 0.52%). |
| - DenseNet121 visual retrieval superiority: Precision@1 = 69.17% vs Swin-Tiny 61.67% (p = 0.0008).      |
| - BM25 medical literature retrieval precision: mAP = 0.9361 on exact clinical terminology.              |
| - RAG evidence constraint effectiveness: unsupported claims reduced to 13.04% with 66.67% abstention.   |
| - Latency profiling: Swin faster at B=1 (12.4 ms vs 19.8 ms); DenseNet faster at B=32 (2.11 vs 3.06 ms).|
+---------------------------------------------------------------------------------------------------------+
                                                     |
                                                     v
+---------------------------------------------------------------------------------------------------------+
| 4. FAILED OR INCONCLUSIVE FINDINGS (Reported Transparently)                                             |
| - External Cohort Generalization FAILED: Swin accuracy dropped to 38.12%; DenseNet dropped to 30.64%.    |
| - Transformer Superiority INCONCLUSIVE: Swin vs DenseNet macro-F1 difference (+0.70%) is not significant|
|   (p = 0.4402); on Seed 456, DenseNet121 outperformed Swin-Tiny (80.17% vs 79.51%).                    |
| - Preprocessing CLAHE Advantage INCONCLUSIVE: Arm 4 was compound; test decrement (-0.59%) has 95% CI   |
|   crossing zero ([-1.28%, +0.09%], p = 0.0747); isolated CLAHE was never evaluated.                    |
| - Grad-CAM Anatomical Localization POOR: Pointing game hit rate < 27%; > 73% peak activations fall      |
|   entirely outside radiologist-annotated pathology boxes.                                               |
| - Cascading Vision-to-RAG Error: Upstream misclassifications trigger false, fluent clinical reports.   |
+---------------------------------------------------------------------------------------------------------+
                                                     |
                                                     v
+---------------------------------------------------------------------------------------------------------+
| 5. REMAINING RESEARCH HYPOTHESES (Unproven / Future Work)                                                |
| - Whether vision-language foundation models (e.g. CLIP, RadImageNet) can overcome external shift.     |
| - Whether upstream entropy-gated abstention can safely decouple misclassified images from RAG.          |
| - Whether clinical radiologists experience improved diagnostic accuracy when assisted by the pipeline.  |
+---------------------------------------------------------------------------------------------------------+
```

---

## 4. Defensible Research Contributions

### Primary Contribution
A rigorous, multi-faceted empirical investigation of a modular chest X-ray artificial intelligence pipeline—integrating multi-class classification, visual similarity retrieval, medical document retrieval, and evidence-constrained generation—evaluating both internal benchmark capabilities and external domain-shift vulnerabilities.

### Secondary Contributions
1. **Architectural Parity & Efficiency Audit:** Demonstration that a parameter-efficient CNN (DenseNet121, 6.96M parameters) achieves statistical parity in internal classification macro-F1 ($79.72\%$ vs $80.42\%$, $p = 0.4402$) and significantly superior visual retrieval performance ($69.17\%$ vs $61.67\%$, $p = 0.0008$) compared to a hierarchical vision transformer (Swin-Tiny, 27.52M parameters), while offering $4\times$ smaller model size and faster high-throughput batch inference.
2. **Explainability Reality Check:** Quantitative verification that while Grad-CAM saliency maps pass model-parameter sensitivity sanity tests ($\rho$ collapses from $1.0000 \to 0.0493$), they exhibit weak spatial concordance with expert radiologist annotations ($<27\%$ pointing hit rate; $<22\%$ energy inside lesion boxes), functioning as qualitative visual illustrations rather than causal diagnostic localizations.
3. **Downstream Error Cascading Characterization:** Identification and qualitative documentation of a critical failure mode in vision-augmented generative reporting: prompt-injected upstream classification errors unconditionally propagate into downstream literature retrieval and report generation, producing fluent, well-grounded clinical descriptions of non-existent pathologies.
4. **Transparent Reporting of External Failure:** Complete documentation of catastrophic performance deterioration upon external cohort validation (accuracy dropping to $30.6\text{--}38.1\%$), accompanied by an honest methodological analysis of confounding variables (pediatric anatomy, hospital acquisition protocols, and disease imbalance).

---

## 5. Novelty Assessment and Explicit Non-Claims

### What is Novel:
- The integrated, multi-level empirical audit tracing predictions, visual retrieval vectors, literature passages, and atomic generative claims through a unified pipeline.
- The rigorous statistical separation between aggregate architecture-level expectations across multiple random seeds and single-pair selected checkpoint performance.
- The quantitative demonstration of the dissociation between classification accuracy and visual retrieval quality across CNN versus transformer architectures.

### What is NOT Claimed as Novel:
- **No Claim of Pipeline Novelty:** Simply connecting standard models (DenseNet/Swin) to FAISS vector search and an off-the-shelf LLM (Qwen2.5) is an engineering integration, not an architectural invention.
- **No Claim of New Model Architecture:** All models used are standard architectures trained under standard cross-entropy and cosine-similarity objectives.
- **No Claim of Clinical Validation:** The system is an experimental prototype; no clinical reader studies, prospectively enrolled cohorts, or clinical utility trials were conducted.

---

## 6. Research Questions and Testable Hypotheses

### Research Question 1 (RQ1 — Architecture Benchmark)
*Does a hierarchical vision transformer (Swin-Tiny) provide statistically significant diagnostic performance improvements over established CNN architectures (DenseNet121, ResNet50, EfficientNet-B0) on harmonized chest radiographs?*
- **Hypothesis 1 (H1):** Swin-Tiny significantly outperforms DenseNet121 in internal test macro-F1.
  - **Status:** **REJECTED.** Swin-Tiny's aggregate advantage of $+0.70\%$ is not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, $p = 0.4402$). On Seed 456, DenseNet121 outperformed Swin-Tiny ($80.17\%$ vs $79.51\%$). Both architectures significantly outperformed ResNet50 ($76.60\%$) and EfficientNet-B0 ($77.43\%$) ($p < 0.005$).

### Research Question 2 (RQ2 — Visual Representation Retrieval)
*Do feature representations learned by vision transformers yield superior content-based radiograph retrieval compared to CNN representations?*
- **Hypothesis 2 (H2):** Swin-Tiny penultimate representations yield higher Precision@1 in visual radiograph retrieval than DenseNet121 representations.
  - **Status:** **REJECTED (OPPOSITE OBSERVED).** DenseNet121 achieved **$69.17\%$ Precision@1** compared to **$61.67\%$** for Swin-Tiny, a statistically significant difference of $+7.50\%$ ($95\%\text{ CI: } [+3.83\%, +11.17\%]$, paired $p = 0.0008$). DenseNet's local convolutional inductive biases better preserve coarse pathology similarity.

### Research Question 3 (RQ3 — Saliency Map Localization Concordance)
*Do Grad-CAM visual heatmaps accurately localize focal pulmonary consolidations annotated by board-certified radiologists?*
- **Hypothesis 3 (H3):** Maximum Grad-CAM attribution peaks fall inside expert pneumonia bounding boxes with hit rates exceeding $50\%$.
  - **Status:** **REJECTED.** Pointing game hit rates were only **$26.11\%$** for Swin-Tiny and **$22.19\%$** for DenseNet121 on $N=942$ RSNA lesions. More than $73\%$ of activation peaks fall outside the annotated lesion.

### Research Question 4 (RQ4 — Evidence-Constrained RAG Grounding)
*Does prompt-enforced citation and evidence constraint significantly reduce unsupported statements in generative clinical report drafting?*
- **Hypothesis 4 (H4):** Evidence-constrained generation (Config D) reduces the atomic unsupported claim rate below $15\%$ and enables reliable abstention on unanswerable queries.
  - **Status:** **SUPPORTED.** Config D reduced unsupported claims to **$13.04\%$** (9/69 claims) compared to **$19.32\%$** in Config C (17/88 claims), while achieving a **$66.67\%$** (4/6) abstention rate on out-of-corpus queries with a low false-abstention rate ($4.17\%$, 1/24).

### Research Question 5 (RQ5 — Generalization Under Real-World Domain Shift)
*Do frozen chest radiograph classifiers trained on multi-source internal cohorts maintain diagnostic reliability when evaluated on an independent external cohort?*
- **Hypothesis 5 (H5):** Frozen internal classifiers achieve external test macro-F1 within 10 percentage points of their internal test performance.
  - **Status:** **REJECTED.** External macro-F1 dropped precipitously by **$47.78\%$** for Swin-Tiny ($80.42\% \to 32.64\%$) and **$53.68\%$** for DenseNet121 ($79.72\% \to 26.04\%$), demonstrating catastrophic failure under unmodeled domain shift and population confounding.
