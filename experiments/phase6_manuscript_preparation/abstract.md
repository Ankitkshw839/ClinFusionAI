# ClinFusionAI — Manuscript Titles and Structured Abstract

**Document ID:** `CF-P6-ABS-01`  
**Phase:** Phase 6.3 & 6.8 — Abstract and Title Selection  
**Date:** November 20, 2026  

---

## Proposed Manuscript Titles

1. **Title Option 1 (Recommended — Balanced & Methodological):**  
   *Empirical Audit of a Modular Chest Radiograph AI Pipeline: Architecture Parity, Retrieval Dynamics, and Downstream Cascading Errors Under Domain Shift*

2. **Title Option 2 (Systems & Generalization Focused):**  
   *Evaluating Integrated Classification, Visual Retrieval, and Evidence-Constrained RAG in Chest Radiography: Internal Capabilities and External Validation Limits*

3. **Title Option 3 (Critical / Diagnostic Reality Check):**  
   *Benchmarking CNNs, Vision Transformers, and Generative Reporting for Chest X-Ray Analysis: Multi-Component Performance and the Fragility of External Generalization*

*(Note: Titles avoiding any suggestion of clinical deployment, diagnostic validation, or hospital readiness.)*

---

## Structured Abstract

**Background:**  
Deep learning models for chest radiograph (CXR) interpretation are frequently evaluated as isolated classifiers on curated internal datasets, masking vulnerabilities associated with source-class confounding, shortcut learning, and error propagation when coupled with downstream generative reporting systems.

**Objective:**  
To conduct a comprehensive, multi-component empirical evaluation of an integrated CXR AI research pipeline—combining multi-class disease classification (Normal, Non-COVID Pneumonia, COVID-19), visual similarity retrieval, medical document retrieval, and evidence-constrained Retrieval-Augmented Generation (RAG)—and to rigorously evaluate its performance boundaries, explainability concordance, and generalization under locked external validation.

**Methods:**  
A multi-source cohort of 32,018 radiographs was reconstructed across four public repositories (Train: 21,676; Validation: 4,672; Internal Test: 4,828; Quarantined External: 842). Four deep architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) were benchmarked across three random seeds under aspect-preserving preprocessing. Downstream modules included FAISS-based visual retrieval (600 test queries against 6,000 gallery images), lexical (BM25) and dense (MiniLM) medical document retrieval across 24 clinical queries, and evidence-constrained LLM generation (Qwen2.5-1.5B) evaluated across 157 atomic propositions. Grad-CAM visual heatmaps were evaluated against 942 radiologist-annotated RSNA pneumonia bounding boxes and subjected to Adebayo parameter-randomization sanity checks. External validation was conducted on a locked cohort of 842 images.

**Results:**  
On the internal test cohort ($N=4,828$), Swin-Tiny achieved an aggregate macro-F1 of $80.42\% \pm 0.80\%$ and DenseNet121 achieved $79.72\% \pm 0.52\%$; the $+0.70\%$ mean difference was not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, paired Student's $t$ $p = 0.4402$). DenseNet121 required $4\times$ fewer parameters (6.96M vs 27.52M) and significantly outperformed Swin-Tiny in visual radiograph retrieval (Precision@1: $69.17\%$ vs $61.67\%$, difference $+7.50\%$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$, $p = 0.0008$). In medical retrieval, BM25 achieved superior mAP ($0.9361$ vs $0.8524$, $p = 0.0408$) on exact clinical headings. In generative reporting, evidence-constrained prompting reduced unsupported atomic claims to $13.04\%$ with $66.67\%$ abstention on unanswerable queries. However, Grad-CAM pointing game hit rates were only $26.11\%$ (Swin) and $22.19\%$ (DenseNet), with $>73\%$ of peaks falling outside radiologist annotations. Furthermore, upstream classification errors unconditionally propagated into downstream generative reports. Critically, external validation failed catastrophically: accuracy collapsed to $38.12\%$ for Swin-Tiny and $30.64\%$ for DenseNet121 (macro-F1: $32.64\%$ and $26.04\%$), driven by unmodeled domain shift, pediatric anatomical divergence, and perfect demographic-source confounding.

**Conclusion:**  
While modular AI pipelines can successfully harmonize internal classification, visual retrieval, and evidence-grounded textual drafting, architectural complexity (vision transformers) does not guarantee superiority over efficient CNN baselines. The severe external validation collapse and downstream error-cascading risks demonstrate that multi-component CXR AI systems remain fragile research prototypes that are not ready for clinical deployment.

**Keywords:** Chest radiography; Deep learning; Vision transformers; DenseNet; Content-based image retrieval; Retrieval-augmented generation; Explainability; Domain shift; External validation failure.
