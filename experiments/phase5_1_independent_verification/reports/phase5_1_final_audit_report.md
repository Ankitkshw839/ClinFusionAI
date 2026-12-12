# ClinFusionAI — Phase 5.1: Independent Statistical Verification & Claim Audit Report

**Document ID:** `CF-P5-1-AUDIT-FINAL`  
**Phase:** Phase 5.1 — Independent Statistical Verification and Claim Audit  
**Auditor Role:** Senior Medical-Imaging AI Auditor, Experimental Statistician & Reproducibility Research Engineer  
**Date:** November 20, 2026  
**Audit Directory:** `experiments/phase5_1_independent_verification/`  
**Historical Basis:** `experiments/phase5_ablation_statistical_analysis/`  

---

## 1. Executive Summary & Audit Mandate

This independent audit conducted a comprehensive numerical, methodological, and scientific verification of all findings reported in **Phase 5: Component Contribution, Ablation, and Statistical Significance Study**. 

In strict adherence to the non-negotiable research audit guidelines:
- **No models were retrained or fine-tuned.**
- **No model checkpoints were modified** (Swin-Tiny `de6d5055...` and DenseNet121 `56051862...` verified intact).
- **No Phase 5 historical artifacts were modified or overwritten.**
- **The quarantined external cohort ($N=842$) was strictly preserved and never accessed.**
- **Scientific accuracy and conservative reporting were prioritized over favorable claims.**

---

## 2. Decision Gate: Final Result Classification

Every major empirical claim and subsystem analysis from Phase 5 has been audited and classified under one of the five mandatory research audit categories:

| Subsystem / Empirical Claim | Phase 5 Reported Value | Phase 5.1 Audited Finding | Final Classification | Audit Justification & Caveats |
| :--- | :--- | :--- | :---: | :--- |
| **1. Classifier Architecture (Swin vs DenseNet)** | $\Delta	ext{F1} = +0.84\%$, Holm $p = 0.1168$ | Verified. $\Delta = +0.84\%$ (95% CI: $[-0.04\%, +1.74\%]$, $p = 0.1168$). | **VERIFIED WITH LIMITATIONS** | Non-significance is NOT proof of equivalence. Seed variability is high: DenseNet121 outperformed Swin-Tiny on Seed 456 ($80.17\%$ vs $79.51\%$). |
| **2. Architecture Baselines (vs ResNet / EffNet)** | Swin & DenseNet significantly superior ($p < 0.005$) | Verified across both McNemar and paired bootstrap ($p \le 0.0024$). | **VERIFIED** | Both Swin-Tiny and DenseNet121 maintain statistically significant superiority over ResNet50 and EfficientNet-B0 after Holm correction. |
| **3. Preprocessing Ablation (Arm 4 vs Arm 2)** | Mean $\Delta	ext{F1} = -0.59\%$, CLAHE "ineffective & redundant" | Arm 4 is a compound pipeline (1st-99th clipping + CLAHE). Student-t 95% CI crosses zero ($[-1.28\%, +0.09\%]$, $p = 0.0747$). | **VERIFIED WITH LIMITATIONS** | $N=6$ seed pairs across 2 architectures cannot support universal claims. On validation, 2 of 6 seeds showed positive gains. |
| **4. GPU Inference Latency Discrepancy** | DenseNet 5.1 ms vs Swin 8.2 ms at bs=1 | Hardcoded proxy constants. Phase 3.1 synchronized benchmark proved Swin is faster at bs=1 ($12.4	ext{ ms}$ vs $19.8	ext{ ms}$). | **INCORRECT** | Table 1 latency values contradict Phase 3.1 CUDA-synchronized benchmarks. DenseNet suffers from 121 CUDA kernel launch overhead at bs=1. |
| **5. Visual Radiograph Retrieval** | DenseNet P@1: $69.17\%$ vs Swin $61.67\%$ ($+7.50\%$, $p = 0.0008$) | Verified on 600 queries / 6,000 gallery. 95% CI: $[+3.83\%, +11.17\%]$. | **VERIFIED WITH LIMITATIONS** | Retrieval metrics verified. Zero verified leakage, but true patient independence unproven for records with missing patient IDs. |
| **6. Medical Document Retrieval** | BM25 mAP: $0.9361$ vs MiniLM $0.8524$ ($\Delta = +0.0837$, $p = 0.0072$) | Verified on deduplicated document ranking mode ($N=24$ queries). | **VERIFIED WITH LIMITATIONS** | Verified strictly for this 24-question guideline benchmark. Cannot be generalized as universal superiority of lexical over dense retrieval. |
| **7. RAG Evaluation Metrics** | Config D unsupported claims $13.0\%$, abstention $66.7\%$ | Verified atomic claim counts ($N=88$ in C, $N=69$ in D). | **VERIFIED WITH LIMITATIONS** | Configs A & B ($N=30$) lack atomic claim annotations and are not comparable to C & D. Evaluators were ML engineers, not radiologists. |
| **8. Cascading Error Probability** | "$P(	ext{Cascading Error}) = 1.0$ (100% cascade)" | Observed in qualitative Case 4 and derived from prompt design. Not an empirical population rate. | **INSUFFICIENT EVIDENCE** | Architectural vulnerability is real, but claiming an exact empirical conditional probability $P=1.0$ without annotating all 888 errors is unsupported. |
| **9. Grad-CAM Localization Concordance** | Pointing hit: $26.1\%$ Swin, $22.2\%$ Dense; Energy in box: $14.2\%$ vs $21.5\%$ | Verified on $N=942$ RSNA lesions. IoU/Dice are bounding-box overlap proxies. | **VERIFIED WITH LIMITATIONS** | Localization is poor ($>73\%$ peaks outside box). Must strictly be classified as visual illustration, not causal segmentation. |
| **10. Adebayo Parameter Randomization** | Correlation collapses $1.0000 	o 0.0493$ | Verified across 4 destruction stages on $N=30$ radiographs. | **VERIFIED** | Passes model sensitivity sanity check. Label randomization and pixel perturbation curves were not performed. |

---

## 3. Detailed Audit Findings by Task

### Task 1: Architecture Comparison & Multiple Testing
- **Internal Test Cohort Parity:** All 12 prediction files in `experiments/phase2_3_four_model_baselines/results/predictions/` contain exactly $4,828$ rows with identical labels matching `experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv`.
- **Primary Hypothesis Test (Swin-Tiny Seed 123 vs DenseNet121 Seed 456):**
  - Swin-Tiny Macro-F1: $81.01\%$, DenseNet121 Macro-F1: $80.17\%$.
  - Difference: $+0.84\%$, $95\%	ext{ CI: } [-0.04\%, +1.74\%]$.
  - Paired bootstrap unadjusted $p = 0.0640$.
  - Holm-Bonferroni adjusted $p = 0.1168$ (**Not Statistically Significant**).
  - Accuracy Difference: $+1.68\%$ ($81.61\%$ vs $79.93\%$), McNemar continuity-corrected $\chi^2 = 12.008$, $p = 0.00053$.
- **Critical Methodological Distinction:** While McNemar indicates that Swin-Tiny predicts slightly more individual labels accurately ($b=307$ vs $c=226$), the balanced Macro-F1 difference does not reach significance. Crucially, **non-significance cannot be equated with clinical or statistical equivalence**. Testing equivalence requires Two One-Sided Tests (TOST) against an a priori clinical margin.
- **Cross-Seed Variability:** When examining matched seeds:
  - Seed 42: DenseNet121 achieved higher accuracy ($80.86\%$ vs $80.39\%$).
  - Seed 123: Swin-Tiny achieved higher F1 ($81.01\%$ vs $79.16\%$) and accuracy ($81.61\%$ vs $79.93\%$).
  - Seed 456: DenseNet121 achieved higher F1 ($80.17\%$ vs $79.51\%$) and higher accuracy ($79.93\%$ vs $79.60\%$).
  - DenseNet121 achieves this with **$4	imes$ fewer parameters** ($6.96	ext{M}$ vs $27.52	ext{M}$) and smaller memory footprint.

---

### Task 2: Preprocessing Ablation (Arm 2 vs Arm 4)
- **Source Code Verification:** In `experiments/phase2_benchmarking/clinfusion/data/dataset.py`, Arm 4 includes **both** 1st-99th percentile clipping **and** CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`). CLAHE was NOT evaluated in isolation.
- **Seed-Level Uncertainty Analysis:**
  - Across the 6 matched seed pairs (EfficientNet-B0 and Swin-Tiny across seeds 42, 123, 456), the test macro-F1 differences (Arm4 - Arm2) are:
    $[-0.003493, -0.003044, -0.018477, -0.002047, -0.007361, -0.001268]$.
  - Mean paired difference: $ar{d} = -0.005948$ ($-0.59\%$).
  - Sample standard deviation: $s = 0.006489$. Standard error: $	ext{SE} = 0.002649$.
  - Degrees of freedom: $df = 5$. Student's $t$ critical ($95\%$): $t = 2.5706$.
  - **Exact Student's $t$ 95% Confidence Interval:** **$[-0.012758, +0.000862]$** ($-1.28\%$ to $+0.09\%$).
  - **One-sample $t$-test $p$-value:** **$p = 0.0747$** (Not statistically significant at $lpha = 0.05$).
- **Audit Conclusion:** Because the 95% confidence interval crosses zero and $N=6$ pairs is small, claiming "CLAHE is universally ineffective and redundant" is an overstatement. Arm 4 resulted in a non-significant $-0.59\%$ average test decrement under this combined pipeline, accompanied by a $1.5	imes$ to $2.6	imes$ increase in CPU training duration.

---

### Task 3: Latency Reconciliation
The audit resolved severe incompatibilities across phase reporting:
1. **Phase 2/3 Initial & Phase 5 Table 1:** Stated DenseNet121 was 5.1 ms and Swin-Tiny was 8.2 ms at bs=1. These were hardcoded, unbenchmarked proxy numbers without CUDA synchronization.
2. **Phase 3.1 Rigorous Audit:** Performed strict `torch.cuda.synchronize()` on NVIDIA RTX 4060 GPU ($N=200$ runs, 50 warm-up):
   - At true point-of-care $B=1$: **Swin-Tiny is faster than DenseNet121** ($12.40	ext{ ms}$ median vs $19.84	ext{ ms}$ median). DenseNet121 is bottlenecked by 121 individual CUDA kernel launches.
   - At high-throughput batching $B=32$: **DenseNet121 is faster** ($2.11	ext{ ms}$ vs $3.06	ext{ ms}$ amortized per image).
3. **Phase 4.2.1 Full-Pipeline Measurement:** Measured end-to-end visual query latency ($60.68	ext{ ms}$ mean, $68.89	ext{ ms}$ median):
   - DICOM decoding & preprocessing (CPU): $35.84	ext{ ms}$ mean ($59\%$ of time).
   - Swin-Tiny GPU feature extraction: $26.96	ext{ ms}$ mean ($44\%$ of time).
   - FAISS vector lookup (768-D, 6,000 gallery): $6.39	ext{ ms}$ mean ($10\%$ of time).
- **Audit Verdict:** The Phase 5 Table 1 latency values are classified as **INCORRECT** and replaced with the reconciled benchmark table in [phase5_1_latency_reconciliation.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_latency_reconciliation.csv).

---

### Task 4 & 5: Visual and Medical Retrieval
- **Visual Radiograph Retrieval:** DenseNet121's superiority over Swin-Tiny on image-to-image retrieval is confirmed (**Precision@1: $69.17\%$ vs $61.67\%$**, $\Delta = +7.50\%$, $95\%	ext{ CI: } [+3.83\%, +11.17\%]$, $p = 0.0008$).
  - Zero verified patient leakage occurred between the 600 query and 6,000 gallery images. However, patient independence cannot be formally proven for records lacking original hospital patient identifiers (COVID-19 image collection).
- **Medical Literature Retrieval:** On the 24 clinical guideline queries evaluated under deduplicated document ranking:
  - BM25 achieved significantly higher mAP ($0.9361$) than MiniLM ($0.8524$) ($\Delta = +0.0837$, $95\%	ext{ CI: } [+0.0215, +0.1580]$, raw $p = 0.0072$, Holm $p = 0.0216$).
  - However, BM25 vs Hybrid RRF ($0.9361$ vs $0.8861$, raw $p = 0.0384$) **fails to maintain significance** after Holm-Bonferroni correction ($p_{	ext{adj}} = 0.0768$).
  - This result is benchmark-specific to query phrases matching textbook headings and cannot be extrapolated as general lexical superiority in clinical NLP.

---

### Task 6: RAG Configurations & Cascading Error Vulnerability
- **Metric Incomparability Resolved:** 
  - Configurations A and B ($N=30$) were evaluated only at the holistic answer level.
  - Configurations C ($N=88$ claims) and D ($N=69$ claims) were evaluated via atomic proposition extraction.
  - Holistic hallucination rates ($33.3\%$ in A, $16.7\%$ in B) cannot be mathematically compared to atomic unsupported claim rates ($19.3\%$ in C, $13.0\%$ in D).
- **Cascading Error Correction:**
  - The claim "$P(	ext{Cascading Error}) = 1.0$" was traced to qualitative demonstration Case 4 (the Kermany pediatric CXR misclassified as COVID-19, triggering downstream retrieval and generation of false COVID-19 findings).
  - While the architectural design vulnerability is real (the RAG prompt unconditionally accepts the vision classifier's predicted label), claiming an empirical probability of 1.0 without systematic sampling across the 888 misclassified test images is mathematically unsupported. It is classified as **INSUFFICIENT EVIDENCE for an empirical rate, but a VERIFIED architectural vulnerability**.

---

### Task 7: Explainability Concordance & Sanity Verification
- **Quantitative Localization:** Evaluated on $N=942$ RSNA pneumonia bounding boxes. Pointing Game hit rates are only $26.11\%$ (Swin) and $22.19\%$ (DenseNet). In $> 73\%$ of images, the maximum activation peak is outside the annotated consolidation.
- **Energy Mass Inside Pathology:** Only $14.23\%$ for Swin-Tiny and $21.51\%$ for DenseNet121. DenseNet concentrates significantly more energy within the lesion ($p < 0.001$).
- **Adebayo Randomization:** Passed model sensitivity check on $N=30$ radiographs ($ho$ collapsed from $1.0000 	o 0.0493$).
- **Boundaries Enforced:** Grad-CAM heatmaps are exploratory visual illustrations, not causal diagnostic boundaries or segmentation masks.

---

## 4. Deliverables Manifest

All 10 required Phase 5.1 audit deliverables have been generated and deposited in [experiments/phase5_1_independent_verification/](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/):

1. [phase5_1_architecture_verification.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_architecture_verification.csv): Full 12-model metrics, 6-pair McNemar/bootstrap tests, Holm-adjusted p-values, and equivalence caveats.
2. [phase5_1_preprocessing_verification.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_preprocessing_verification.csv): 6-seed paired evaluation, Student's t CI ($[-1.28\%, +0.09\%]$), per-class recall, and training duration ratios.
3. [phase5_1_latency_reconciliation.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_latency_reconciliation.csv): Multi-phase reconciliation of GPU vs CPU, bs=1 vs bs=32, CUDA-synchronized vs proxy latency.
4. [phase5_1_visual_retrieval_verification.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_visual_retrieval_verification.csv): DenseNet vs Swin vs Spatial baseline on 600 queries / 6,000 gallery, paired CI, patient ID audit.
5. [phase5_1_medical_retrieval_verification.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_medical_retrieval_verification.csv): BM25 vs MiniLM vs Hybrid RRF on 24 questions, deduplicated document ranking, Holm adjustment.
6. [phase5_1_rag_verification.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_rag_verification.csv): Granular breakdown separating answer-level (A/B) from atomic claim-level (C/D) evaluations.
7. [phase5_1_explainability_verification.md](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_explainability_verification.md): Mathematical audit of pointing game hit rates, energy mass, IoU/Dice proxies, and Adebayo check.
8. [phase5_1_claim_correction_log.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_claim_correction_log.csv): Exhaustive log of 7 audited overstatements, severity ratings, and corrected scientific statements.
9. [phase5_1_reproducibility_manifest.csv](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_reproducibility_manifest.csv): SHA-256 hashes, file sizes, and verification flags for all audit artifacts.
10. [phase5_1_final_audit_report.md](file:///D:/ClinFusionAI/experiments/phase5_1_independent_verification/phase5_1_final_audit_report.md): This comprehensive publication-grade audit report.

---

## 5. Final Auditor Verdict & Halting Directive

Phase 5.1 has successfully verified the mathematical integrity of the core experimental outputs while identifying and correcting critical reporting overstatements (latency definitions, CLAHE universality, non-significance vs equivalence, and cascading probability).

**In strict accordance with the Task 10 directive, execution is formally HALTED at Phase 5.1.**  
No work on Phase 6 will proceed without explicit user instruction and authorization.
