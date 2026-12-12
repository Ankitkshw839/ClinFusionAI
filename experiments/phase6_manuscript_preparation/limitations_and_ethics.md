# ClinFusionAI — Comprehensive Limitations, Failure Modes, and Ethical Framework

**Document ID:** `CF-P6-LIM-01`  
**Phase:** Phase 6.6 & 6.8 — Limitations and Ethical Considerations  
**Date:** November 20, 2026  

---

## 1. Technical, Experimental, and Methodological Limitations

This research investigation was conducted with explicit boundaries. To maintain scientific integrity and prevent overinterpretation, the primary limitations of the study are categorized below:

### A. Dataset Composition, Provenance, and Confounding
1. **Pervasive Source-Class Confounding:** The internal dataset (32,018 radiographs across four repositories) exhibits a high degree of statistical association between source hospital and diagnostic label (Cramér's $V = 0.6914$). A shallow ResNet-18 baseline trained to predict data source directly from raw pixels achieved $94.84\%$ accuracy. This establishes an unavoidable risk of shortcut learning, wherein neural networks exploit scanner-specific acquisition artifacts, radiopaque text labels, or lung cropping rather than genuine thoracic pathology.
2. **Missing Patient Identifiers & Unverifiable Independence:** While major institutional datasets (CheXpert, PadChest, RSNA) provide authentic anonymized patient identifiers enabling strict split isolation, public COVID-19 collections frequently omit original medical record numbers. Although bitwise exact deduplication confirmed zero exact image leakage across splits, true patient-level independence cannot be mathematically proven for records lacking valid identifiers.
3. **Severe Class Imbalance:** Normal radiographs constitute $65.6\%$ ($21,007/32,018$) of the corpus, whereas COVID-19 accounts for only $13.2\%$ ($4,236/32,018$), reflecting opportunistic public aggregation rather than real-world emergency or outpatient clinical prevalence.

### B. External Validation Cohort Deficiencies
4. **Severe Sample Size Asymmetry:** The quarantined external validation cohort ($N = 842$) is heavily dominated by pediatric cases ($N = 809$, $96.1\%$) drawn from Kermany et al. (Guangzhou Women and Children's Medical Center), with only $33$ COVID-19 cases ($3.9\%$) drawn from an adult web-based collection.
5. **Inadequate External COVID-19 Sample Size:** An external COVID-19 sample of $N = 33$ images is statistically underpowered to establish reliable sensitivity, specificity, or positive predictive value for pandemic surveillance.
6. **Perfect Demographic-Pathological Confounding:** In the external cohort, patient age group, disease class, and source repository are perfectly collinear:
   - $100\%$ of Normal cases ($304/304$) and $100\%$ of Pneumonia cases ($505/505$) are pediatric patients ($1\text{--}5$ years of age).
   - $100\%$ of COVID-19 cases ($33/33$) are adult patients.
   - Consequently, **an isolated, age-related causal explanation for model performance failure cannot be established**. The catastrophic drop in accuracy ($80.4\% \to 38.1\%$) is confounded across anatomical development, hospital acquisition hardware, geographical origin, and class imbalance.

### C. Training Budget and Optimization Scope
7. **Pilot Training Budget (Five Epochs):** All classification baselines were trained for a fixed five-epoch pilot budget. While validation macro-F1 plateaued, five epochs do not establish asymptotic convergence, and performance under extended schedules or alternative learning rate policies remains unmeasured.
8. **Limited Seed Sample ($N = 3$ Seeds):** Computational resources constrained training to three random initialization seeds per architecture ($42, 123, 456$). While cross-seed variability was quantified ($s = 0.52\%\text{--}1.44\%$), three seeds provide only two degrees of freedom ($df = 2$) for cross-seed Student's $t$-tests, widening confidence intervals.

### D. Explainability and Localization Constraints
9. **Weak Anatomical Localization Concordance:** On $N = 942$ radiologist-annotated pneumonia bounding boxes from the RSNA cohort, Grad-CAM pointing game hit rates were only $26.11\%$ (Swin-Tiny) and $22.19\%$ (DenseNet121). In over $73\%$ of cases, the maximum attribution peak fell entirely outside the true consolidation. Heatmap energy mass within the bounding box was only $14.23\%$ and $21.51\%$.
10. **Proxy Overlap vs. True Segmentation:** Thresholded CAM bounding-box overlap metrics (IoU proxy $13.6\text{--}18.8\%$; Dice proxy $22.3\text{--}29.6\%$) measure coarse overlap with rectangular annotations and must **never** be conflated with pixel-level anatomical segmentation.
11. **Absence of Comprehensive Sanity Protocols:** While Grad-CAM passed the Adebayo parameter-randomization sanity test, label-randomization tests and area-over-perturbation curves (AOPC) were not evaluated. Grad-CAM provides qualitative visual illustrations, not causal diagnostic boundaries.

### E. Retrieval, Generative RAG, and Evaluation Limits
12. **Curated, Small-Scale RAG Benchmark:** The medical document retrieval and generative reporting benchmark comprised only $24$ answerable and $6$ unanswerable clinical questions. Queries heavily emphasized textbook disease definitions, giving exact-match lexical retrieval (BM25) an artificial advantage over dense embeddings.
13. **Non-Radiologist Proposition Annotators:** Groundedness and unsupported claim annotations were performed by ML research engineers following structured rubrics, not board-certified thoracic radiologists. Clinical accuracy and subtle radiological nuances could not be evaluated.
14. **Unconditional Error Propagation (Cascading Failures):** The generative RAG prompt unconditionally injects the vision classifier's predicted label. If the vision model errs, the LLM retrieves matching literature and generates an authoritative, fluent report supporting the incorrect pathology (demonstrated in Case 4).

### F. Clinical Translation and Deployment Boundaries
15. **No Clinical Reader Studies:** No practicing radiologists, emergency physicians, or triage nurses evaluated the integrated system in a simulated or real clinical environment.
16. **No Prospective Validation:** The entire study is retrospective. The system has never been evaluated on consecutive, prospective clinical presentations.
17. **Zero Demonstrated Clinical Utility:** The study establishes computational feasibility and empirical vulnerability, but provides **zero evidence** of clinical diagnostic efficacy, diagnostic speedup, or patient outcome improvement.

---

## 2. Ethical Considerations and Safe Use Statement

### A. Statement on Intended Use
ClinFusionAI is an **experimental research prototype** designed solely for algorithmic investigation, architectural benchmarking, and multimodal error analysis. 
- It is **NOT** a medical device.
- It is **NOT** approved by the FDA, EMA, or any national health authority.
- It is **NOT INTENDED** for use in clinical diagnosis, triage, treatment planning, or patient management.

### B. High-Risk Automated Decision-Making Warnings
1. **Automation Bias Risk:** Because the LLM generates grammatically flawless, authoritative diagnostic impressions with inline citations, healthcare providers reviewing generated reports are subject to severe automation bias, potentially accepting erroneous findings without verifying raw radiograph pixels.
2. **Pediatric Contraindication:** Due to severe distribution shift, evaluating adult-trained classifiers on pediatric patients results in catastrophic misclassification ($>60\%$ error rate). Automated pediatric deployment is strictly contraindicated.
3. **Equitable Access and Representation:** Public datasets used in this study originate disproportionately from specific tertiary referral centers in North America, Europe, and East Asia. Model behavior on underrepresented demographic groups, low-resource field radiography, or patients with multiple overlapping chronic cardiopulmonary conditions remains uncharacterized.

### C. Open Science and Reproducibility Ethics
To uphold the highest standards of scientific reproducibility:
- All model checkpoints, prediction files, evaluation manifests, and statistical scripts are preserved with deterministic random seeds and SHA-256 hashes.
- Negative findings, external validation failure, and retracted claims are reported transparently without optimization or cosmetic smoothing.
