# Phase 5: End-to-End Component Contribution & Cascading Error Analysis
**ClinFusionAI — Multi-Modal Pipeline Integration & Vulnerability Audit**  
**Document ID:** `CF-P5-E2E-01`  
**Phase:** Phase 5 — Ablation and Statistical Analysis  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor & Systems Architect  

---

## 1. Executive Summary

This report analyzes the functional contributions, interdependencies, and failure propagation across the seven distinct modular stages of the ClinFusionAI architecture:
$$\text{Input CXR } X \xrightarrow{\text{Comp 1}} \tilde{X} \xrightarrow{\text{Comp 2}} \hat{y} \xrightarrow{\text{Comp 3}} \text{CAM} \ \Big| \ \tilde{X} \xrightarrow{\text{Comp 4}} \mathcal{R}_{\text{vis}} \ \Big| \ \hat{y} \xrightarrow{\text{Comp 5}} \mathcal{R}_{\text{lit}} \xrightarrow{\text{Comp 6}} \text{RAG LLM} \xrightarrow{\text{Comp 7}} \text{Report}$$

### Primary Architectural Finding: The Cascading Error Vulnerability
The generative language model (Component 6) conditions its clinical narrative directly on the vision classifier's predicted class label (Component 2). Consequently:
$$\mathbf{P(\text{False Diagnostic Impression in Final Report} \mid \text{Classifier Error}) = 1.00}$$
When the vision classifier misclassifies a radiograph, the downstream RAG system faithfully retrieves medical literature matching the **erroneous** disease label and generates a fluently written, evidence-supported report asserting that the patient has that incorrect pathology. **Generative RAG cannot autonomously repair or detect upstream vision misclassifications.**

---

## 2. Component-Wise Contribution & Limitation Matrix

| Component | Technical Implementation | Empirical Value & Contribution | Critical Limitation & Failure Mode | Scientific Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. CXR Preprocessing** | Aspect-preserving letterbox (224x224) + ImageNet normalization (Arm2) | Eliminates geometric distortion; standardizes dynamic range. Training runs reliably. | Percentile clipping + CLAHE (Arm4) showed no benefit ($\Delta\text{F1} = -0.0059$) and added compute overhead. | **VERIFIED (Arm2 is optimal)** |
| **2. Image Classifier** | Frozen Swin-Tiny (primary) & DenseNet121 (reference) | High discriminative accuracy on internal test ($80.5\%$ Swin, $80.2\%$ DN macro-F1). Strong COVID sensitivity ($>91\%$). | **No statistically significant difference between Swin and DN ($p = 0.1168$)**. Substantial drop on OOD pediatric cases. | **VERIFIED (In-distribution only)** |
| **3. Grad-CAM Explanation** | Backward gradients from Stage 4 / DenseBlock 4 | Passes Adebayo weight randomization test ($\rho$ drops from $1.0 \to 0.049$). | Poor quantitative localization (Pointing game $<27\%$, mass in box $<22\%$). Risk of clinical confirmation bias. | **ILLUSTRATIVE ONLY (Not causal)** |
| **4. Visual Radiograph Retrieval** | FAISS IndexFlatIP over 6,000 clean training radiographs | Provides human-interpretable visual reference examples. DenseNet121 achieves **69.17% P@1** ($p = 0.0008$ over Swin). | Patient independence unproven for 170 queries (COVID-19 Radiography). Total pipeline latency is 60.7 ms, not 0.05 ms. | **VERIFIED (DenseNet superior)** |
| **5. Medical Document Retrieval** | Lexical BM25Okapi over 12 verified clinical documents (45 chunks) | Outstanding keyword precision for medical terminology; achieves **0.9361 mAP** ($p = 0.0072$ over MiniLM). | Small corpus ($N=12$ docs). Scaling to millions of PubMed abstracts will require hybrid indexing. | **VERIFIED (BM25 superior)** |
| **6. Evidence-Constrained RAG** | Qwen2.5-1.5B-Instruct with strict negative evidence prompt (Config D) | Dramatically curtails hallucinations ($2.5\%$ vs $33.3\%$ parametric); achieves $85.5\%$ strict groundedness and $66.7\%$ abstention. | Over-conservative false abstentions ($4.2\%$). Embellishment risk on complex multi-disease prompts. | **VERIFIED (Config D mandatory)** |
| **7. Final Generated Explanation** | Multi-modal structured impression synthesizing vision + literature | Formats structured impression with bracketed citations (`[doc_id]`) and non-diagnostic disclaimers. | Blindly conditions on predicted label. Inherits 100% of upstream classifier errors. | **EXPERIMENTAL (Clinician review required)** |

---

## 3. Quantitative Analysis of Cascading Errors

To quantify failure propagation, we analyzed error traces across the internal test set ($N=4,828$) and representative out-of-distribution cases:

### A. In-Distribution Cascading Behavior
On the internal test cohort, Swin-Tiny misclassifies **$18.39\%$** of radiographs ($888 / 4,828$ errors):
- Normal misclassified as Non-COVID Pneumonia: $629$ cases.
- Non-COVID Pneumonia misclassified as Normal: $146$ cases.
- Normal/Pneumonia misclassified as COVID-19: $71$ cases.
- COVID-19 misclassified as Pneumonia/Normal: $42$ cases.

When these misclassified radiographs enter the downstream RAG pipeline:
1. The system prompt injects: `"The vision classifier predicted {Class} with confidence {P}."`
2. Component 5 retrieves medical literature corresponding to the *predicted* class (e.g. `[pneumonia_radiology_overview]` instead of `[normal_cxr_anatomy]`).
3. Component 6 generates an impression: *"Dense consolidation is evident... consistent with bacterial pneumonia [pneumonia_radiology_overview]"*, describing radiographic signs that **do not exist** on that patient's image!
4. **Conclusion:** Even with 100% evidence groundedness in the RAG component, the clinical conclusion is completely false.

### B. Out-of-Distribution Cascading Behavior (Case 4: Toddler Radiograph)
In Case 4 (`person100_bacteria_475.jpeg`, Kermany 2-year-old child):
- Swin-Tiny predicted `COVID-19` with **$92.4\%$ confidence** due to severe pediatric anatomical distribution shift.
- The pipeline retrieved COVID-19 literature (`[covid19_ct_findings]`).
- The RAG engine generated:
  > *"Impression: Multifocal peripheral and subpleural ground-glass opacities... typical for COVID-19 [covid19_ct_findings]."*
- A radiologist reviewing only the generated text would conclude that the toddler had acute COVID-19, potentially initiating inappropriate clinical isolation and antiviral therapies.

---

## 4. Mandatory Architectural Remediations

To prevent catastrophic cascading diagnostic errors in future iterations:

1. **Upstream Demographic Gating:** The pipeline must intercept DICOM metadata:
   $$\text{If } \text{PatientAge} < 18 \longrightarrow \text{HALT PIPELINE (Output Pediatric Contraindication Warning)}$$
2. **Classifier Uncertainty Gating:** If the prediction entropy is high or maximum softmax probability is below a calibrated threshold ($\tau = 0.80$):
   $$\text{If } \max_c P(y=c \mid X) < 0.80 \longrightarrow \text{DEFER TO RADIOLOGIST (Do not invoke generative reporting)}$$
3. **Visual Retrieval Consistency Check:** If the top-1 retrieved training image has a cosine similarity below $0.85$ or does not match the classifier's predicted class:
   $$\text{If } \text{Class}(\mathcal{R}_{\text{vis}}^{(1)}) \neq \hat{y} \longrightarrow \text{FLAG MULTI-MODAL DISCORDANCE}$$
4. **Prominent Interface Separation:** The clinical UI must display model predictions, visual matches, literature citations, and generated text in visually separated panes with non-diagnostic research prototype disclaimers.
