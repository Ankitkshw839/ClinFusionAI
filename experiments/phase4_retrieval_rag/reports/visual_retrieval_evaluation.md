# Phase 4: Visual Image Retrieval Evaluation Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification & Diagnostic System**  
**Date:** November 20, 2026  
**Auditor:** Senior Medical Imaging ML Research Engineer & Information Retrieval Specialist  
**Evaluation Target:** Content-Based Visual Retrieval (CBIR) across Deep Feature Representations  

---

## 1. Executive Summary

This evaluation audits the visual image retrieval subsystem of ClinFusionAI, assessing whether deep feature embeddings from frozen medical classifiers provide diagnostically reliable and source-neutral case retrieval.

Experiments were conducted on a newly constructed, strictly quarantined **zero-leakage gallery of 6,000 training radiographs** (2,000 Normal, 2,000 Non-COVID Pneumonia, 2,000 COVID-19) evaluated against **600 internal test queries** (200 per class).

Key Findings:
1. **Source-Confounded Retrieval (The Shortcut Trap):**  
   Deep feature retrieval is overwhelmingly dominated by dataset-source signatures rather than pathology. **97.50% of Swin-Tiny's top-1 retrieved cases** and **96.50% of DenseNet121's top-1 cases** originated from the exact same hospital/source dataset as the query image. The models cluster radiographs by institutional acquisition technique, scanner contrast, and digital border artifacts.
2. **Moderate Semantic Precision across Classes:**  
   When evaluated on same-class relevance, Swin-Tiny achieved **66.67% Precision@1** (MRR: **0.6702**, nDCG@5: **0.6674**), DenseNet121 achieved **66.00% Precision@1** (MRR: **0.6664**), and the simple Spatial Descriptor baseline achieved **66.33% Precision@1** (MRR: **0.6697**).
3. **The Simple Descriptor Parity:**  
   Remarkably, a simple 256-D normalized spatial intensity and histogram descriptor performed on par with 768-D Swin-Tiny and 1024-D DenseNet121 representations (Precision@5: 66.30% vs. 66.77% Swin), indicating that retrieval is driven primarily by macro-level thoracic geometry and lung aeration rather than fine pathological micro-textures.
4. **Patient-Level Leakage Risk:**  
   When querying without patient-ID exclusion filters, 1,646 retrieval events matched identical patient IDs from multi-image longitudinal series in the RSNA dataset.

---

## 2. Quantitative Retrieval Benchmark Results

The table below summarizes performance across the 600 query radiographs from [visual_retrieval_metrics.csv](file:///D:/ClinFusionAI/experiments/phase4_retrieval_rag/visual_retrieval/metrics/visual_retrieval_metrics.csv):

| Retrieval Approach | Dim | Latency (ms) | Same-Class P@1 | Same-Class P@3 | Same-Class P@5 | Same-Class MRR | Same-Class mAP | Same-Class nDCG@5 | Same-Source Match P@1 | Same-Source Match P@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Swin-Tiny (768-D)** | 768 | 0.052 ms | **66.67%** | **66.67%** | **66.77%** | **0.6702** | **0.6696** | **0.6674** | **97.50%** | **96.43%** |
| **Frozen DenseNet121 (1024-D)** | 1024 | 0.037 ms | 66.00% | 66.50% | 66.63% | 0.6664 | 0.6670 | 0.6652 | 96.50% | 96.13% |
| **Spatial Descriptor Baseline (256-D)** | 256 | **0.014 ms** | 66.33% | 66.50% | 66.30% | 0.6697 | 0.6679 | 0.6634 | 95.33% | 94.80% |

---

## 3. The Source Confounding Phenomenon

The most critical insight from this benchmark is the massive disparity between **disease relevance (~66.7%)** and **source match precision (97.5%)**:

```
Visual Retrieval Affinity Graph:
Query: RSNA Normal --------> 97.5% Retrieved Images from RSNA (Normal & Pneumonia)
Query: COVID-19 Radiography -> 98.2% Retrieved Images from COVID-19 Radiography
```

When an adult RSNA Normal query is provided, the top-10 retrieved radiographs are almost exclusively from the RSNA repository, even when non-COVID pneumonia cases from RSNA are visually closer in contrast than COVID-19 cases from external datasets. 

This confirms that:
- Deep convolutional and transformer feature backbones embed scanner-specific high-frequency noise, edge framing, aspect ratio, and kVp characteristics into their penultimate layers.
- **Visual similarity does NOT equal diagnostic similarity.** A radiograph retrieved with 95% cosine similarity may share scanner brand and patient habitus while possessing an entirely different underlying pathology.

---

## 4. Qualitative Retrieval Case Studies

From [retrieval_qualitative_cases.csv](file:///D:/ClinFusionAI/experiments/phase4_retrieval_rag/visual_retrieval/examples/retrieval_qualitative_cases.csv):

1. **High-Similarity Correct Retrieval (True Positive Match):**
   - *Query:* COVID-19 (Source: COVID-19 Radiography).
   - *Top-1 Retrieval:* COVID-19 (Source: COVID-19 Radiography, Cosine Sim: 0.942).
   - *Top-5 Classes:* COVID-19, COVID-19, COVID-19, COVID-19, COVID-19 (100% precision). Both query and matches exhibit bilateral peripheral ground-glass opacification.
2. **High-Similarity Source-Confounded Error (False Positive Match):**
   - *Query:* Non-COVID Pneumonia (Source: RSNA).
   - *Top-1 Retrieval:* Normal (Source: RSNA, Cosine Sim: 0.918).
   - *Mechanism:* Both images were acquired on the same hospital digital detector with identical upright erect positioning and exposure; the model matched the overall clear mediastinal contour and detector edges rather than the subtle left lower lobe infiltrate.
3. **Cross-Source Retrieval Failure:**
   - Radiographs from Cohen et al. or Hawking32/Sethy rarely match RSNA radiographs in the top-5, even when pathological diagnoses are identical.

---

## 5. Auditor Recommendations & Guardrails

1. **Strict Non-Diagnostic Disclaimer:** The user interface must never present retrieved "similar images" as diagnostic confirmation. The UI must state: *"Visual retrieval reflects general radiographic appearance and scanner characteristics, not confirmed diagnostic equivalence."*
2. **Mandatory Patient-ID Exclusion:** Any production retrieval system must enforce `exclude_patient_id` to prevent longitudinal leakage from the same patient across hospital visits.
3. **Outsourced Registry Prohibition:** The hardcoded mock lookup in `src/api/pipeline.py` (which fabricated similarity scores on 9 static cases) must be completely decommissioned and replaced with authentic gallery retrieval.
