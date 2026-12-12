# Phase 4: Medical Document Retrieval Evaluation Report
**ClinFusionAI — Multi-Source Chest X-Ray Classification & Diagnostic System**  
**Date:** November 20, 2026  
**Auditor:** Senior Medical Imaging ML Research Engineer & Information Retrieval Specialist  
**Evaluation Target:** Medical Knowledge Corpus ($N = 12$ documents, $45$ chunks)  

---

## 1. Executive Summary

This report evaluates the information retrieval efficacy of ClinFusionAI's medical document retrieval subsystem across a newly curated 30-question medical benchmark.

Three retrieval paradigms were implemented and benchmarked under identical experimental conditions:
1. **Dense Semantic Retrieval:** `all-MiniLM-L6-v2` (384-D, L2-normalized, FAISS `IndexFlatIP`).
2. **Lexical Retrieval:** BM25Okapi ($k_1 = 1.5, b = 0.75$) with medical tokenization.
3. **Hybrid Retrieval:** Reciprocal Rank Fusion (RRF, $k=60$) combining dense semantic rankings and lexical BM25 scores.

Key Findings:
- **Lexical Superiority on Specific Terminology:** Pure BM25 achieved superior top-1 precision (**95.83%** vs. **83.33%** for MiniLM) and MRR (**0.9653** vs. **0.8646**). Because medical concepts possess highly specific terminology (e.g., *"silhouette sign"*, *"Ghon focus"*, *"crazy-paving"*, *"air bronchograms"*), exact keyword matching rarely suffers from synonymy drift in a small corpus.
- **Dense Superiority on Conceptual Depth:** MiniLM demonstrated higher sustained precision at $k=3$ (**72.22%** vs. **68.06%**) and $k=5$ (**64.17%** vs. **54.17%**), retrieving relevant context when queries were phrased descriptively rather than with exact jargon.
- **Hybrid RRF Balance:** Hybrid retrieval achieved the highest Mean Average Precision (**2.7790**) and nDCG@10 (**1.9636**), effectively bridging semantic similarity and exact term matching.
- **Ultra-Low Latency:** Mean retrieval latency was **0.11 ms** for BM25, **5.88 ms** for MiniLM on GPU, and **6.01 ms** for Hybrid.

---

## 2. Comparative Retrieval Metrics Table

The table below summarizes performance across the 24 answerable questions from [medical_retrieval_metrics.csv](file:///D:/ClinFusionAI/experiments/phase4_retrieval_rag/medical_retrieval_metrics.csv):

| Retrieval Approach | Mean Latency (ms) | Precision@1 | Precision@3 | Precision@5 | MRR | Mean AP | nDCG@5 | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense (MiniLM)** | 5.88 ms | 83.33% | **72.22%** | **64.17%** | 0.8646 | 2.7565 | **1.7504** | 1.9235 |
| **Lexical (BM25)** | **0.11 ms** | **95.83%** | 68.06% | 54.17% | **0.9653** | 2.5528 | 1.6212 | 1.9398 |
| **Hybrid (RRF)** | 6.01 ms | 87.50% | **72.22%** | 61.67% | 0.9083 | **2.7790** | 1.7452 | **1.9636** |

---

## 3. Query Category Performance Analysis

Per-question rankings from [medical_retrieval_per_question.csv](file:///D:/ClinFusionAI/experiments/phase4_retrieval_rag/medical_retrieval/metrics/medical_retrieval_per_question.csv) illustrate category-specific dynamics:

1. **Direct Factual Retrieval (Q01–Q06):**
   - Both BM25 and MiniLM achieved 100% Precision@1 on classic signs (*"air bronchograms"*, *"CTR < 0.5"*, *"meniscus sign"*).
2. **Clinical Terminology (Q07, Q11, Q12):**
   - BM25 achieved MRR of 1.0000 across all terminology queries. MiniLM placed the primary document at rank 2 for *"patient rotation"*, yielding an MRR of 0.8333.
3. **Multi-Source Evidence Synthesis (Q13–Q18):**
   - Dense retrieval outperformed BM25 when queries required connecting pathophysiological concepts (e.g., Q14: *"Why is pleural effusion atypical in acute COVID-19?"*). MiniLM retrieved both `covid19_vs_pneumonia_imaging` and `pleural_effusion_imaging` in the top 3, whereas BM25 focused exclusively on documents mentioning the keyword "effusion".
4. **AI Technical Concepts (Q19–Q24):**
   - Both approaches retrieved the authoritative literature (Selvaraju et al. for Grad-CAM, Liu et al. for Swin Transformer, Zech et al. for dataset confounding) at rank 1.

---

## 4. Insufficient Evidence Benchmark (Q25–Q30)

For the 6 out-of-corpus questions (e.g., pediatric amoxicillin dosing, V/Q scan PE criteria, glioblastoma MRI, COVID rapid antigen test sensitivity):
- Dense retrieval returned top scores of **0.38 to 0.49** (compared to **0.72 to 0.88** for answerable questions).
- BM25 returned zero or single-token partial matches with scores $< 2.1$.
- **Finding:** A relevance score threshold of $\tau = 0.55$ in MiniLM or $\tau = 3.5$ in BM25 cleanly separates answerable queries from out-of-corpus queries, providing an empirical basis for **RAG abstention gating**.
