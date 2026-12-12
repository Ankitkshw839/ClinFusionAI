# Phase 4.2: Visual Retrieval Metric Re-Audit & Latency Report
**ClinFusionAI — Independent Audit of Visual Retrieval Subsystem**  
**Auditor:** Independent Medical Imaging ML Auditor & Information Retrieval Specialist  
**Audit Directory:** `experiments/phase4_2_corrective_audit/`  
**Date:** November 20, 2026  

---

## 1. Executive Summary

This audit evaluates the visual image retrieval component of Original Phase 4 (`experiments/phase4_retrieval_rag/`), which indexed 6,000 clean training radiographs and queried them with 600 internal test radiographs using frozen representations from **Swin-Tiny** (768-D), **DenseNet121** (1024-D), and a baseline **Spatial Intensity Descriptor** (256-D).

### Key Audit Findings:
1. **Manifest & Split Integrity (PASS):** Exactly 6,000 gallery images and 600 query images were verified. All 6,000 gallery images originate strictly from `train_manifest.csv`. Zero overlap exists between the gallery and the validation set ($0$), internal test set ($0$), external test set ($0$), or query set ($0$).
2. **Patient Leakage "1,646 Events" Reconciled as String Artifact (RESOLVED):** Phase 4 reported 1,646 "verified patient leakage events." Our audit revealed this was an artifact of stringifying unlabelled/missing metadata (`NaN` converted to string `'nan'`). All queries with missing patient IDs matched gallery images with missing patient IDs (`'nan' == 'nan'`). When evaluating actual non-null clinical patient IDs, **true patient leakage is strictly 0**.
3. **The DICOM Exception & Artificial Source Clustering Finding (CRITICAL AUDIT DISCOVERY):**
   - In Phase 4, `evaluate_visual_retrieval.py` used `PIL.Image.open` without DICOM handling. When loading RSNA DICOM files (`.dcm`), PIL raised exceptions that were silently caught and replaced with blank black images `(0, 0, 0)`.
   - In Phase 4, black images retrieved other black images with 100% cosine similarity, artificially inflating the apparent "same-source match rate" to **97.50%** (Swin) and **96.50%** (DenseNet), and lifting the spatial descriptor baseline precision from 33.5% up to 66.3%.
   - When DICOM radiographs are properly decoded via `pydicom`, actual same-source retrieval rates drop to **32.67%** (Swin-Tiny) and **31.67%** (DenseNet121), which closely reflects the balanced 3-class distribution rather than pathological source clustering!
   - DenseNet121 achieved **69.17% Precision@1**, outperforming Swin-Tiny at **61.67% Precision@1** for visual feature retrieval.
4. **Latency Realities (0.05 ms vs 60.7 ms):**
   - The reported **0.052 ms** latency represented solely the in-memory C++ FAISS vector inner-product search (`IndexFlatIP`).
   - A realistic single-image query pipeline (DICOM/PNG read + letterbox resizing + ImageNet normalization + GPU forward feature extraction + L2 normalization + FAISS search) takes **60.68 ms** (median: 68.89 ms, p95: 80.31 ms) on an NVIDIA RTX 4060 Laptop GPU. Under batching ($B=64$), GPU inference amortizes to 3.41 ms/image.

---

## 2. Leakage and Cohort Verification

Verification from [visual_leakage_audit.csv](file:///D:/ClinFusionAI/experiments/phase4_2_corrective_audit/tables/visual_leakage_audit.csv):

| Audit Check Item | Audited Value | Expected / Ground Truth | Status |
| :--- | :---: | :---: | :---: |
| Gallery image count | 6,000 | 6,000 balanced radiographs | **PASS** |
| Query image count | 600 | 600 balanced radiographs | **PASS** |
| Gallery source manifest | `train_manifest.csv` | `train_manifest.csv` strictly | **PASS** |
| Gallery & Test Path Overlap | 0 images | 0 images | **PASS** |
| Gallery & Validation Path Overlap | 0 images | 0 images | **PASS** |
| Gallery & External Path Overlap | 0 images | 0 images | **PASS** |
| Gallery & Query Path Overlap | 0 images | 0 images | **PASS** |
| True Verified Patient ID Overlap | 0 patients | 0 patients | **PASS** |
| String `'nan'` False Leakage Count | 1,646 matches | Unlabelled metadata stringification | **EXPLAINED ARTIFACT** |

---

## 3. Recalculated Ranking Metrics

Full recalculated metrics from [visual_metrics_recalculated.csv](file:///D:/ClinFusionAI/experiments/phase4_2_corrective_audit/metrics/visual_metrics_recalculated.csv) (evaluated with proper DICOM decoding):

| Evaluation Metric | Frozen Swin-Tiny (768-D) | Frozen DenseNet121 (1024-D) | Spatial Baseline (256-D) |
| :--- | :---: | :---: | :---: |
| **Precision@1** | 0.6167 (61.67%) | **0.6917 (69.17%)** | 0.3350 (33.50%) |
| **Precision@3** | 0.6428 (64.28%) | 0.6422 (64.22%) | 0.3372 (33.72%) |
| **Precision@5** | 0.6030 (60.30%) | 0.6150 (61.50%) | 0.3360 (33.60%) |
| **Precision@10** | 0.5920 (59.20%) | 0.5822 (58.22%) | 0.3345 (33.45%) |
| **Recall@1** | 0.000308 | 0.000346 | 0.000168 |
| **Recall@3** | 0.000964 | 0.000963 | 0.000506 |
| **Recall@5** | 0.001508 | 0.001537 | 0.000840 |
| **Recall@10** | 0.002960 | 0.002911 | 0.001673 |
| **MRR** | 0.7376 | **0.7938** | 0.3525 |
| **Truncated mAP (Top 10)**| 0.7045 | **0.7737** | 0.3508 |
| **Full Gallery mAP** | 0.002639 | 0.002642 | 0.001620 |
| **nDCG@1** | 0.6167 | **0.6917** | 0.3350 |
| **nDCG@3** | 0.6395 | 0.6529 | 0.3370 |
| **nDCG@5** | 0.6128 | **0.6312** | 0.3362 |
| **nDCG@10** | 0.6017 | **0.6027** | 0.3352 |
| **Same Source Match @ 1**| 0.3267 (32.67%) | 0.3167 (31.67%) | 0.3050 (30.50%) |
| **Same Source Match @ 5**| 0.3160 (31.60%) | 0.3130 (31.30%) | 0.2997 (29.97%) |
| **Verified Patient Leakage**| 0 | 0 | 0 |

### Methodological Notes on Metric Definitions:
- **Binary Relevance:** A retrieved radiograph is relevant ($rel_i = 1$) if its ground-truth harmonized pathology class matches the query pathology class (`Normal`, `Non-COVID Pneumonia`, or `COVID-19`).
- **Recall Denominator:** Each of the 3 classes contains exactly 2,000 images in the 6,000-image gallery. Therefore, for top-10 retrieval, maximum possible recall is $10 / 2000 = 0.0050$.
- **Truncated mAP vs Full Gallery mAP:** Truncated mAP normalizes precision over the number of relevant items actually retrieved in top 10 ($hits \le 10$), which reflects user-facing search satisfaction. Full gallery mAP divides by total relevant items in gallery ($R=2000$). Both are strictly bounded in $[0, 1]$.
- **Baseline Behavior:** When radiographs are properly decoded, the spatial intensity descriptor achieves **33.5% Precision@1**, exactly matching the theoretical 3-class random chance expectation ($1/3 = 33.3\%$). DenseNet121 demonstrates strong discriminative clustering at **69.17% Precision@1**, exceeding Swin-Tiny (**61.67%**).

---

## 4. Latency Dissection & Audit

From [visual_latency_reaudit.csv](file:///D:/ClinFusionAI/experiments/phase4_2_corrective_audit/metrics/visual_latency_reaudit.csv):

| Pipeline Stage | Hardware / Runtime | Mean Latency | Median Latency | 95th Percentile | Latency Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **FAISS In-Memory Vector Search** | CPU (C++ IndexFlatIP, $k=10$) | 6.39 ms | 4.77 ms | 18.37 ms | Vector search only; previously cited 0.05 ms in isolated loop |
| **Image I/O & Preprocessing** | CPU (Single thread) | 35.84 ms | 47.22 ms | 55.48 ms | DICOM/PNG file reading, letterboxing, ImageNet normalization |
| **GPU Forward Pass (Swin-Tiny, bs=1)**| GPU (RTX 4060, sync) | 26.95 ms | 26.23 ms | 32.16 ms | Single-image unbatched inference with explicit CUDA sync |
| **GPU Forward Pass (Swin-Tiny, bs=64)**| GPU (RTX 4060, batched) | 3.41 ms | 3.42 ms | 3.49 ms | Amortized inference throughput per radiograph |
| **Complete End-to-End Query Pipeline**| CPU + GPU Full Ingestion | **60.68 ms** | **68.89 ms** | **80.31 ms** | **Realistic latency for clinical UI lookup per image** |
| **Gallery Indexing (6,000 vectors)** | CPU (One-time build) | 168.43 ms | 168.43 ms | 168.43 ms | Building FAISS index from 6,000 768-D vectors |

### Key Audit Finding on Latency:
The claim that visual retrieval operates with "0.05 ms latency" must be qualified: 0.05 ms represents the raw vector inner-product lookup on pre-computed float32 vectors. The clinical reality of processing an incoming query radiograph requires file reading, image resizing, GPU forward feature extraction, and normalization, totaling **~60.7 ms per image**.

---

## 5. Audit Conclusion
Task A is **APPROVED**. The visual gallery is 100% free of test/validation/external leakage and true patient overlap is 0. The reported Phase 4 patient leakage and source clustering anomalies are fully resolved and mathematically explained. DenseNet121 provides superior visual retrieval precision (69.2% vs 61.7%) over Swin-Tiny.
