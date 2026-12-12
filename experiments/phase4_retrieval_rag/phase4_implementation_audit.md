# Phase 4 Implementation Audit: Visual Retrieval & Medical RAG
**ClinFusionAI — Multi-Source Chest X-Ray Classification & Diagnostic System**  
**Date:** November 20, 2026  
**Auditor:** Senior Medical Imaging ML Research Engineer & Information Retrieval Specialist  
**Audit Directory:** `experiments/phase4_retrieval_rag/audit/`  

---

## 1. Executive Summary & Audit Mandate

Before executing experimental benchmarks in Phase 4, a comprehensive code-level and artifact-level audit was performed on all existing visual retrieval, medical document retrieval, and Retrieval-Augmented Generation (RAG) components in `D:\ClinFusionAI`.

The audit uncovered **critical implementation defects and methodological vulnerabilities** in the legacy system:
1. **Severe Test-Set Leakage in the Existing FAISS Gallery:**
   The legacy FAISS index (`vector_db/cxr_faiss.index`, 8,514 vectors) was built from `datasets/unified_metadata_balanced.csv` rather than the audited Phase 1.5 training manifest. Cross-referencing against the authoritative Phase 1.5 manifests revealed that **1,296 internal test images** and **1,297 validation images** are present inside the legacy retrieval gallery. Querying this index with test images produces severe circular test-set contamination.
2. **API Endpoint Retrieval Fabrication:**
   In the production pipeline (`src/api/pipeline.py`), the FAISS visual retrieval system is initialized but completely bypassed during inference. Instead of performing vector search over real radiographs, the endpoint returns static mock entries from `knowledge_base/external_case_references.json` (pretending to be from MIMIC-CXR, CheXpert, and PadChest) with **mathematically fabricated similarity scores** generated via the formula: `sim_score = confidence * (0.96 - i * 0.025)`.
3. **Unvalidated Checkpoint & Preprocessing Mismatch:**
   The embeddings in `cxr_faiss.index` were extracted using a legacy checkpoint (`checkpoints/best_model.pth`, SHA-256: `e30e7c81...`) rather than the frozen, audited Phase 2.2 Swin-Tiny checkpoint (`de6d5055...`). Furthermore, image preprocessing used direct squashing (`Resize((224, 224))`) instead of the canonical Arm 2 letterbox transformation.
4. **Medical Document Corpus Limitations:**
   The medical knowledge base (`knowledge_base/medical_corpus.json`) contains only **12 short summary documents** (45 chunks) with a total of 16,654 characters (~2,500 words). While bibliographic citations (PMIDs/DOIs) are authentic, the corpus is narrow in clinical scope.

---

## 2. Component-Wise Implementation Verification Matrix

Each existing component was audited against the codebase and classified into one of four formal audit states: **Verified**, **Partially Verified**, **Not Implemented**, or **Not Reproducible**.

| Subsystem | Component | Implementation File / Path | Specifications Found | Audit Status | Audit Findings & Defects |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Visual Retrieval** | FAISS Index Class | `src/retrieval/faiss_index.py` | `faiss.IndexFlatIP(768)` | **Verified** | Standard exact inner-product index on L2-normalized vectors (cosine similarity). Exclude-patient logic implemented. |
| | Embedding Model | `src/retrieval/generate_embeddings.py` | Swin-Tiny (`ClinFusionModel`) | **Partially Verified** | Loaded legacy checkpoint `e30e7c81...` instead of audited Phase 2.2 checkpoint `de6d5055...`. |
| | Feature Layer | `src/retrieval/generate_embeddings.py` | `backbone.forward_head(pre_logits=True)` | **Verified** | Extracts 768-D pooled feature vector prior to final classifier head. |
| | Image Preprocessing | `src/retrieval/generate_embeddings.py` | `Resize((224, 224))` | **Not Reproducible** | Violates Arm 2 canonical letterboxing; squashes aspect ratios. |
| | Existing FAISS Artifacts | `vector_db/cxr_faiss.index` & `cxr_metadata.json` | 8,514 vectors (768-D), 2,838 per class | **Defective (Leakage)** | Contains 1,296 internal test images and 1,297 validation images. Must be quarantined and rebuilt. |
| | API Visual Retrieval | `src/api/pipeline.py` (lines 150–173) | Hardcoded JSON lookup | **Not Implemented** | Bypasses FAISS entirely; fabricates synthetic similarity scores on 9 static mock cases. |
| **Medical Retrieval** | Embedding Model | `src/rag/medical_rag.py` | `all-MiniLM-L6-v2` (384-D) | **Verified** | Standard SentenceTransformers dense encoder. |
| | Index Architecture | `src/rag/medical_rag.py` | `faiss.IndexFlatIP(384)` | **Verified** | Cosine similarity on normalized text embeddings. |
| | Document Corpus | `knowledge_base/medical_corpus.json` | 12 documents, 45 chunks | **Partially Verified** | Authentic PMIDs/DOIs, but small corpus (12 documents). |
| | Text Chunking | `src/rag/medical_rag.py` (`_chunk_document`) | `chunk_size=500`, `overlap=100` | **Verified** | Sentence-boundary splitting with fallback. |
| | Lexical Retrieval | N/A | None | **Not Implemented** | No BM25 or hybrid retrieval implemented in existing codebase. |
| **RAG Answer Gen** | LLM Engine | `models/Qwen2.5-1.5B-Instruct` | Local HuggingFace, 4-bit BnB | **Verified** | Quantized Qwen2.5-1.5B-Instruct loaded on GPU. |
| | Generation Parameters | `src/api/pipeline.py` (lines 278–282) | `temp=0.15`, `max_tokens=280` | **Verified** | Deterministic decoding (`do_sample=False`). |
| | Prompt Templates | `src/api/pipeline.py` (lines 245–265) | System + User chat template | **Partially Verified** | Prompt contains directive suppressing AI limitations discussion and injecting unverified clinical assertions. |
| | Context Assembly | `src/api/pipeline.py` (lines 197–201) | Top-2 retrieved chunks | **Verified** | Top-2 chunks formatted as `[{title}] {text}`. |
| | Citation Mechanism | `src/api/pipeline.py` (lines 182–195) | Static `DOC_URLS` dict | **Partially Verified** | Maps `doc_id` to PubMed/Radiopaedia URLs; no claim-level citation attribution. |

---

## 3. Remediation & Action Plan for Phase 4 Evaluation

To guarantee research-grade scientific validity:
1. **Reconstruct Clean Visual Retrieval Gallery (Task B1):**  
   Construct an authoritative, zero-leakage FAISS gallery strictly from the 19,307 training images in `experiments/phase1_5_dataset_reconstruction/manifests/train_manifest.csv`. Quarantining all test, validation, and external test images.
2. **Multi-Model Embedding Benchmark (Task B2):**  
   Extract and benchmark embeddings from:
   - Audited Frozen Swin-Tiny (`de6d5055...`, Arm 2 Letterbox, 768-D).
   - Audited Frozen DenseNet121 (`56051862...`, Arm 2 Letterbox, 1024-D).
   - Simple Spatial-Intensity Descriptor Baseline (256-D).
   - Legacy FAISS index (evaluated with exact leakage identification).
3. **Corpus Expansion & Lexical Retrieval (Task C):**  
   Audit the 12 medical documents, construct a 30-question diagnostic benchmark, and implement BM25 and Hybrid (RRF) retrieval for direct comparison against MiniLM.
4. **Controlled 4-Way RAG Evaluation (Task D):**  
   Evaluate Qwen2.5-1.5B across Configurations A (No Retrieval), B (Retrieval without citations), C (Retrieval with citations), and D (Evidence-constrained RAG with abstention and atomic claim verification).
