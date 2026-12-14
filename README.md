# ClinFusionAI

**A Modular Multi-Modal Chest Radiograph AI Research Platform** combining multi-backbone deep vision classification, Grad-CAM visual explainability, FAISS content-based image retrieval (CBIR), citation-grounded Medical Retrieval-Augmented Generation (RAG), and evidence-constrained local LLM clinical reporting.

> [!WARNING]
> **Clinical & Research Disclaimer**  
> ClinFusionAI is an **experimental research prototype** for evaluating multi-component chest radiograph (CXR) AI pipelines. It is **not** a certified medical device, has **not** undergone clinical validation for hospital deployment, and **cannot replace professional radiologist judgment**. External validation audits within this repository demonstrate severe generalization collapse under domain shift.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [End-to-End Inference Pipeline](#2-end-to-end-inference-pipeline)
3. [Supported Vision Backbones](#3-supported-vision-backbones)
4. [Repository Structure](#4-repository-structure)
5. [Core Source Modules (`src/`)](#5-core-source-modules-src)
6. [Web Frontend (`frontend/`)](#6-web-frontend-frontend)
7. [API Reference](#7-api-reference)
8. [Experimental Audit Phases (`experiments/`)](#8-experimental-audit-phases-experiments)
9. [Key Empirical Findings](#9-key-empirical-findings)
10. [Knowledge Base & Documentation](#10-knowledge-base--documentation)
11. [Testing & Verification (`tests/`)](#11-testing--verification-tests)
12. [Setup & Running Locally](#12-setup--running-locally)
13. [Excluded Large Artifacts (`.gitignore`)](#13-excluded-large-artifacts-gitignore)

---

## 1. System Overview

ClinFusionAI investigates how individual components of a chest X-ray AI pipeline behave both in isolation and when coupled together across **3 classes**:
- **Normal**
- **Non-COVID Pneumonia**
- **COVID-19**

Rather than evaluating a classifier alone, ClinFusionAI integrates:
1. **Vision Classification** across four comparative architectures (`Swin-Tiny`, `DenseNet121`, `ResNet50`, `EfficientNet-B0`) using `timm`.
2. **Visual Explainability (XAI)** via architecture-aware Grad-CAM heatmaps.
3. **Visual Case Retrieval (CBIR)** using $L_2$-normalized penultimate embeddings indexed in FAISS (`IndexFlatIP` $\equiv$ cosine similarity).
4. **Medical Literature RAG** using `all-MiniLM-L6-v2` dense embeddings + FAISS over a curated, non-fabricated corpus (`knowledge_base/medical_corpus.json`) and external reference cases (`knowledge_base/external_case_references.json`).
5. **Evidence-Constrained Report Generation** using a local `Qwen/Qwen2.5-1.5B-Instruct` LLM.
6. **Interactive Web Interface** built with React 19 + Vite 8.

---

## 2. End-to-End Inference Pipeline

When a chest radiograph is submitted to `/analyze`, `ClinFusionBackendPipeline` (`src/api/pipeline.py`) executes six sequential stages:

1. **Image Ingestion & Preprocessing** — Loads and standardizes the uploaded CXR image (`224×224`, aspect-preserving / normalized preprocessing).
2. **Vision Backbone Inference** — Runs the active `ClinFusionModel` (`src/models/model.py`) to produce class probabilities (`Normal`, `Pneumonia`, `COVID-19`) and penultimate feature embeddings.
3. **Grad-CAM Visual Explanation** — Computes class-discriminative activation maps (`src/xai/gradcam.py`) on the backbone's canonical target layer and saves overlay images to `outputs/api_static/` served at `/static/*`.
4. **Visual Similarity Retrieval (FAISS)** — $L_2$-normalizes the penultimate embedding and queries `vector_db/cxr_faiss.index` (`ImageRetrievalIndex` in `src/retrieval/faiss_index.py`) to retrieve visually similar reference radiographs and metadata (`vector_db/cxr_metadata.json`).
5. **Medical Knowledge Retrieval (RAG)** — Queries `MedicalRAG` (`src/rag/medical_rag.py`) backed by `vector_db/medical_rag` and `knowledge_base/medical_corpus.json` (plus `knowledge_base/external_case_references.json`) to fetch citation-tagged passages (`doc_id`, `title`, source).
6. **Evidence-Constrained LLM Clinical Summary** — Feeds the classification output, retrieved cases, and cited medical passages to `Qwen2.5-1.5B-Instruct` (`models/Qwen2.5-1.5B-Instruct/`) to draft a structured report (*Radiographic Findings*, *Model Diagnostic Reasoning*, *External Clinical Registry Correlation*, and *Clinical Impression*).

---

## 3. Supported Vision Backbones

Defined in `ClinFusionModel` (`src/models/model.py`) and exposed via `/models` and `/switch_model` (`src/api/app.py`):

| Model | Alias / ID | Architecture Type | Parameters | Embedding Dim | Batch-1 Latency | Grad-CAM Target Layer |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Swin-Tiny** (default) | `swin_tiny` / `swin_tiny_patch4_window7_224` | Hierarchical Vision Transformer | 27.52M | 768-D | 12.4 ms | `backbone.layers.3.blocks.1.norm2` |
| **DenseNet121** | `densenet121` / `densenet` | Densely Connected CNN | 6.96M | 1024-D | 19.8 ms | `backbone.features.denseblock4` |
| **ResNet50** | `resnet50` / `resnet` | Deep Residual Network | 23.51M | 2048-D | 6.4 ms | `backbone.layer4` |
| **EfficientNet-B0** | `efficientnet_b0` / `efficientnet` | Compound Scaled Mobile CNN | 4.01M | 1280-D | 3.8 ms | `backbone.conv_head` |

---

## 4. Repository Structure

```text
ClinFusionAI/
├── src/                        # Core Python backend, models, training, XAI, retrieval, RAG, LLM
│   ├── api/                    # FastAPI app, synchronous Windows HTTP server, unified pipeline
│   ├── data/                   # Dataset loaders, preprocessing, auditing, balancing, source-bias checks
│   ├── llm/                    # Qwen2.5-1.5B-Instruct downloader and inference test scripts
│   ├── models/                 # ClinFusionModel multi-backbone wrapper (timm)
│   ├── rag/                    # MedicalRAG engine (MiniLM + FAISS) and build/test scripts
│   ├── retrieval/              # Visual CBIR FAISS index, embedding generation, retrieval tests
│   ├── training/               # Training loop, trainer, and source-classifier training
│   └── xai/                    # ClinFusionGradCAM, bounding-box inspection, quantitative XAI audit
├── frontend/                   # React 19 + Vite 8 + lucide-react web UI
├── experiments/                # Phases 1–6.10 empirical audit scripts, results, reports, visualizations
├── docs/                       # Mathematical formulations & proposed model explanation (HTML/PDF)
├── knowledge_base/             # Curated medical corpus & external case references (JSON)
├── tests/                      # Unit, mathematical, statistical, dataloader, and reliability tests
├── start_system.bat            # Windows launcher for backend (port 8000) + frontend (port 5173)
├── generate_pdf.py             # Script to generate project explanation PDF
├── hardware_report.txt         # Local hardware specification log
├── ClinFusionAI_Proposed_Model_Explanation.pdf
└── .gitignore                  # Excludes datasets, LLM weights, checkpoints, vector_db, >100MB CSVs
```

---

## 5. Core Source Modules (`src/`)

### `src/api/` — Serving & Unified Pipeline
- **`pipeline.py`** — `ClinFusionBackendPipeline`: Loads the active vision model, Grad-CAM engine, FAISS visual index, `MedicalRAG`, external case references, and `Qwen2.5-1.5B-Instruct` once globally to avoid VRAM duplication; supports dynamic backbone switching (`set_backbone`) and full `process_image()`.
- **`simple_server.py`** — Lightweight synchronous `HTTPServer` on `127.0.0.1:8000` (used by `start_system.bat` to bypass Windows Uvicorn/ASGI memory-mapping `Error 1455` issues). Serves `POST /analyze` and `GET /static/*`.
- **`app.py`** — Full FastAPI server (`v2.0.0`) with CORS middleware, lifespan model loading, `/models`, `/switch_model`, `/analyze`, `/health`, and `/static` mount.
- **`run_pipeline_local.py`** — CLI/local runner for testing the pipeline without HTTP.
- **`test_client.py`** — Client script for testing API endpoints.

### `src/models/` — Vision Architectures
- **`model.py`** — `ClinFusionModel(nn.Module)`: Wraps `timm` backbones, enforces the clinical safety boundary (`forward(x)` takes only the image tensor), provides `extract_features(x)` for CBIR, `get_gradcam_target_layer_name()`, `get_num_params()`, and `load_weights()`.

### `src/data/` — Data Engineering & Bias Audits
- **`dataset.py`** — PyTorch `Dataset` and dataloader definitions.
- **`preprocess.py`** — Image preprocessing and aspect-preserving transforms.
- **`balance_dataset.py`** — Class-balancing utilities.
- **`dataset_audit.py`** — Distribution and integrity auditing across sources.
- **`source_bias_audit.py`** — Source-confounding and shortcut-learning diagnostics.

### `src/training/` — Model Training
- **`train.py`** — Main training entry point.
- **`trainer.py`** — Training/validation loop, checkpointing, and metrics logging.
- **`train_source_classifier.py`** — Trains a ResNet18 source-origin classifier to quantify dataset-source identifiability and confounding.

### `src/xai/` — Explainability
- **`gradcam.py`** — `ClinFusionGradCAM`: Unified Grad-CAM supporting both CNN feature maps and Swin-Tiny spatial token reshaping (`backbone.layers.3.blocks.1.norm2`).
- **`run_xai_audit.py`** — Qualitative Grad-CAM gallery generation.
- **`run_xai_quantitative.py`** — Quantitative pointing-game and IoU evaluation against radiologist bounding boxes.
- **`_inspect_boxes.py`** — Helper for inspecting RSNA pneumonia bounding-box annotations.

### `src/retrieval/` — Visual Similarity (CBIR)
- **`faiss_index.py`** — `ImageRetrievalIndex`: FAISS `IndexFlatIP` wrapper with $L_2$-normalized vectors and JSON metadata store.
- **`generate_embeddings.py`** — Extracts penultimate embeddings from trained backbones.
- **`test_retrieval.py`** — Evaluates Precision@K and retrieval performance.

### `src/rag/` — Medical Literature RAG
- **`medical_rag.py`** — `MedicalRAG`: Chunks `knowledge_base/medical_corpus.json` (`chunk_size=500`, `chunk_overlap=100`), encodes with `sentence-transformers` (`all-MiniLM-L6-v2`, 384-D), and indexes with FAISS `IndexFlatIP`. Never fabricates citations or searches the open web.
- **`build_and_test_rag.py`** — Builds the `vector_db/medical_rag` index and validates retrieval.

### `src/llm/` — Local Generative Reporting
- **`download_model.py`** — Downloads `Qwen/Qwen2.5-1.5B-Instruct` in FP16 to `models/Qwen2.5-1.5B-Instruct/`.
- **`test_inference.py`** — Standalone inference verification for the local LLM.

---

## 6. Web Frontend (`frontend/`)

Built with **React 19.2.8**, **Vite 8.2.0**, **lucide-react 1.33.0**, and **oxlint** (`frontend/package.json`).

Key UI features (`frontend/src/App.jsx`):
- **Drag-and-Drop / File Upload** for chest X-ray images.
- **Live 6-Step Pipeline Progress Tracker**:
  1. Uploading X-Ray
  2. Swin-Tiny Vision Model
  3. Generating Grad-CAM Heatmap
  4. Searching External Case Database
  5. Searching Medical Knowledge Base
  6. Generating Clinical Summary
- **Structured Clinical Report Viewer (`ClinicalReportViewer`)**: Strips raw markdown artifacts and renders color-coded clinical sections (*Radiographic Findings*, *Model Diagnostic Reasoning*, *External Clinical Registry Correlation*, and *Clinical Impression*).
- **Visualizations & Evidence Panels**: Displays class probability bars, Grad-CAM heatmap overlay, top visually similar retrieved cases, and cited medical literature passages.

---

## 7. API Reference

### FastAPI Server (`src/api/app.py`)
- `GET /health` — Returns service status, whether models are loaded, active backbone, and clinical disclaimer.
- `GET /models` — Lists all 4 supported backbones (`Swin-Tiny`, `DenseNet121`, `ResNet50`, `EfficientNet-B0`), parameter counts, embedding dimensions, latencies, and active status.
- `POST /switch_model?model=<alias>` — Dynamically switches the active vision backbone in memory.
- `POST /analyze` — Accepts multipart `file` (image) and optional `model` form field; returns predictions, Grad-CAM static URL, retrieved cases, RAG citations, LLM clinical report, and `processing_time_sec`.
- `GET /static/<filename>` — Serves generated Grad-CAM overlay images from `outputs/api_static/`.

### Simple Synchronous Server (`src/api/simple_server.py`)
- `POST /analyze` — Multipart image upload returning `{"status": "success", "data": ...}`.
- `GET /static/<filename>` — Serves Grad-CAM images from `outputs/api_static/`.

---

## 8. Experimental Audit Phases (`experiments/`)

The `experiments/` directory documents a rigorous, multi-phase empirical audit and manuscript preparation workflow:

| Phase | Directory | Scope |
| :--- | :--- | :--- |
| **Phase 1** | `phase1_dataset_audit` | Initial dataset distribution audit, duplicate detection, confounding analysis, feature-space t-SNE, visual artifact inspection, source classifier |
| **Phase 1.5** | `phase1_5_dataset_reconstruction` | Dataset acquisition, label harmonization, deduplication & patient grouping, leakage-free split reconstruction (`train`: 21,676; `val`: 4,672; `test`: 4,828; `external`: 842) |
| **Phase 1.6** | `phase1_6_independent_verification` | Independent audit of manifests, patient independence, duplicate isolation, preprocessing risk, and external cohort provenance |
| **Phase 2 & 2.1–2.4** | `phase2_benchmarking`, `phase2_1_verification`, `phase2_2_corrective_training`, `phase2_3_four_model_baselines`, `phase2_4_independent_audit` | Multi-seed benchmarking across all 4 backbones, aspect-preserving corrective training, and independent verification |
| **Phase 3 & 3.1** | `phase3_explainability`, `phase3_1_corrective_audit` | Grad-CAM gallery, error analysis, quantitative pointing-game/IoU audit on 942 RSNA bounding boxes, Adebayo randomization sanity checks |
| **Phase 4, 4.1–4.2** | `phase4_retrieval_rag`, `phase4_external_validation`, `phase4_1_corrective_audit`, `phase4_2_corrective_audit` | FAISS visual retrieval (600 queries vs 6,000 gallery), BM25 vs MiniLM RAG retrieval, evidence-constrained LLM proposition audit, and locked external validation ($N=842$) |
| **Phase 5, 5.1, 5.1.1** | `phase5_ablation_statistical_analysis`, `phase5_1_independent_verification`, `phase5_1_1_final_numerical_reconciliation` | Paired statistical tests, confidence intervals, ablation studies, and final numerical reconciliation |
| **Phase 6 & 6.10** | `phase6_manuscript_preparation`, `phase6_10_final_manuscript_corrections` | Claim ledger, evidence inventory, manuscript drafts (`v1`–`v3`), reference verification audit, and final audit reports |
| **Phase 5 (Ext. Fix)** | `phase5_external_fix` | Root-cause diagnosis of external collapse (pediatric/source confounding, Grad-CAM border shortcuts), adult 3-class external set (`Actualmed` + `NIH`), Mahalanobis OOD gate + Config D wrapper (`SafeClinFusionGate`) |
| **Phase 6 (Dedup Fix)** | `phase6_fix` | Fixed `int32` pHash Hamming regression unit test (`tests/test_phash.py`), all-vs-all training deduplication (`842 → 699`, `135 → 65`), and corrected full vs. deduplicated external metrics |
| **Phase 7 (Clean Base)** | `phase7_improve` | 3-seed (`42/123/456`) clean DenseNet121 baseline on `train_manifest_clean.csv` (`21,647`), establishing clean internal (`0.8226`), adult-dedup (`0.8108` CN-AUC), and pediatric (`82.67%` false-COVID) baselines |
| **Phase 8 (COVID-QU-Ex)** | `phase8_covidquex` | COVID-QU-Ex (`33,920`) deduplication (`83.5%` overlap), lung-mask shortcut proof (`0.977` `BgOnly` AUC), border/embedding source probes, pediatric contamination audit, 3-seed lung-masked training (`Arm C-NoCQX` / `Audited Arm C`), temperature scaling, and Mahalanobis gate refresh |

---

## 9. Empirical Metrics, Graphs & Section 5.3 Ablation Study

All metrics, graphs, and statistical proofs below are computed directly from the audited experimental artifacts in `experiments/`.

### 9.1 Vision Classification & External Domain-Shift Drop
> **Proof Artifacts:** [`architecture_comparison_reconciliation.csv`](experiments/phase5_1_1_final_numerical_reconciliation/tables/architecture_comparison_reconciliation.csv) | [`internal_vs_external_comparison.csv`](experiments/phase4_external_validation/metrics/internal_vs_external_comparison.csv)

- **Internal Test Cohort ($N = 4,828$, 3 seeds):**
  - **Swin-Tiny:** $80.42\% \pm 0.80\%$ Macro-F1 ($80.53\% \pm 1.01\%$ Accuracy)
  - **DenseNet121:** $79.72\% \pm 0.52\%$ Macro-F1 ($80.24\% \pm 0.54\%$ Accuracy)
  - **EfficientNet-B0:** $77.43\% \pm 0.56\%$ Macro-F1 ($77.98\% \pm 0.73\%$ Accuracy)
  - **ResNet50:** $76.60\% \pm 1.44\%$ Macro-F1 ($76.52\% \pm 1.01\%$ Accuracy)
  - *Swin-Tiny vs. DenseNet121 cross-seed difference:* $+0.70\%$ Macro-F1 ($95\%\text{ CI } [-2.46\%, +3.86\%]$, paired Student's $t$ $p = 0.4404$ — **not statistically significant**), while DenseNet121 uses $4\times$ fewer parameters (6.96M vs. 27.52M).
- **Locked External Validation ($N = 842$) Performance Collapse:**

| Model | Metric | Internal ($N=4,828$) | External ($N=842$) | Absolute Drop | Relative Change |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | Overall Accuracy | 81.61% | 38.12% | -43.48% | -53.28% |
| **Swin-Tiny** | Macro-F1 | 81.01% | 32.64% | -48.36% | -59.70% |
| **Swin-Tiny** | COVID-19 F1 | 94.75% | 8.02% | -86.73% | -91.54% |
| **DenseNet121** | Overall Accuracy | 79.93% | 30.64% | -49.29% | -61.66% |
| **DenseNet121** | Macro-F1 | 80.17% | 26.04% | -54.13% | -67.52% |
| **DenseNet121** | COVID-19 F1 | 96.20% | 7.94% | -88.26% | -91.75% |

---

### 9.2 Localization Metrics (Grad-CAM vs. Radiologist Bounding Boxes)
> **Proof Artifacts:** [`localization_recomputed_metrics.csv`](experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv) | [`localization_summary_metrics.json`](experiments/phase3_explainability/results/localization/localization_summary_metrics.json)  
> **Evaluation Cohort:** $942$ RSNA pneumonia patients ($1,513$ radiologist-annotated bounding boxes).

![Grad-CAM Localization Metrics](docs/figures/localization_metrics.png)

| Localization Metric | Swin-Tiny Mean (95% CI) | DenseNet121 Mean (95% CI) | Difference (Swin − DenseNet) |
| :--- | :---: | :---: | :---: |
| **Pointing-Game Hit Rate** | **26.11%** (23.14% – 29.09%) | 22.19% (19.53% – 24.84%) | +3.93% (+0.11% – +7.54%) |
| **Energy Mass Inside Box** | 14.23% (13.56% – 14.95%) | **21.51%** (20.56% – 22.51%) | -7.28% (-7.77% – -6.81%) |
| **BBox Overlap IoU@0.5** | 13.56% (12.83% – 14.28%) | **18.82%** (18.01% – 19.66%) | -5.26% (-6.06% – -4.47%) |
| **BBox Overlap Dice@0.5** | 22.32% (21.25% – 23.40%) | **29.65%** (28.51% – 30.82%) | -7.33% (-8.42% – -6.23%) |

*Note:* Both models pass the Adebayo parameter-randomization sanity check ($\rho$ drops from $1.0 \to 0.049$), yet $>73\%$ of peak Grad-CAM activations fall outside radiologist bounding boxes, making Grad-CAM illustrative rather than causally diagnostic.

---

### 9.3 Retrieval Metrics (Visual CBIR & Medical Document RAG)
> **Proof Artifacts:** [`visual_retrieval_ablation_results.csv`](experiments/phase5_ablation_statistical_analysis/visual_retrieval_ablation_results.csv) | [`medical_retrieval_ablation_results.csv`](experiments/phase5_ablation_statistical_analysis/medical_retrieval_ablation_results.csv)

![Retrieval Metrics](docs/figures/retrieval_metrics.png)

#### A. Visual Radiograph Retrieval (CBIR — 600 Queries vs. 6,000 Gallery Images)
| Approach | Dim | P@1 | P@3 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen DenseNet121** | 1024-D | **69.17%** | 64.22% | **61.50%** | 58.22% | **0.035%** | **0.154%** | 0.291% | **0.7938** | **0.6027** |
| **Frozen Swin-Tiny** | 768-D | 61.67% | **64.28%** | 60.30% | **59.20%** | 0.031% | 0.151% | **0.296%** | 0.7376 | 0.6017 |
| **Spatial Baseline** | 256-D | 33.50% | 33.72% | 33.60% | 33.45% | 0.017% | 0.084% | 0.167% | 0.3525 | 0.3352 |

*Statistical Proof:* DenseNet121 outperforms Swin-Tiny in Precision@1 by $+7.50\%$ ($95\%\text{ CI } [+3.83\%, +11.17\%]$, $p = 0.0008$).

#### B. Medical Document Retrieval ($N = 24$ Clinical Queries, Deduplicated Document Ranking)
| Approach | Latency | P@1 | P@5 | R@1 | R@3 | R@5 | R@10 | MRR | mAP | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lexical (BM25)** | **0.29 ms** | **95.83%** | **25.00%** | **81.25%** | **91.67%** | **95.83%** | **97.92%** | **0.9667** | **0.9361** | **0.9550** |
| **Hybrid (RRF)** | 15.94 ms | 87.50% | 25.00% | 75.00% | 91.67% | 95.83% | 95.83% | 0.9181 | 0.8861 | 0.9134 |
| **Dense (MiniLM)** | 15.61 ms | 83.33% | 24.17% | 70.83% | 89.58% | 91.67% | 95.83% | 0.8854 | 0.8524 | 0.8882 |

---

### 9.4 Generation Metrics (Qwen2.5-1.5B-Instruct RAG Ablation)
> **Proof Artifacts:** [`rag_ablation_results.csv`](experiments/phase5_ablation_statistical_analysis/rag_ablation_results.csv) | [`phase5_1_rag_verification.csv`](experiments/phase5_1_independent_verification/tables/phase5_1_rag_verification.csv)  
> **Evaluation Scope:** $30$ clinical answers; atomic claim-level audit ($N=88$ propositions in Config C, $N=69$ in Config D).

![Generation RAG Metrics](docs/figures/generation_rag_metrics.png)

| Configuration | Factual Consistency | Strict Groundedness | Citation Precision | Citation Completeness | Unsupported-Claim Rate | Hallucination Rate | Abstention Acc. (Unanswerable) | False Abstention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A: No Retrieval (Parametric)** | 66.70% | 0.00% | 0.00% | 0.00% | 58.00% | 33.30% | 0.00% | 0.00% |
| **Config B: Retrieval w/o Citations** | 79.20% | 75.00% | 0.00% | 0.00% | 25.00% | 16.70% | 0.00% | 0.00% |
| **Config C: Retrieval w/ Citations** | 83.30% | 77.27% | 80.68% | 78.00% | 19.32% | 12.50% | 0.00% | 0.00% |
| **Config D: Evidence-Constrained RAG** | **91.70%** | **85.51%** | **86.96%** | **88.50%** | **13.04%** | **2.50%** | **66.67%** | 4.17% |

---

### 9.5 Section 5.3 Ablation Study Design: Step-by-Step Pipeline Analysis
> **Proof Artifacts:** [`end_to_end_component_analysis.md`](experiments/phase5_ablation_statistical_analysis/end_to_end_component_analysis.md) | [`phase5_final_report.md`](experiments/phase5_ablation_statistical_analysis/phase5_final_report.md)

![Section 5.3 Pipeline Ablation & Domain Shift](docs/figures/ablation_5_3_pipeline.png)

| Pipeline Stage | Added Component | Measured Capability | Measured Performance Drop / Vulnerability |
| :--- | :--- | :--- | :--- |
| **Step 1: Vision-Only** | `Swin-Tiny` / `DenseNet121` | **80.42%** / **79.72%** internal Macro-F1 ($N=4,828$) | Collapses to **32.64%** / **26.04%** Macro-F1 on external cohort ($N=842$) due to domain shift & pediatric divergence |
| **Step 2: +XAI** | `ClinFusionGradCAM` | Passes Adebayo sanity check ($\rho: 1.0 \to 0.049$) | Only **26.11%** (Swin) / **22.19%** (DenseNet) pointing-game hit rate on 1,513 RSNA boxes ($>73\%$ peaks outside pathology) |
| **Step 3: +Visual Retrieval** | `ImageRetrievalIndex` (FAISS) | **69.17%** P@1 / **0.7938** MRR (DenseNet121) | Visual similarity does not verify diagnostic correctness if query embedding is shifted; 60.7 ms full pipeline latency |
| **Step 4: +Medical RAG** | `MedicalRAG` (BM25 / MiniLM) | **0.9361** mAP / **95.83%** P@1 (BM25) | Small curated corpus ($N=12$ docs); conditions on upstream predicted class $\hat{y}$ rather than ground truth |
| **Step 5: Full System** | `Qwen2.5-1.5B-Instruct` (Config D) | **91.70%** factual consistency, **2.50%** hallucination, **13.04%** unsupported claims | **Cascading Error Vulnerability:** $P(\text{False Report} \mid \text{Classifier Error}) = 1.00$ ($888/4,828$ internal errors propagate 100% into fluent cited reports) |

---

### 9.6 External Validation Fix, Shortcut Diagnosis, Pediatric Audit & Mahalanobis Gate (Phases 5–8)
> **Proof Artifacts & Reports:** [`phase5_external_fix/report.md`](experiments/phase5_external_fix/report.md) | [`phase6_fix/phase1_summary.md`](experiments/phase6_fix/phase1_summary.md) | [`phase7_improve/phase1_summary.md`](experiments/phase7_improve/phase1_summary.md) | [`phase8_covidquex/report.md`](experiments/phase8_covidquex/report.md) | [`phase8_covidquex/audit_summary.md`](experiments/phase8_covidquex/audit_summary.md)

1. **Why Legacy External Validation Collapsed (`N=842`):**
   - `809` images were Kermany pediatric scans (ages 1–5, wide aspect ratio `1.38±0.24`) vs. `33` adult web-scraped COVID-19 scans (`3.9%` prevalence).
   - Grad-CAM on 30 random pediatric false-COVID cases showed **90.0% (27/30)** of Swin-Tiny and **80.0% (24/30)** of DenseNet121 peak activations fell **outside the lung region** (letterbox bars, outer borders, shoulders).
   - After fixing a `uint8` pHash underflow bug (`tests/test_phash.py`) and deduplicating against all `21,676` training scans, `143/842` (`25/33` COVID-19) overlapped training (`n=8` clean COVID-19 left, sensitivity `25.0%`).

![Grad-CAM Outside-Lung Shortcuts](experiments/phase5_external_fix/figures/phaseA5_gradcam_swin_tiny.png)

2. **Lung-Mask Shortcut Proof & Source Probes (`phase8_covidquex`):**
   - Evaluating the 3-seed Phase 1 clean DenseNet121 baseline on `Internal_Test_4828` with TorchXRayVision PSPNet lung masks (`area = 0.304±0.074`) showed that **blacking out the lungs completely (`background_only`) retained `0.9772 ± 0.0027` COVID-19 ROC-AUC** (`94.7%` sensitivity), whereas keeping **only the lungs (`lungs_only`)** collapsed COVID-19 ROC-AUC to **`0.6203 ± 0.0828`**.
   - Outer 16-pixel border strips alone (`208-D`, zero lung pixels) predicted internal dataset source with **`87.5%`** accuracy and `BIMCV_COVID19` vs. `unknown` in COVID-QU-Ex with **`0.9435` COVID-19 ROC-AUC** (`0.9844` from frozen embeddings).

![Lung-Mask Shortcut Bars](experiments/phase8_covidquex/figures/phase2_lung_mask_shortcut_bars.png)

3. **COVID-QU-Ex Overlap & Pediatric Contamination Audit:**
   - Of `33,920` COVID-QU-Ex scans, **`83.5%` (`28,323`)** overlapped existing splits (`pHash ≤ 8` / `cos > 0.98` / `SHA256`).
   - A frozen-embedding pediatric probe (`Kermany 809` vs. `2,000 internal adult Normal/Pneumonia`) flagged **`98.1%` (`1,287/1,312`)** of remaining CQX Train Non-COVID Pneumonia and **`88.0%` (`213/242`)** of Normal as resized (`256×256`) Kermany pediatric scans. Pre-audit `Arm B`/`Arm C` runs are **retracted** in `phase8_covidquex/report.md`.

![Top-100 Pediatric Probe Hits in COVID-QU-Ex](experiments/phase8_covidquex/figures/audit_top100_pediatric_probe.png)

4. **Mitigations (3 Seeds: `42, 123, 456`, Mean ± SD) & Mahalanobis Gate Refresh:**
   - **Lung-only masking (`Arm C-NoCQX`, clean train only):** Cut `BgOnly` shortcut AUC (`0.977 → 0.764`), halved pediatric false-COVID (`82.7% → 36.5%`) without pediatric training data, and reduced adult external gate false-abstention (`23.7% → 9.2%`), though it did not improve adult external COVID-vs-Normal AUC (`0.811 → 0.748`).
   - **Temperature scaling (`val_clean` only):** Reduced `Arm C-NoCQX` internal ECE `0.0740 → 0.0145 ± 0.0037` ($T=1.653$) and `Adult_Ext_Dedup_65` ECE `0.3170 → 0.2507 ± 0.0601`.
   - **Class-conditional Mahalanobis gate:** On the unmasked baseline (`phase5_external_fix`), achieved **`0.9750` AUROC** (`86.5%` pediatric abstention at `4.9%` in-dist false abstention, cutting pediatric cascading errors `100% → 9.1%` with Config D). On the masked `Arm C-NoCQX` embeddings, gate AUROC dropped to `0.8190 ± 0.0220` (`38.1%` pediatric abstention, `9.2%` adult external abstention), motivating a decoupled unmasked-gate + masked-classifier architecture.

![Mahalanobis OOD Gate Distributions](experiments/phase8_covidquex/figures/phase4_mahalanobis_gate_distributions.png)

---

## 10. Knowledge Base & Documentation

- **`knowledge_base/medical_corpus.json`** — Curated medical literature corpus (PubMed abstracts, radiology literature, WHO guidelines, textbook summaries) used by `MedicalRAG`.
- **`knowledge_base/external_case_references.json`** — Curated external clinical reference cases for registry correlation.
- **`docs/mathematical_formulations.md`** (`CF-DOC-MATH-01`) — Formal specifications for Swin-Tiny shifted-window attention & patch merging, $L_2$ unit-hypersphere normalization, FAISS `IndexFlatIP` $\equiv$ cosine similarity proof, and text retrieval formulations.
- **`docs/ClinFusionAI_Proposed_Model_Explanation.html`** & **`docs/ClinFusionAI_Proposed_Model_Explanation.pdf`** (and root `ClinFusionAI_Proposed_Model_Explanation.pdf`, generated via `generate_pdf.py`).

---

## 11. Testing & Verification (`tests/`)

| Script | Purpose |
| :--- | :--- |
| `tests/verify_phase0.py` | Phase 0 environment and baseline sanity verification |
| `tests/create_mock_data.py` | Generates mock data for isolated pipeline testing |
| `tests/test_dataloader.py` | Verifies PyTorch dataset loading, splits, and transforms |
| `tests/test_dataset_reliability.py` | Tests manifest integrity, deduplication, and split isolation |
| `tests/test_model_upgrades.py` | Verifies multi-backbone `ClinFusionModel` initialization, feature extraction, and checkpoint loading |
| `tests/test_mathematical_formulations.py` | Validates $L_2$ normalization, FAISS cosine equivalence, and metric calculations |
| `tests/test_statistical_validation.py` | Verifies paired statistical tests and confidence interval computations |

---

## 12. Setup & Running Locally

### Prerequisites
- Python 3.10+ with PyTorch (CUDA recommended), `timm`, `transformers`, `sentence-transformers`, `faiss-cpu` / `faiss-gpu`, `fastapi`, `uvicorn`, `opencv-python`, `pillow`
- Node.js 18+ and `npm` (for `frontend/`)

### 1. Download the Local LLM (`Qwen2.5-1.5B-Instruct`)
```bash
python src/llm/download_model.py
```
This downloads `Qwen/Qwen2.5-1.5B-Instruct` (FP16, ~3 GB) into `models/Qwen2.5-1.5B-Instruct/`.

### 2. Build the Medical RAG Index (if not already present)
```bash
python src/rag/build_and_test_rag.py
```
Ensure your trained model checkpoints (`checkpoints/best_swin_tiny.pth`, `best_densenet121.pth`, `best_resnet50.pth`, `best_efficientnet_b0.pth`) and FAISS visual index (`vector_db/cxr_faiss.index`, `vector_db/cxr_metadata.json`) are in place.

### 3. Install Frontend Dependencies
```bash
cd frontend
npm install
```

### 4. Launch Backend & Frontend

**Option A — Windows One-Click Launcher (`start_system.bat`):**
```bat
start_system.bat
```
This starts the synchronous backend (`src/api/simple_server.py`) on `http://127.0.0.1:8000` and the Vite React frontend on `http://localhost:5173/`.

**Option B — Manual Startup (FastAPI or Simple Server):**
```bash
# Terminal 1: Backend (FastAPI on port 8000)
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
# OR on Windows to avoid ASGI Error 1455:
python src/api/simple_server.py

# Terminal 2: Frontend (port 5173)
cd frontend
npm run dev
```
Open `http://localhost:5173/` in your browser.

---

## 13. Excluded Large Artifacts (`.gitignore`)

To keep the repository lightweight and within GitHub's 100 MB per-file limit, [.gitignore](.gitignore) excludes:
- `datasets/` (raw radiograph datasets and embedded dataset repositories)
- `models/Qwen2.5-1.5B-Instruct/` (local LLM weights)
- `checkpoints/`, `vector_db/`, `embeddings/` and binary weights/indices (`*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.onnx`, `*.h5`, `*.index`)
- `duplicate_detection_report.csv` (137 MB generated CSVs exceeding GitHub's 100 MB limit)
- `venv/`, `node_modules/`, `.env`, `logs/`, `cache/`, `outputs/`, `catboost_info/`
