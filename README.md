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

---

## 9. Key Empirical Findings

From `experiments/phase6_manuscript_preparation/abstract.md`:

- **Cohort Reconstruction:** 32,018 radiographs across four public repositories (`Train`: 21,676; `Val`: 4,672; `Internal Test`: 4,828; `Quarantined External`: 842).
- **Internal Classification Parity:** On the internal test set ($N=4,828$, 3 seeds), **Swin-Tiny** achieved $80.42\% \pm 0.80\%$ Macro-F1 vs **DenseNet121** $79.72\% \pm 0.52\%$ (difference $+0.70\%$, $95\%\text{ CI } [-2.46\%, +3.86\%]$, $p = 0.4402$ — not statistically significant), while DenseNet121 uses $4\times$ fewer parameters (6.96M vs 27.52M).
- **Visual Retrieval (CBIR):** **DenseNet121** significantly outperformed Swin-Tiny on 600 test queries against 6,000 gallery images (**Precision@1:** $69.17\%$ vs $61.67\%$, $+7.50\%$, $95\%\text{ CI } [+3.83\%, +11.17\%]$, $p = 0.0008$).
- **Medical Literature Retrieval:** Lexical **BM25** outperformed dense **MiniLM** on exact clinical headings (**mAP:** $0.9361$ vs $0.8524$, $p = 0.0408$).
- **Evidence-Constrained RAG:** Reduced unsupported atomic claims to $13.04\%$ across 157 propositions with $66.67\%$ abstention on unanswerable queries, though upstream classification errors unconditionally propagate into generated reports.
- **Explainability Limits:** Grad-CAM pointing-game hit rates against 942 radiologist-annotated RSNA pneumonia bounding boxes were only $26.11\%$ (Swin-Tiny) and $22.19\%$ (DenseNet121), with $>73\%$ of peak activations falling outside annotated pathology regions.
- **External Validation Collapse:** On the locked external cohort ($N=842$), accuracy collapsed to **$38.12\%$** (Swin-Tiny) and **$30.64\%$** (DenseNet121) (Macro-F1: $32.64\%$ and $26.04\%$) due to unmodeled domain shift, pediatric anatomical divergence, and demographic-source confounding.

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
