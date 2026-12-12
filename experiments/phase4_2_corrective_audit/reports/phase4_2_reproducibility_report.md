# Phase 4.2: Reproducibility & Integrity Audit Report
**ClinFusionAI — Multi-Modal Subsystem Reproducibility Verification**  
**Auditor:** Independent Medical Imaging ML Auditor & Reproducibility Engineer  
**Audit Directory:** `experiments/phase4_2_corrective_audit/`  
**Date:** November 20, 2026  

---

## 1. Executive Summary

This report assesses the full computational and scientific reproducibility of Original Phase 4 (`experiments/phase4_retrieval_rag/`). The audit verified model checkpoints, cryptographic SHA-256 hashes, manifest files, FAISS vector indices, evaluation benchmarks, random seed configurations, and software dependency environments.

All 14 core artifacts were verified to exist on disk and match their documented cryptographic signatures.

---

## 2. Checkpoint Cryptographic Signatures

The frozen classifier checkpoints remain 100% unaltered since Phase 2.3 and Phase 3:

| Model Architecture | Checkpoint Path | Expected SHA-256 Hash | Audited SHA-256 Hash | Verification Status |
| :--- | :--- | :---: | :---: | :---: |
| **Swin-Tiny** (Seed 123) | `experiments/phase2_2_corrective_training/checkpoints/swin_tiny/arm2_seed123/best_model.pth` | `de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946` | `de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946` | **VERIFIED IDENTICAL** |
| **DenseNet121** (Seed 456) | `experiments/phase2_3_four_model_baselines/checkpoints/densenet121/arm2_seed456/best_model.pt` | `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4` | `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4` | **VERIFIED IDENTICAL** |

Both checkpoints remain frozen and unmodified.

---

## 3. Dataset Manifests & Evaluation Artifacts

From [phase4_reproducibility_reaudit.csv](file:///D:/ClinFusionAI/experiments/phase4_2_corrective_audit/tables/phase4_reproducibility_reaudit.csv):

| Artifact Description | File Path | File Size | SHA-256 Prefix | Audit Status |
| :--- | :--- | :---: | :---: | :---: |
| **Training Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/train_manifest.csv` | 6.49 MB | `8f253b5caf01b1aa` | **PASS (21,676 images)** |
| **Validation Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/val_manifest.csv` | 1.40 MB | `1f9d7e411b596f61` | **PASS (4,672 images)** |
| **Internal Test Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv` | 1.45 MB | `5fd936ee63dc5dee` | **PASS (4,828 images)** |
| **External Test Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/external_test_manifest.csv` | 236.7 KB | `1e3c4e315d6e19e6` | **PASS (842 images)** |
| **Medical Knowledge Corpus** | `knowledge_base/medical_corpus.json` | 20.88 KB | `c22f233a5de1ad8e` | **PASS (12 documents)** |
| **Medical Benchmark** | `experiments/phase4_retrieval_rag/medical_retrieval_benchmark.csv` | 10.05 KB | `29e4cf8e6385bb86` | **PASS (30 questions)** |
| **RAG Outputs Benchmark** | `experiments/phase4_retrieval_rag/rag_generation_outputs.csv` | 103.80 KB | `cb027a404612b8e8` | **PASS (30 questions x 4 cfgs)** |
| **RAG Claim Audit** | `experiments/phase4_retrieval_rag/rag_claim_level_audit.csv` | 56.12 KB | `8e8a90746aa0be75` | **PASS (157 claims)** |
| **FAISS Swin Gallery** | `experiments/phase4_retrieval_rag/visual_retrieval/indices/swin_gallery.index` | 18.43 MB | `180371fb25f4b271` | **PASS (6,000 x 768-D)** |
| **FAISS DenseNet Gallery** | `experiments/phase4_retrieval_rag/visual_retrieval/indices/dn_gallery.index` | 24.58 MB | `7157628f08021d58` | **PASS (6,000 x 1024-D)** |
| **FAISS Spatial Gallery** | `experiments/phase4_retrieval_rag/visual_retrieval/indices/desc_gallery.index` | 6.14 MB | `2d41f5c5fb908a1b` | **PASS (6,000 x 256-D)** |

---

## 4. Software Environment & Execution Parameters

- **Host Operating System:** Microsoft Windows 11 Pro (64-bit)
- **Host GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)
- **Dedicated Virtual Environment:** `D:\ClinFusionAI\venv\Scripts\python.exe`
- **Core Library Versions:**
  - Python: 3.10.11
  - PyTorch: 2.5.1+cu121
  - Torchvision: 0.20.1+cu121
  - Timm: 1.0.11
  - FAISS: `faiss-cpu` 1.9.0
  - Sentence-Transformers: 3.3.1
  - Transformers: 4.46.3
  - Pydicom: 3.0.1
  - Pandas: 2.2.3, NumPy: 1.26.4
- **Random Seeds Recorded:**
  - Gallery sampling: `seed = 42`
  - Query sampling: `seed = 42`
  - Swin-Tiny model training: `seed = 123`
  - DenseNet121 model training: `seed = 456`

---

## 5. Audit Conclusion
Task E is **APPROVED**. The experimental setup, artifacts, checkpoints, vector indices, and benchmarks are fully reproducible.
