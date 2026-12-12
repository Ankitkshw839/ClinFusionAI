# Phase 5: Existing Evidence Inventory & Artifact Audit
**ClinFusionAI — Multi-Modal Chest Radiograph Diagnostic System**  
**Document ID:** `CF-P5-INV-01`  
**Phase:** Phase 5 — Ablation and Statistical Analysis  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor & Experimental Statistician  

---

## 1. Executive Summary

In accordance with Phase 5 Step 0, this document provides a comprehensive inventory of all pre-existing experimental artifacts, frozen checkpoints, full-test prediction files, retrieval rankings, RAG generation outputs, and statistical evaluations across Phases 1 through 4.2.1.

Every proposed ablation in Phase 5 is cross-referenced against physically existing, verified artifacts on disk (`D:\ClinFusionAI`). No synthetic data, missing runs, or unverified results will be manufactured.

---

## 2. Model Checkpoints & Cryptographic Verification

All classification models evaluate frozen checkpoints trained in Phase 2.2 and Phase 2.3. Their cryptographic SHA-256 hashes were independently audited in Phase 2.4, Phase 3.1, and Phase 4.2:

| Architecture | Training Phase | Checkpoint Path | Parameters | Checkpoint SHA-256 Hash | Verification Status |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Swin-Tiny** (Seed 123) | Phase 2.2 (E08) | `experiments/phase2_2_corrective_training/checkpoints/swin_tiny/arm2_seed123/best_model.pth` | 27.5M | `de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946` | **FROZEN / AUDITED** |
| **DenseNet121** (Seed 456) | Phase 2.3 (DN456)| `experiments/phase2_3_four_model_baselines/checkpoints/densenet121/arm2_seed456/best_model.pt` | 6.95M | `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4` | **FROZEN / AUDITED** |
| **DenseNet121** (Seed 42) | Phase 2.3 (DN042)| `experiments/phase2_3_four_model_baselines/checkpoints/densenet121/arm2_seed42/best_model.pt` | 6.95M | `88e5b47a114b0b14c387bdf5144b679a953e6b22cbbbb82348ff98e723e71d37` | **FROZEN / AUDITED** |
| **DenseNet121** (Seed 123) | Phase 2.3 (DN123)| `experiments/phase2_3_four_model_baselines/checkpoints/densenet121/arm2_seed123/best_model.pt` | 6.95M | `792c3a5c1f0d3e2307ef0cbba793b8602b1f8ebf955d5b7410065796bcf72c21` | **FROZEN / AUDITED** |
| **ResNet50** (Seed 42) | Phase 2.3 (RN042)| `experiments/phase2_3_four_model_baselines/checkpoints/resnet50/arm2_seed42/best_model.pt` | 23.5M | `25bc307eb8e49d8c36e84d43e265c71d2bcae035049cf1a7c5c2a12918cae7d7` | **FROZEN / AUDITED** |
| **ResNet50** (Seed 123) | Phase 2.3 (RN123)| `experiments/phase2_3_four_model_baselines/checkpoints/resnet50/arm2_seed123/best_model.pt` | 23.5M | `e2a4be52f6c0e08f237ee3d5371c69994c65e09f5fa01ec01c7ba1420792cb86` | **FROZEN / AUDITED** |
| **ResNet50** (Seed 456) | Phase 2.3 (RN456)| `experiments/phase2_3_four_model_baselines/checkpoints/resnet50/arm2_seed456/best_model.pt` | 23.5M | `a5f4bb5b67e81cc5998188151ffef3b555d49e6fcf0ee6b60763261642845c61` | **FROZEN / AUDITED** |
| **EfficientNet-B0** (Seed 42)| Phase 2.2 (E01) | `experiments/phase2_2_corrective_training/checkpoints/efficientnet_b0/arm2_seed42/best_model.pth` | 4.01M | `81d4cb804b4d6eb2b5c00e625a6b0c67e8a936a29e46a7be7e3998fbe8402db7` | **FROZEN / AUDITED** |
| **EfficientNet-B0** (Seed 123)| Phase 2.2 (E02) | `experiments/phase2_2_corrective_training/checkpoints/efficientnet_b0/arm2_seed123/best_model.pth` | 4.01M | `e837ad42861e6c38cefc5cf6f021bc78a0c24209c11867160ca183eb9e51cce6` | **FROZEN / AUDITED** |
| **EfficientNet-B0** (Seed 456)| Phase 2.2 (E03) | `experiments/phase2_2_corrective_training/checkpoints/efficientnet_b0/arm2_seed456/best_model.pth` | 4.01M | `9ef751e06d649ba3ecbc6721516e88510ff3da671f654f5900508e622b75a6c0` | **FROZEN / AUDITED** |
| **Swin-Tiny** (Seed 42) | Phase 2.2 (E07) | `experiments/phase2_2_corrective_training/checkpoints/swin_tiny/arm2_seed42/best_model.pth` | 27.5M | `a3915bc5c99e4313fa48fc796122d1109be76ba7cbbeee2fceb38c29ae82ae44` | **FROZEN / AUDITED** |
| **Swin-Tiny** (Seed 456) | Phase 2.2 (E09) | `experiments/phase2_2_corrective_training/checkpoints/swin_tiny/arm2_seed456/best_model.pth` | 27.5M | `61f1aeefcfb8813fa316d97a61c565d70656a908a8a25c15e5a2db39f40078b5` | **FROZEN / AUDITED** |

---

## 3. Dataset Splits & Manifest Inventory

| Manifest Description | Manifest File Path | Record Count | Class Composition | Verified Split Integrity |
| :--- | :--- | :---: | :--- | :---: |
| **Training Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/train_manifest.csv` | 21,676 | Normal: 7,208; Pneumonia: 7,248; COVID-19: 7,220 | Clean, deduplicated |
| **Validation Manifest** | `experiments/phase1_5_dataset_reconstruction/manifests/val_manifest.csv` | 4,672 | Normal: 1,557; Pneumonia: 1,563; COVID-19: 1,552 | Zero train overlap |
| **Internal Test Manifest**| `experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv` | 4,828 | Normal: 3,217; Pneumonia: 981; COVID-19: 630 | Natural clinical prevalence |
| **External Test Manifest**| `experiments/phase1_5_dataset_reconstruction/manifests/external_test_manifest.csv` | 842 | Normal: 234; Pneumonia: 575; COVID-19: 33 | **LOCKED / QUARANTINED** |

---

## 4. Per-Image Model Prediction Files Inventory

For all 12 Arm2 models, full per-image test predictions on all 4,828 internal test radiographs exist in `experiments/phase2_3_four_model_baselines/results/predictions/`:

| Prediction File Name | Architecture | Preprocessing | Seed | Evaluated Images | Columns Present |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `resnet50_arm2_seed42_full_test_predictions.csv` | ResNet50 | Arm2 | 42 | 4,828 | `image_identifier, source_dataset, y_true, y_pred, prob_normal, prob_pneumonia, prob_covid` |
| `resnet50_arm2_seed123_full_test_predictions.csv` | ResNet50 | Arm2 | 123 | 4,828 | Same |
| `resnet50_arm2_seed456_full_test_predictions.csv` | ResNet50 | Arm2 | 456 | 4,828 | Same |
| `densenet121_arm2_seed42_full_test_predictions.csv` | DenseNet121 | Arm2 | 42 | 4,828 | Same |
| `densenet121_arm2_seed123_full_test_predictions.csv`| DenseNet121 | Arm2 | 123 | 4,828 | Same |
| `densenet121_arm2_seed456_full_test_predictions.csv`| DenseNet121 | Arm2 | 456 | 4,828 | Same |
| `efficientnet_b0_arm2_seed42_full_test_predictions.csv` | EfficientNet-B0 | Arm2 | 42 | 4,828 | Same |
| `efficientnet_b0_arm2_seed123_full_test_predictions.csv`| EfficientNet-B0 | Arm2 | 123 | 4,828 | Same |
| `efficientnet_b0_arm2_seed456_full_test_predictions.csv`| EfficientNet-B0 | Arm2 | 456 | 4,828 | Same |
| `swin_tiny_arm2_seed42_full_test_predictions.csv` | Swin-Tiny | Arm2 | 42 | 4,828 | Same |
| `swin_tiny_arm2_seed123_full_test_predictions.csv` | Swin-Tiny | Arm2 | 123 | 4,828 | Same |
| `swin_tiny_arm2_seed456_full_test_predictions.csv` | Swin-Tiny | Arm2 | 456 | 4,828 | Same |

For Arm4 vs Arm2 preprocessing ablation:
- `experiments/phase2_2_corrective_training/results/experiment_results.csv`: Contains full validation and test summary metrics for E01–E12 (EfficientNet-B0 and Swin-Tiny on Arm2 and Arm4 across seeds 42, 123, 456).
- `experiments/phase2_2_corrective_training/results/per_class_metrics.csv`: Contains full per-class sensitivity, specificity, PPV, and F1 across all E01–E12.
- `experiments/phase2_2_corrective_training/results/training_history/`: Contains epoch-by-epoch loss and validation metrics for all 12 runs.

---

## 5. Retrieval & RAG Artifact Inventory

From Phase 4, Phase 4.2, and Phase 4.2.1:
1. **Visual Retrieval Gallery Indices:**
   - `swin_gallery.index` (6,000 vectors $\times$ 768-D)
   - `dn_gallery.index` (6,000 vectors $\times$ 1024-D)
   - `desc_gallery.index` (6,000 vectors $\times$ 256-D)
2. **Medical Knowledge Corpus:**
   - `knowledge_base/medical_corpus.json` (12 verified medical reference documents, chunked into 45 passages)
3. **Medical Benchmark:**
   - `experiments/phase4_retrieval_rag/medical_retrieval_benchmark.csv` (30 questions: 24 answerable, 6 unanswerable)
4. **RAG Generated Outputs:**
   - `experiments/phase4_retrieval_rag/rag_generation_outputs.csv` (120 generated answers: 30 questions $\times$ 4 configurations)
5. **Atomic Claim Annotations:**
   - `experiments/phase4_retrieval_rag/rag_claim_level_audit.csv` (157 atomic propositions: 88 for Config C, 69 for Config D)
6. **Reconciled Statistical Benchmarks:**
   - `experiments/phase4_2_corrective_audit/final_reconciliation/patient_identity_reconciliation.csv`
   - `experiments/phase4_2_corrective_audit/final_reconciliation/medical_retrieval_paired_statistics.csv`
   - `experiments/phase4_2_corrective_audit/final_reconciliation/visual_retrieval_paired_statistics.csv`
   - `experiments/phase4_2_corrective_audit/final_reconciliation/latency_reconciliation.csv`

---

## 6. Explainability Artifact Inventory

From Phase 3 and Phase 3.1:
- `experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv`: Contains Pointing Game hit rates, Energy mass inside bounding boxes, and IoU/Dice proxies for Swin-Tiny and DenseNet121 on RSNA pneumonia bounding boxes ($N=942$).
- `experiments/phase3_explainability/visualizations/parameter_randomization_test.png`: Adebayo cascading weight randomization test.
- `experiments/phase3_1_corrective_audit/explainability_sanity_reaudit.md`: Verification of cascading weight destruction (correlation dropping from $1.0000 \to 0.0493$).

---

## 7. Feasibility Matrix for Proposed Phase 5 Ablations

| Proposed Ablation Task | Artifacts Required | Artifacts Available on Disk? | Action Required |
| :--- | :--- | :---: | :--- |
| **A. Architecture Ablation** | 12 full test prediction files (4 architectures $\times$ 3 seeds) | **YES (100% available)** | Evaluate paired performance, ROC-AUC, confusion matrices, bootstrap uncertainty. |
| **B. Preprocessing Ablation** | Arm2 vs Arm4 results (E01–E12) and per-class metrics | **YES (100% available)** | Analyze macro-F1, per-class sensitivity/specificity, confidence distributions. |
| **C. Visual Retrieval Ablation**| 600 query evaluations on Swin, DenseNet, and Spatial baseline | **YES (100% available)** | Statistical paired bootstrap across seeds and patient subsets. |
| **D. Medical Retrieval Ablation**| 24 answerable questions evaluated on BM25, MiniLM, RRF | **YES (100% available)** | Paired bootstrap differences in mAP, nDCG@10, Recall@5. |
| **E. RAG Configuration Ablation**| 120 answers (Configs A–D) and 157 claim annotations (Configs C–D) | **YES (100% available)** | Formalize answer-level vs claim-level metrics with exact denominators. |
| **F. Explainability Analysis** | Pointing game, mass inside box, Adebayo randomization data | **YES (100% available)** | Re-audit localization utility vs visual illustration. |
| **G. End-to-End System Analysis**| End-to-end trace cases, cascading failure logs | **YES (100% available)** | Map component contributions and cascading failure probabilities. |

**Conclusion:** All 7 proposed ablations can be rigorously conducted using existing frozen artifacts without any new training, fine-tuning, or external data contamination.
