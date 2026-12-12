# ClinFusionAI — Phase 4: Model Checkpoint Integrity & Pre-Execution Verification Report
**Document ID:** `CF-P4-REP-02`  
**Phase:** Phase 4 — Locked External Validation  
**Date:** November 20, 2026  
**Auditor / Reproducibility Lead:** Senior Medical-Imaging AI Researcher & Independent Auditor  
**Machine-Readable Artifact:** [checkpoint_integrity_report.json](file:///D:/ClinFusionAI/experiments/phase4_external_validation/integrity/checkpoint_integrity_report.json)  
**Configuration Artifact:** [locked_external_eval_config.json](file:///D:/ClinFusionAI/experiments/phase4_external_validation/configs/locked_external_eval_config.json)

---

## 1. Executive Summary

In accordance with strict clinical AI evaluation protocols, model weights and inference configurations were cryptographically locked prior to unsealing the external test dataset. Both models were verified against baseline hashes from Phase 2.4 and Phase 3.1:

| Verification Dimension | Swin-Tiny (Primary Vision Transformer) | DenseNet121 (Reference CNN) | Audit Verdict |
|:---|:---|:---|:---:|
| **Experiment & Checkpoint Tag** | Experiment `E08`, Seed `123` | Experiment `DN121_S456`, Seed `456` | **VERIFIED** |
| **Physical File Path** | `experiments/phase2_2_corrective_training/checkpoints/swin_tiny/arm2_seed123/best_model.pth` | `experiments/phase2_3_four_model_baselines/checkpoints/densenet121/arm2_seed456/best_model.pt` | **VERIFIED** |
| **Cryptographic SHA-256** | `de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946` | `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4` | **MATCH (100% Frozen)** |
| **Architecture Definition** | `swin_tiny_patch4_window7_224` (timm) | `densenet121` (timm) | **VERIFIED** |
| **Total Parameter Count** | 27,521,661 parameters | 7,040,700 parameters | **VERIFIED** |
| **Class Projection Head** | Linear ($768 \to 3$) | Linear ($1024 \to 3$) | **VERIFIED** |
| **Validation Calibration Temp**| $T = 1.2687538862228394$ | $T = 1.1301144361495972$ | **FROZEN FROM VAL SPLIT** |
| **Preprocessing Integrity** | Arm 2 Canonical (Letterbox 224x224, Bicubic, ImageNet Norm, No CLAHE) | Arm 2 Canonical (Letterbox 224x224, Bicubic, ImageNet Norm, No CLAHE) | **CANONICAL IDENTICAL** |

---

## 2. Protocol Governance Guarantees

Before initiating the single locked inference pass on the 842 external images, the following guarantees are enacted:
1. **Zero Retraining or Fine-Tuning**: Both checkpoints are loaded in strict `eval()` mode. Gradient tracking is disabled (`torch.no_grad()`).
2. **Zero Threshold Tuning**: Predictions are assigned using the standard unweighted argmax rule ($\hat{y} = \arg\max_k p_k$). No thresholds were adjusted after observing external performance.
3. **Zero Post-Hoc Temperature Fitting**: Temperature scaling uses the frozen validation-derived temperatures ($T = 1.2688$ for Swin, $T = 1.1301$ for DenseNet) determined on `val_manifest.csv` during Phase 3. No external data was used for calibration.
4. **Zero Sample Exclusion**: All 842 images in `external_test_manifest.csv` are included in the evaluation. No outlier or difficult case removal is permitted.
