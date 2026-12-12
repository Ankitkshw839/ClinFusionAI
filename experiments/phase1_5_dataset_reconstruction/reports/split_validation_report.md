# ClinFusion AI — Phase 1.5: Reconstructed Split Validation Report

## 1. Split Construction Protocol
Splitting was executed using group-aware stratified partitioning (`StratifiedGroupKFold`) based on unique `leakage_group_id`. Every duplicate pair, near-duplicate pair, and longitudinal patient study is strictly quarantined within a single split.

## 2. Reconstructed Split Summary

| Split | Total Images | Unique Groups | Normal (0) | Non-COVID Pneumonia (1) | COVID-19 (2) | Sources |
|---|---|---|---|---|---|---|
| Train | 21,676 | 19,300 | 14,383 | 4,367 | 2,926 | RSNA: 18545, COVID-19 Radiography: 2526, Cohen et al.: 521, Hawking32/Sethy: 84 |
| Validation | 4,672 | 4,253 | 3,099 | 924 | 649 | RSNA: 3977, COVID-19 Radiography: 555, Cohen et al.: 125, Hawking32/Sethy: 15 |
| Internal Test | 4,828 | 4,273 | 3,221 | 979 | 628 | RSNA: 4162, COVID-19 Radiography: 535, Cohen et al.: 118, Hawking32/Sethy: 13 |
| External Test | 842 | 783 | 304 | 505 | 33 | Hawking32/Sethy: 842 |

## 3. Leakage Verification Results
- **Train vs Validation Group Overlap:** 0 (PASSED)
- **Train vs Internal Test Group Overlap:** 0 (PASSED)
- **Validation vs Internal Test Group Overlap:** 0 (PASSED)
- **Train vs External Test Group Overlap:** 0 (PASSED)

Cross-split patient leakage: **0.00%**
Cross-split duplicate leakage: **0.00%**

Manifests generated:
- `file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/manifests/train_manifest.csv`
- `file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/manifests/val_manifest.csv`
- `file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv`
- `file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/manifests/external_test_manifest.csv`
