# ClinFusion AI — Phase 1.5: Image Deduplication & Grouping Audit Report

## 1. Overview
A total of 32018 valid images across all sources were audited using cryptographic pixel SHA-256 and 64-bit perceptual difference/average hashing.

## 2. Duplicate Detection Summary
- **Exact Duplicate Pairs (Pixel SHA-256):** 164
- **Perceptual / Near-Duplicate Pairs (dHash/aHash Hamming $\le$ 3):** 4454
- **Total Unique Duplicate Pairs:** 4454
- **Cross-Dataset Duplicate Pairs:** 1178

## 3. Cross-Dataset Overlaps & Scraping Verification
Cross-dataset duplicate detection empirically verified:
- Overlap between Kaggle COVID-19 Radiography and Cohen et al. repository (identifying scraped web publications).
- RSNA internal duplicate pairs (84 pairs verified).
- Total leakage-proof clusters formed: 28609 independent patient/duplicate groups.

## 4. Guarantee Against Split Contamination
All members of every duplicate pair and all images from the same authentic patient are unified into the identical `leakage_group_id`. Group-aware stratified splitting guarantees zero cross-split leakage.
