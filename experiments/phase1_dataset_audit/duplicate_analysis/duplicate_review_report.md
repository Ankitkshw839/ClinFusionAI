# Duplicate and Near-Duplicate Image Review Report

## 1. Executive Summary
- **Total Images Analyzed:** 30,300
- **Exact File MD5 Duplicates:** 68
- **Exact Pixel Array Duplicates:** 84
- **Perceptual Matches (Hamming Distance ≤ 2):** 308991
- **Total Unique Flagged Pairs:** 308991
- **Cross-Split Leakage Pairs:** 105148
- **Cross-Dataset Overlap Pairs (RSNA vs COVID-19):** 44591
- **Conflicting Label Pairs:** 89255

## 2. Integrity Assessment
> [!WARNING] **Cross-Split Near-Duplicates Detected**: 105148 image pair(s) exhibit near-identical visual fingerprints (Hamming distance ≤ 2) across train, validation, and test splits. In a medical imaging context, these represent either multi-exposure radiographs from the same patient or repeated web-scraped images with minor compression differences.
> [!IMPORTANT] **Cross-Dataset Collision**: 44591 image pair(s) appear across RSNA and COVID-19 datasets.

## 3. Recommended Manual Review Protocol
1. **Never automatically delete images based solely on similarity hashes**: In chest radiography, different patients with standard PA projections of normal lung anatomy can exhibit naturally high structural similarity without being the same patient.
2. **Priority 1 (Cross-Split Leaks)**: Any pair where `cross_split_leakage == True` must be visually inspected. If verified as identical or multi-frame series from the same patient, the instance in the test/validation set must be pruned.
3. **Priority 2 (Conflicting Labels)**: Any pair where `label_mismatch == True` (e.g. one labeled Normal, other Pneumonia) requires radiological ground truth adjudication.
4. **Priority 3 (Perceptual Exact Matches Hamming = 0)**: Inspect images with identical dHash to detect re-scanned or re-compressed uploads in the COVID-19 cohort.

Detailed pair-by-pair data has been persisted to `results/duplicate_detection_report.csv`.