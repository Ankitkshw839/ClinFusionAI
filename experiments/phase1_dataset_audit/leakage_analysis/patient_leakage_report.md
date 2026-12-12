# Patient-Level Leakage & Data Partition Integrity Validation Report

## Executive Verdict
- **RSNA Pneumonia Cohort**: **CONFIRMED** patient-independent split. All 26,684 images have authentic, distinct patient GUIDs matching DICOM metadata, with zero patient overlap between train, val, and test splits.
- **COVID-19 Radiography Cohort**: **UNABLE TO VERIFY / HIGH RISK**. Metadata lacks patient identifiers. The project assigned pseudo-patient IDs (`COVID-1` ... `COVID-3616`) based solely on filename stems. Consequently, the COVID-19 partition is an **image-level split**, not a genuine patient-level split. Multi-encounter or multi-view radiographs of the same patient scraped from online repositories may cross split boundaries.
- **Nominal String-ID Overlap**: 0 images.
- **Cross-Split Duplicate Image Leaks**: 105148 detected pairs.

## Recommendations for Journal Publication
1. **Revise Methodology Section**: Explicitly state that patient-level splitting is strictly verified for the RSNA cohort, while the COVID-19 cohort was partitioned at the study/image level due to public metadata constraints.
2. **Do Not Claim Complete Patient Independence**: Reviewers in Q1-Q3 medical imaging journals will immediately flag claims of 30,300 unique patients when one cohort is the Kaggle COVID-19 Radiography dataset. Transparent reporting of this limitation is required.
