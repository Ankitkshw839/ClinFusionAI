# ClinFusionAI — Phase 6.10: Final Manuscript Corrections & Evidence Audit Report

**Audit Directory:** `experiments/phase6_10_final_manuscript_corrections/`  
**Date:** November 20, 2026  
**Auditor:** Independent Medical Imaging ML Auditor, Statistical Research Engineer, and Reproducibility Reviewer  
**Scope:** Verification and reconciliation of four targeted peer-review concerns on `manuscript_draft_v1.md`, creation of verified `manuscript_draft_v2.md`, and complete traceability audit.

---

## 1. Executive Summary

Phase 6.10 was initiated to perform targeted evidence reconciliation for four specific scientific issues identified in the initial draft of the ClinFusionAI manuscript (`manuscript_draft_v1.md`):

1. **Issue A (RSNA Localization Denominators):** Ambiguity regarding whether $N = 942$ represented patient images or bounding boxes.
2. **Issue B (Medical Retrieval Statistics Discrepancy):** Discrepancy between the paired bootstrap p-value in Phase 4.2.1 ($p = 0.0408$) and a hardcoded comment in Phase 5.1 ($p = 0.0072$).
3. **Issue C (RAG Comparative Claim Validity):** Inappropriate inferential language ("significantly reduced") comparing Config C and Config D unsupported claim rates without a paired statistical test over identical denominators.
4. **Issue D (Bibliographic Verification of All 18 References):** Need for independent verification of all 18 scholarly citations in the manuscript, expanding beyond the 15 items in `references_to_verify.csv`.

**Audit Outcome:** **PASS**.  
All four targeted issues have been rigorously investigated, reconciled against raw artifact logs, and documented in dedicated technical notes. `manuscript_draft_v1.md` remains strictly preserved and unmodified. A clean, corrected `manuscript_draft_v2.md` has been produced, accompanied by a comprehensive change log (`phase6_10_correction_log.csv`) and reference audit ledger (`reference_verification_audit.csv`).

---

## 2. Evidence Audit: Issue A (RSNA Localization Denominators)

### 2.1 Audit Findings
- **Data Source:** `experiments/phase3_explainability/results/localization/rsna_pneumonia_localization_results.csv`
- **Pipeline Implementation:** `experiments/phase3_explainability/scripts/run_phase3_pipeline.py` (lines 237–324)
- **Metrics Computation:** `experiments/phase3_explainability/phase3_core/localization/metrics.py`

### 2.2 Numerical Reconciliation
- **Total Patient Images Evaluated:** $N = 942$ unique patient images (all unique patient IDs).
- **Total Ground-Truth Bounding Boxes:** $1,513$ radiologist-drawn bounding boxes.
- **Distribution of Bounding Boxes per Image:**
  - 1 bounding box: $389$ images
  - 2 bounding boxes: $537$ images
  - 3 bounding boxes: $14$ images
  - 4 bounding boxes: $2$ images
  - **Sum:** $(389 \times 1) + (537 \times 2) + (14 \times 3) + (2 \times 4) = 389 + 1,074 + 42 + 8 = 1,513$ boxes.

### 2.3 Computational Unit of Analysis
The localization pipeline evaluates metrics at the **image level**, not per individual bounding box:
1. `compute_pointing_game_hit`: Checks whether the argmax CAM peak coordinate falls within *any* of the annotated boxes for that image (binary outcome per image).
2. `create_binary_mask_from_bboxes`: Merges all bounding boxes for an image into a single union mask on the $224 \times 224$ canvas.
3. `compute_heatmap_mass_inside` and `compute_thresholded_localization_metrics`: Computed against this merged binary mask.

All means, standard deviations, and bootstrap confidence intervals reported in `localization_recomputed_metrics.csv` are calculated across $N = 942$ image observations.

### 2.4 Manuscript Reconciliation
In `manuscript_draft_v2.md`, the text was corrected across the Abstract, Section 1, Section 3.6, Section 4.4, and Table 3 caption to explicitly state:
- $N = 942$ RSNA test images containing $1,513$ radiologist-annotated bounding boxes.
- Explicit notation that multiple boxes per image were unified into a composite ground-truth mask.

---

## 3. Evidence Audit: Issue B (Medical Document Retrieval Statistics)

### 3.1 Audit Findings
- **Authoritative CSV:** `experiments/phase4_2_corrective_audit/final_reconciliation/medical_retrieval_paired_statistics.csv`
- **Phase 5.1 Verification Script:** `experiments/phase5_1_independent_verification/scripts/run_phase5_1_verification.py`

### 3.2 Root Cause Analysis
- The Phase 4.2.1 paired bootstrap script executed $B = 2,500$ paired resamples across the 24 answerable guideline queries under deduplicated document ranking mode.
- Output recorded in `medical_retrieval_paired_statistics.csv`:
  - **BM25 vs MiniLM mAP difference:** $+0.0837$ ($95\%\text{ CI: } [+0.0028, +0.1785]$)
  - **Two-sided paired bootstrap p-value:** $p = 0.0408$
- In Phase 5.1 (`run_phase5_1_verification.py`, lines 716–721), a developer comment manually hardcoded:
  `BM25 vs MiniLM: +0.0837, 95% CI [+0.0215, +0.1580], p = 0.0072`
  This comment had no empirical backing in any saved CSV. However, lines 751–755 of the same script correctly pulled the CSV values ($p = 0.0408$, CI $[+0.0028, +0.1785]$).
- In the Phase 5.1 final summary report, the erroneous comment value ($p = 0.0072$) was inadvertently cited.

### 3.3 Multiplicity Correction Verification
Applying strict Holm-Bonferroni step-down across the 3 medical retrieval comparisons:
1. BM25 vs MiniLM ($p = 0.0408$): Adjusted $p = 0.0408 \times 3 = 0.1224$ (**Not Significant at $\alpha = 0.05$**).
2. Hybrid RRF vs MiniLM ($p = 0.0784$): Adjusted $p = \max(0.1224, 0.0784 \times 2) = 0.1568$ (**Not Significant**).
3. BM25 vs Hybrid RRF ($p = 0.1432$): Adjusted $p = \max(0.1568, 0.1432 \times 1) = 0.1568$ (**Not Significant**).

### 3.4 Manuscript Reconciliation
`manuscript_draft_v1.md` had already utilized $p = 0.0408$ and Holm-adjusted $p = 0.1224$ in Section 4.6. In `manuscript_draft_v2.md`, the text was amended to explicitly confirm:
- The raw difference of $+0.0837$ does not survive Holm-Bonferroni correction ($p_{\text{adj}} = 0.1224$).
- No pairwise retrieval comparison maintains statistical significance at $\alpha = 0.05$.
- Universal superiority of lexical retrieval cannot be claimed.

---

## 4. Evidence Audit: Issue C (RAG Config C vs Config D Comparative Claim)

### 4.1 Audit Findings
- **Data Source:** `experiments/phase4_2_corrective_audit/final_reconciliation/rag_groundedness_reconciliation.csv`
- **Claim Audit Ledger:** `experiments/phase4_2_corrective_audit/final_reconciliation/rag_annotation_coverage.csv`

### 4.2 Methodological Issue
- Both configurations answered the same 30 benchmark queries (24 answerable, 6 unanswerable).
- However, atomic claim decomposition yielded differing denominators:
  - **Config C:** 88 total atomic claims (71 on answerable, 17 on unanswerable).
  - **Config D:** 69 total atomic claims (60 on answerable, 9 on unanswerable).
- Config D's prompt enforced strict evidence constraints and explicit abstention instructions, resulting in more concise responses and fewer generated claims.
- The manuscript draft v1 stated that Config D "significantly reduced unsupported claims" ($13.04\%$ vs $19.32\%$).
- Comparing $9/69$ ($13.04\%$) to $17/88$ ($19.32\%$) as if they were paired binary trials across identical units of observation is methodologically invalid without a question-level paired model.

### 4.3 Manuscript Reconciliation
In `manuscript_draft_v2.md`:
- The word "significantly" was excised from Section 4.7.
- Replaced with descriptive reporting detailing exact numerators and denominators ($9/69$ vs $17/88$).
- Added explicit methodological qualification explaining that differing claim counts preclude direct paired statistical testing at the claim level.

---

## 5. Evidence Audit: Issue D (Reference Verification of All 18 Citations)

### 5.1 Audit Findings
- The original `references_to_verify.csv` contained 15 references (REF-01 through REF-15).
- The manuscript bibliography contained 18 entries ([1] through [18]).
- All 18 references were audited against online bibliographic databases (PubMed, IEEE Xplore, ACM, PMLR, NeurIPS, ScienceDirect/Elsevier, and arXiv).

### 5.2 Discrepancies Identified and Corrected
1. **Reference [1] (Raoof et al.):**
   - Manuscript v1 cited: `Raoof, S., et al. (2020). Interpretation of plain chest radiographs. Chest, 141(2), 545-558.`
   - Verified fact: Published in **February 2012** (not 2020). The exact article title is *"Interpretation of plain chest roentgenogram"*.
   - Corrected in `manuscript_draft_v2.md` with full author list, 2012 date, exact title, and DOI `10.1378/chest.10-1302`.
2. **Reference [3] (Zech et al.):**
   - Verified full title: *"Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study"*, *PLOS Medicine*, 15(11), e1002683, doi: `10.1371/journal.pmed.1002683`.
3. **Reference [4] (DeGrave et al.):**
   - Verified title variant: *"AI for radiographic COVID-19 detection selects shortcuts over signal"* (published in *Nature Machine Intelligence*, 2021, doi: `10.1038/s42256-021-00338-7`).
4. **References [5]-[18]:**
   - All DOIs, authors, and venues verified against primary publisher entries and recorded in `reference_verification_audit.csv`.

---

## 6. Document Integrity and Preservation Verification

| File | Target Action | Verification Status | SHA-256 Checksum |
|:---|:---|:---:|:---|
| `manuscript_draft_v1.md` | Preserve completely unchanged | **VERIFIED UNCHANGED** | `1495269BF3FF7F2B1F69E0D11ACF301DDE57A7493829FB6425FB77CAE079EA2F` |
| `manuscript_draft_v2.md` | Created with targeted corrections | **VERIFIED CREATED** | `6F8649D747A557C6E8B844078AF515D5067FF92E36D9926A6B4D71DFBA3D3EF2` |
| `reference_verification_audit.csv`| Audit ledger for all 18 references | **VERIFIED COMPLETE** | 18 rows audited + header |
| `phase6_10_correction_log.csv` | Granular log of all text edits | **VERIFIED COMPLETE** | 10 distinct corrections logged |

---

## 7. Audit Verdict

**FINAL VERDICT: PASS**

All four corrective mandates have been satisfied:
- Denominators are transparently distinguished (942 patient images, 1,513 boxes).
- Medical retrieval statistics are aligned with actual bootstrap outputs and family-wise error bounds ($p_{\text{adj}} = 0.1224$).
- RAG Config C vs D claims are appropriately framed as descriptive trends rather than ungrounded inferential superiority.
- All 18 scholarly references are verified with authoritative DOIs and metadata.
- Historical artifacts and `manuscript_draft_v1.md` remain completely intact.
