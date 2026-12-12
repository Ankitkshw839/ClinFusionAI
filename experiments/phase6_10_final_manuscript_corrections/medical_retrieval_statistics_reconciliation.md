# Correction B — Medical Retrieval Statistics Reconciliation

## Phase 6.10 | ClinFusionAI Final Manuscript Corrections

---

## 1. Issue Statement

The Phase 6 manuscript reports the BM25 vs MiniLM medical retrieval comparison with inconsistent p-values and confidence intervals across different sections:

- **Phase 4.2.1 CSV** (`medical_retrieval_paired_statistics.csv`): `p = 0.0408`, CI: `[+0.0028, +0.1785]`
- **Phase 5.1 script comments** (hardcoded): `p = 0.0072`, CI: `[+0.0215, +0.1580]`
- **Phase 5.1 script output** (CSV-sourced): `p = 0.0408`, CI: `[+0.0028, +0.1785]`
- **Manuscript v1 Section 4.6:** `p = 0.0408`, Holm-adjusted `p = 0.1224`

The question is which p-value is authoritative and whether the manuscript currently reports it correctly.

## 2. Evidence Sources

| Source | Path | BM25 vs MiniLM mAP p-value | CI |
|:---|:---|:---:|:---|
| Phase 4.2.1 paired statistics CSV | `experiments/phase4_2_corrective_audit/final_reconciliation/medical_retrieval_paired_statistics.csv` | **0.0408** | [+0.002778, +0.178472] |
| Phase 5.1 script **comments** (lines 716–721) | `experiments/phase5_1_independent_verification/scripts/run_phase5_1_verification.py` | 0.0072 (hardcoded in comment) | [+0.0215, +0.1580] |
| Phase 5.1 script **output rows** (lines 751–755) | Same script | **0.0408** (CSV-sourced) | [+0.0028, +0.1785] |
| Phase 5.1 final report (line 1067) | Same script's markdown output | **p = 0.0072** (from comment, not CSV) | [+0.0215, +0.1580] |
| Manuscript v1 Section 4.6 | `manuscript_draft_v1.md` line 190 | **0.0408** | Holm-adjusted 0.1224 |

## 3. Root Cause Analysis

The Phase 5.1 verification script contains **two contradictory value sets**:

### Hardcoded Values (Lines 716–721)
```python
# BM25 vs MiniLM: +0.0837, 95% CI [+0.0215, +0.1580], p = 0.0072
# Holm-Bonferroni correction across these 3 tests:
# 1. BM25 vs MiniLM: p=0.0072 * 3 = 0.0216 (SIGNIFICANT)
```

These values (`p = 0.0072`, CI `[+0.0215, +0.1580]`) were manually typed into comments but **do not match the actual CSV data**.

### CSV-Sourced Values (Lines 751–755)
```python
'mathematical_validity': '95% CI: [+0.0028, +0.1785], raw_p=0.0408, holm_p=0.1224 (NOT SIGNIFICANT after Holm)'
```

These values were correctly loaded from the Phase 4.2.1 CSV and represent the actual paired bootstrap results.

### Conclusion on Root Cause
The `p = 0.0072` value was **manually entered into the Phase 5.1 script comments** without matching the actual statistical computation output. The authoritative values are those in `medical_retrieval_paired_statistics.csv`, which was produced by the actual paired bootstrap resampling (B = 2,500) in the Phase 4.2.1 reconciliation script.

**There is no evidence of a separate statistical test that produced p = 0.0072.** No other script, CSV, or report in the project contains this value with a traceable computation.

## 4. Correct Values (Evidence-Sourced)

| Comparison | Metric | Δ | 95% CI | Raw p | Holm-adj p (k=3) | Significant? |
|:---|:---|:---:|:---|:---:|:---:|:---:|
| BM25 vs MiniLM | mAP | +0.0837 | [+0.0028, +0.1785] | 0.0408 | 0.1224 | **No** |
| BM25 vs Hybrid RRF | mAP | +0.0500 | [-0.0132, +0.1229] | 0.1432 | 0.1568 | No |
| Hybrid RRF vs MiniLM | mAP | +0.0337 | [-0.0031, +0.0853] | 0.0784 | 0.1568 | No |

### Holm-Bonferroni Recalculation

Ordered raw p-values: 0.0408 (rank 1), 0.0784 (rank 2), 0.1432 (rank 3)

| Rank | Comparison | Raw p | Holm multiplier | Adjusted p | Running max | Significant? |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | BM25 vs MiniLM | 0.0408 | × 3 | 0.1224 | 0.1224 | No |
| 2 | Hybrid vs MiniLM | 0.0784 | × 2 | 0.1568 | 0.1568 | No |
| 3 | BM25 vs Hybrid | 0.1432 | × 1 | 0.1432 | 0.1568 | No |

**After Holm-Bonferroni correction, NONE of the three medical retrieval pairwise comparisons are statistically significant at α = 0.05.**

## 5. Manuscript v1 Assessment

The manuscript v1 Section 4.6 (line 190) currently reads:

> "BM25 achieved an mAP of 0.9361 compared to 0.8524 for MiniLM (difference +0.0837, unadjusted paired bootstrap p = 0.0408, Holm-adjusted p = 0.1224)."

**This is CORRECT.** The manuscript already uses the CSV-sourced values (p = 0.0408, Holm = 0.1224) and does not cite the erroneous p = 0.0072. No correction is needed in the main results section.

### However, the manuscript does NOT explicitly state the conclusion:

The current wording lacks a clear statement that after multiplicity correction, the BM25 vs MiniLM difference is **not statistically significant**. The word "significantly" does not appear, but the sentence could be misread as implying significance.

## 6. Required Manuscript Corrections

### Section 4.6 (Results — Medical Document Retrieval)

**Original (line 190):** "...Holm-adjusted $p = 0.1224$)."

**Corrected:** "...Holm-adjusted $p = 0.1224$, **not statistically significant** after multiplicity correction). No pairwise medical retrieval comparison survived Holm-Bonferroni correction."

### Phase 5.1 Report Citation Cleanup

The Phase 5.1 final report (line 1126) contains the erroneous values:
> "BM25 achieved significantly higher mAP ... 95% CI: [+0.0215, +0.1580], raw p = 0.0072, Holm p = 0.0216"

This is in a Phase 5.1 output file, NOT the manuscript. We do not modify historical phase outputs per project rules, but the manuscript must NOT propagate these values. The manuscript v1 already avoids them.

## 7. Verdict

**PARTIALLY CONFIRMED.** The p = 0.0072 discrepancy existed in Phase 5.1 script comments but was **not propagated** to the manuscript v1, which correctly uses p = 0.0408. The manuscript needs only a minor clarification that the result is non-significant after Holm correction.

The erroneous Phase 5.1 Holm calculation (`p = 0.0072 × 3 = 0.0216`, claimed significant) is superseded by the correct calculation (`p = 0.0408 × 3 = 0.1224`, not significant). This changes the scientific interpretation: BM25 superiority over MiniLM **cannot be claimed** after proper multiplicity correction.
