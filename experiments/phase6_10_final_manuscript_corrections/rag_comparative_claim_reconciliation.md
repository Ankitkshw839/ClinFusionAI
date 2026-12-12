# Correction C — RAG Config C vs Config D Comparative Claim Reconciliation

## Phase 6.10 | ClinFusionAI Final Manuscript Corrections

---

## 1. Issue Statement

The manuscript describes Config D as achieving "significantly reduced" unsupported claims compared to Config C. This comparative language implies a valid pairwise statistical comparison. The question is whether such a comparison is methodologically justified.

## 2. Evidence Sources

| Source | Path | Key Finding |
|:---|:---|:---|
| RAG metrics recalculated | `experiments/phase4_2_corrective_audit/rag_metrics_recalculated.csv` | Config C: 88 claims, Config D: 69 claims |
| RAG groundedness reconciliation | `experiments/phase4_2_corrective_audit/final_reconciliation/rag_groundedness_reconciliation.csv` | Config C: 77.27% strict, Config D: 85.51% strict |
| RAG annotation coverage | `experiments/phase4_2_corrective_audit/final_reconciliation/rag_annotation_coverage.csv` | Both configs use 30 questions (24 answerable + 6 unanswerable); different atomic claim counts |
| RAG claim reconciliation | `experiments/phase4_2_corrective_audit/rag_claim_reconciliation.csv` | Detailed per-config breakdown; Config D 94.2% was identified as inconsistent denominator |

## 3. Fundamental Methodological Problem

### Different Claim Counts

| Configuration | Total Atomic Claims | Answerable Q Claims | Unanswerable Q Claims |
|:---|:---:|:---:|:---:|
| Config C (Retrieval + Citations) | 88 | 71 | 17 |
| Config D (Evidence-Constrained) | 69 | 60 | 9 |

The same 30 questions were posed to both configurations, but the LLM produced **different numbers of atomic claims** per answer because:

1. **Config D's evidence-constraint instruction** encouraged shorter, more conservative answers.
2. **Config D's abstention behavior** caused it to abstain on more unanswerable queries, producing fewer claims on those questions.
3. The atomic decomposition process inherently yields different claim counts for differently-worded answers.

### Why Direct Rate Comparison Is Problematic

Computing unsupported claim rates as proportions (Config C: 17/88 = 19.32%; Config D: 9/69 = 13.04%) and comparing them directly is flawed because:

1. **Denominators differ:** Different total claims means the proportions are not computed over the same population.
2. **Claim granularity differs:** Config C's answers may contain more detailed sub-claims, inflating both numerator and denominator.
3. **No paired structure at claim level:** Individual claims cannot be matched 1-to-1 across configurations.

### Can a Question-Level Paired Test Be Constructed?

Both configs answered the same 30 questions (24 answerable + 6 unanswerable). In principle, one could compute a per-question unsupported claim rate for each config and perform a paired test across 30 questions.

**However, this was NOT done in any Phase 4 or Phase 4.2 analysis.** No per-question paired statistical test CSV exists in the project. Without this analysis, any comparative claim between Config C and Config D lacks statistical rigor.

## 4. Current Manuscript Language

### Section 4.7 (line 193)

> "evidence-constrained prompting (Config D) significantly reduced unsupported claims to 13.04% (9/69) compared to 19.32% in Config C (17/88)"

**Problem:** The word "significantly" implies a statistical test was performed and yielded a significant result. No such test exists.

### Abstract (line 16)

> "evidence-constrained prompting reduced unsupported atomic claims to 13.04%"

**Assessment:** This statement describes Config D in isolation without a direct comparison to Config C. This is acceptable as a descriptive statement.

## 5. Required Manuscript Corrections

### Section 4.7

**Original:** "evidence-constrained prompting (Config D) significantly reduced unsupported claims to **$13.04\\%$** ($9/69$) compared to **$19.32\\%$** in Config C ($17/88$)"

**Corrected:** "Under evidence-constrained prompting (Config D), the unsupported claim rate was **$13.04\\%$** ($9/69$ atomic claims) compared to **$19.32\\%$** ($17/88$ atomic claims) under Config C. Because the two configurations produced different numbers of atomic claims per answer (69 vs 88 total), these proportions are computed over different denominators and **cannot be compared by a standard paired statistical test**. The directional pattern suggests that strict evidence-grounding constraints may reduce unsupported generation, but formal statistical confirmation would require question-level paired analysis."

### Section 3.8 (Methods)

Add after line 122:

**Addition:** "Because the LLM generated different numbers of atomic claims per configuration (88 for Config C, 69 for Config D), direct statistical comparison of claim-level proportions is methodologically limited. Per-configuration metrics are reported descriptively."

## 6. Verdict

**CONFIRMED ERROR — CORRECTABLE.** The manuscript uses comparative language ("significantly reduced") without a valid statistical test supporting the comparison. The different claim counts (88 vs 69) preclude a simple proportion comparison. The correction replaces inferential language with descriptive reporting and explicitly notes the methodological limitation.
