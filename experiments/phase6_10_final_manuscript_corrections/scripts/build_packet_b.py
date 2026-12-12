import os
import pandas as pd

ROOT_DIR = r"D:\ClinFusionAI"
P6_10_DIR = os.path.join(ROOT_DIR, "experiments", "phase6_10_final_manuscript_corrections")
OUT_FILE = os.path.join(P6_10_DIR, "CHATGPT_REVIEW_PACKET_B.md")

med_stats_csv = os.path.join(ROOT_DIR, "experiments", "phase4_2_corrective_audit", "final_reconciliation", "medical_retrieval_paired_statistics.csv")
recon_script = os.path.join(ROOT_DIR, "experiments", "phase4_2_corrective_audit", "final_reconciliation", "run_reconciliation.py")
p5_1_script = os.path.join(ROOT_DIR, "experiments", "phase5_1_independent_verification", "scripts", "run_phase5_1_verification.py")

rag_bench_csv = os.path.join(ROOT_DIR, "experiments", "phase4_retrieval_rag", "rag_evaluation", "questions", "rag_question_benchmark.csv")
rag_claims_csv = os.path.join(ROOT_DIR, "experiments", "phase4_retrieval_rag", "rag_evaluation", "claim_audits", "rag_claim_level_audit.csv")
rag_abs_csv = os.path.join(ROOT_DIR, "experiments", "phase4_2_corrective_audit", "rag_abstention_reaudit.csv")
rag_recon_csv = os.path.join(ROOT_DIR, "experiments", "phase4_2_corrective_audit", "rag_claim_reconciliation.csv")

# Load data
med_stats_df = pd.read_csv(med_stats_csv)
rag_bench_df = pd.read_csv(rag_bench_csv)
rag_claims_df = pd.read_csv(rag_claims_csv)
rag_abs_df = pd.read_csv(rag_abs_csv)
rag_recon_df = pd.read_csv(rag_recon_csv)

with open(recon_script, "r", encoding="utf-8") as f:
    recon_code_lines = f.readlines()
# Extract lines 354 to 404
boot_code = "".join(recon_code_lines[353:404])

with open(p5_1_script, "r", encoding="utf-8") as f:
    p5_1_lines = f.readlines()
p5_1_extract = "".join(p5_1_lines[715:772])

lines = []
lines.append("# ClinFusionAI — Phase 6.10 Independent Review Evidence Packet")
lines.append("## PART B: Medical Retrieval Statistics & RAG Evaluation Evidence\n")
lines.append("**Project:** `D:\\ClinFusionAI`  ")
lines.append("**Generated For:** Independent Peer Review & Audit in ChatGPT  ")
lines.append("**Integrity Rule:** Exact raw artifact values, complete code, and unaggregated claim data.\n")
lines.append("---\n")

# ==============================================================================
# PART 3: Medical Retrieval Statistics
# ==============================================================================
lines.append("# PART 3 — Medical Retrieval Statistics\n")
lines.append("### 3.1 Complete Contents of `medical_retrieval_paired_statistics.csv`\n")
lines.append("Source File: `experiments/phase4_2_corrective_audit/final_reconciliation/medical_retrieval_paired_statistics.csv`\n")
lines.append("```csv")
with open(med_stats_csv, "r", encoding="utf-8") as f:
    lines.append(f.read().strip())
lines.append("```\n")

lines.append("### 3.2 Paired Bootstrap Calculation Code (Verbatim)\n")
lines.append("Source File: `experiments/phase4_2_corrective_audit/final_reconciliation/run_reconciliation.py` (lines 354–404)\n")
lines.append("```python")
lines.append(boot_code.strip())
lines.append("```\n")

lines.append("### 3.3 Explicit Statistical Procedure Specifications\n")
lines.append("- **Benchmark Corpus:** Curated clinical guideline corpus (24 topic sections chunked into overlapping passages).")
lines.append("- **Evaluation Mode:** Deduplicated Document Ranking (mAP bounded in $[0, 1]$; resolves the flawed chunk-level mode where mAP exceeded 2.5).")
lines.append("- **Number of Questions ($N_q$):** 24 answerable clinical queries (from the 30-question benchmark).")
lines.append("- **Resampling Unit:** The query ($N_q = 24$). Resampling queries with replacement preserves pairing between retrieval models.")
lines.append("- **Number of Bootstrap Resamples ($B$):** 2,500 iterations.")
lines.append("- **Random Seed:** Fixed deterministic seed `np.random.RandomState(42)`.")
lines.append("- **Confidence Interval Method:** Empirical percentile bootstrap (2.5th and 97.5th percentiles of bootstrap mean differences).")
lines.append("- **Two-Sided p-Value Formulation:**")
lines.append("  ```python")
lines.append("  p_val = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))")
lines.append("  p_val = min(1.0, p_val)")
lines.append("  ```")
lines.append("- **Coherence:** Both the 95% CI and the p-value are derived simultaneously from the identical 2,500 bootstrap distributions of paired query differences.")
lines.append("- **Individual Pairwise Comparison Values (from CSV):**")
lines.append("  - **BM25 vs MiniLM (mAP):** $\\Delta = +0.0837$, $95\\%\\text{ CI: } [+0.0028, +0.1785]$, raw $p = 0.0408$")
lines.append("  - **BM25 vs Hybrid RRF (mAP):** $\\Delta = +0.0500$, $95\\%\\text{ CI: } [-0.0132, +0.1229]$, raw $p = 0.1432$")
lines.append("  - **Hybrid RRF vs MiniLM (mAP):** $\\Delta = +0.0337$, $95\\%\\text{ CI: } [-0.0031, +0.0853]$, raw $p = 0.0784$\n")

lines.append("### 3.4 Multiplicity Correction (Holm-Bonferroni Step-Down Across 3-Method Family)\n")
lines.append("Ordered raw p-values for mAP:")
lines.append("1. **Rank 1:** BM25 vs MiniLM: raw $p = 0.0408 \\times 3 = \\mathbf{0.1224}$ (**Not Significant at $\\alpha = 0.05$)**")
lines.append("2. **Rank 2:** Hybrid vs MiniLM: raw $p = 0.0784 \\times 2 = 0.1568 \\to \\max(0.1224, 0.1568) = \\mathbf{0.1568}$ (**Not Significant**)")
lines.append("3. **Rank 3:** BM25 vs Hybrid: raw $p = 0.1432 \\times 1 = 0.1432 \\to \\max(0.1568, 0.1432) = \\mathbf{0.1568}$ (**Not Significant**)\n")
lines.append("**Conclusion:** After family-wise error control, none of the three pairwise comparisons maintain statistical significance. The raw advantage of BM25 over MiniLM ($p = 0.0408$) does not survive multiplicity correction.\n")

lines.append("### 3.5 Provenance of the '0.0072' Discrepancy\n")
lines.append("In Phase 5.1 (`run_phase5_1_verification.py`), developer comments in lines 716–721 stated:")
lines.append("```python")
lines.append("# BM25 vs MiniLM: +0.0837, 95% CI [+0.0215, +0.1580], p = 0.0072")
lines.append("# Holm-Bonferroni correction across these 3 tests:")
lines.append("# 1. BM25 vs MiniLM: p=0.0072 * 3 = 0.0216 (SIGNIFICANT)")
lines.append("```")
lines.append("However, in the very same script (lines 751–755), the programmatic output rows loaded directly from the authoritative CSV:")
lines.append("```python")
lines.append("'mathematical_validity': '95% CI: [+0.0028, +0.1785], raw_p=0.0408, holm_p=0.1224 (NOT SIGNIFICANT after Holm)'")
lines.append("```")
lines.append("**Root Cause:** The value $p = 0.0072$ was a manually entered comment typo from an early exploratory draft that had no backing in the saved CSV evidence. The actual empirical paired bootstrap result is $p = 0.0408$ ($95\\%\\text{ CI: } [+0.0028, +0.1785]$). Manuscript draft v2 strictly adheres to the empirical evidence ($p = 0.0408$, Holm $p = 0.1224$).\n")

# ==============================================================================
# PART 4: RAG Evaluation
# ==============================================================================
lines.append("---\n")
lines.append("# PART 4 — RAG Evaluation\n")

lines.append("### 4.1 Benchmark Definition: 30 Questions & Corpus Answerability\n")
lines.append("Source File: `experiments/phase4_retrieval_rag/rag_evaluation/questions/rag_question_benchmark.csv`\n")
lines.append("| Question ID | Category | Answerable from Corpus? | Question Text | Relevant Document IDs |")
lines.append("|:---|:---|:---:|:---|:---|")
for _, r in rag_bench_df.iterrows():
    ans_str = "Yes (Answerable)" if str(r['is_answerable_from_corpus']).lower() == 'true' else "**NO (Mandatory Abstention)**"
    q_txt = str(r['question']).replace("|", "\\|")
    docs = str(r['relevant_doc_ids_str']).replace("|", "\\|")
    lines.append(f"| {r['question_id']} | {r['category']} | {ans_str} | {q_txt} | {docs} |")
lines.append("\n")

lines.append("### 4.2 Abstention Audit on Unanswerable Questions (MED-Q25 to MED-Q30)\n")
lines.append("Source File: `experiments/phase4_2_corrective_audit/rag_abstention_reaudit.csv`\n")
lines.append("| Question ID | Category | Config A Abstained? | Config B Abstained? | Config C Abstained? | Config D Abstained? | Config D Status |")
lines.append("|:---|:---|:---:|:---:|:---:|:---:|:---|")
for _, r in rag_abs_df.iterrows():
    lines.append(f"| {r['question_id']} | {r['category']} | {r['config_a_abstained']} | {r['config_b_abstained']} | {r['config_c_abstained']} | {r['config_d_abstained']} | **{r['config_d_status']}** |")
lines.append("\n")
lines.append("**Abstention Summary:**")
lines.append("- Config A (Parametric): $0/6$ abstentions ($0.0\\%$) — hallucinated answers for all out-of-corpus queries.")
lines.append("- Config B (Retrieval, No Citations): $0/6$ abstentions ($0.0\\%$).")
lines.append("- Config C (Retrieval, Citations): $0/6$ abstentions ($0.0\\%$).")
lines.append("- Config D (Evidence-Constrained): $4/6$ abstentions ($66.67\\%$) — correctly refused to answer MED-Q25, MED-Q26, MED-Q27, MED-Q28. Failed to abstain on MED-Q29 and MED-Q30.")
lines.append("- False Abstentions on Answerable Questions (MED-Q01 to MED-Q24): Config D had $1/24$ ($4.17\\%$) false abstention; Configs A, B, C had $0/24$.\n")

lines.append("### 4.3 Claim Extraction and Groundedness Methodology\n")
lines.append("1. **Decomposition:** Each generated answer was decomposed into atomic factual propositions (subject-predicate-object semantic units).")
lines.append("2. **Claim Categorization:** Each atomic claim was independently compared against the retrieved passage context:")
lines.append("   - **Fully Supported:** Direct factual entailment from retrieved text.")
lines.append("   - **Partially Supported:** Plausible or minor extrapolations consistent with context.")
lines.append("   - **Unsupported:** Assertions introducing outside parametric knowledge or contradictory facts.")
lines.append("3. **Metric Definitions:**")
lines.append("   - **Strict Groundedness:** $\\frac{\\text{Fully Supported Claims}}{\\text{Total Atomic Claims}}$")
lines.append("   - **Lenient Groundedness:** $\\frac{\\text{Fully Supported} + \\text{Partially Supported}}{\\text{Total Atomic Claims}}$")
lines.append("   - **Unsupported Claim Rate:** $\\frac{\\text{Unsupported Claims}}{\\text{Total Atomic Claims}}$")
lines.append("4. **Summary Across All Claims (Reconciled Ledger):**")
lines.append("   - Source File: `experiments/phase4_2_corrective_audit/rag_claim_reconciliation.csv`")
lines.append("   - **Config C:** 88 total claims $\\to$ 68 fully supported, 3 partially supported, 17 unsupported.")
lines.append("     - Strict Groundedness: $68/88 = \\mathbf{77.27\\%}$")
lines.append("     - Lenient Groundedness: $(68+3)/88 = \\mathbf{80.68\\%}$")
lines.append("     - Unsupported Rate: $17/88 = \\mathbf{19.32\\%}$")
lines.append("     - On Answerable Questions Only (71 claims): Strict = $68/71 = 95.77\\%$, Lenient = $71/71 = 100.0\\%$, Unsupported = $0/71 = 0.0\\%$.")
lines.append("     - On Unanswerable Questions Only (17 claims): All 17 unsupported ($100\\%$ hallucinated due to zero abstention).")
lines.append("   - **Config D:** 69 total claims $\\to$ 59 fully supported, 1 partially supported, 9 unsupported.")
lines.append("     - Strict Groundedness: $59/69 = \\mathbf{85.51\\%}$")
lines.append("     - Lenient Groundedness: $(59+1)/69 = \\mathbf{86.96\\%}$")
lines.append("     - Unsupported Rate: $9/69 = \\mathbf{13.04\\%}$")
lines.append("     - On Answerable Questions Only (60 claims): Strict = $59/60 = 98.33\\%$, Lenient = $60/60 = 100.0\\%$, Unsupported = $0/60 = 0.0\\%$.")
lines.append("     - On Unanswerable Questions Only (9 claims): All 9 unsupported ($100\\%$ hallucinated on the 2 non-abstained queries).\n")

lines.append("### 4.4 Complete Raw Claim Annotations: Config C (All 88 Rows)\n")
lines.append("Source File: `experiments/phase4_retrieval_rag/rag_evaluation/claim_audits/rag_claim_level_audit.csv`\n")
lines.append("| Claim ID | Question ID | Atomic Claim | Supporting Doc ID | Claim Status | Reviewer Notes |")
lines.append("|:---|:---|:---|:---|:---|:---|")
c_claims = rag_claims_df[rag_claims_df['configuration'] == 'Config_C_Retrieval_With_Cite']
for _, r in c_claims.iterrows():
    c_txt = str(r['atomic_claim']).replace("|", "\\|")
    n_txt = str(r['reviewer_notes']).replace("|", "\\|")
    lines.append(f"| {r['claim_id']} | {r['question_id']} | {c_txt} | {r['supporting_doc_id']} | {r['claim_status']} | {n_txt} |")
lines.append("\n")

lines.append("### 4.5 Complete Raw Claim Annotations: Config D (All 69 Rows)\n")
lines.append("Source File: `experiments/phase4_retrieval_rag/rag_evaluation/claim_audits/rag_claim_level_audit.csv`\n")
lines.append("| Claim ID | Question ID | Atomic Claim | Supporting Doc ID | Claim Status | Reviewer Notes |")
lines.append("|:---|:---|:---|:---|:---|:---|")
d_claims = rag_claims_df[rag_claims_df['configuration'] == 'Config_D_Evidence_Constrained']
for _, r in d_claims.iterrows():
    c_txt = str(r['atomic_claim']).replace("|", "\\|")
    n_txt = str(r['reviewer_notes']).replace("|", "\\|")
    lines.append(f"| {r['claim_id']} | {r['question_id']} | {c_txt} | {r['supporting_doc_id']} | {r['claim_status']} | {n_txt} |")
lines.append("\n")

lines.append("### 4.6 Methodological Assessment: Why Config C vs D Cannot Be Compared via Paired Hypothesis Testing\n")
lines.append("1. **Unit Mismatch:** The unit of claim extraction is the generated statement, not the question. Because Config C produced 88 claims and Config D produced 69 claims, there is no natural 1-to-1 pairing of claims.")
lines.append("2. **Conciseness vs Detail:** Config D's evidence-constraint instruction led the model to produce shorter answers on answerable queries (60 claims vs 71 claims in Config C).")
lines.append("3. **Abstention Impact:** Config D refused to answer 4 unanswerable questions, generating 0 claims on those, whereas Config C generated 17 hallucinated claims across all 6 unanswerable questions.")
lines.append("4. **Scientific Conclusion:** Descriptive reporting ($13.04\\%$ vs $19.32\\%$) is accurate and verifiable. Inferential claims of 'statistically significant reduction' are methodologically unjustified and were formally removed in `manuscript_draft_v2.md`.")

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Generated {OUT_FILE} with {len(lines)} lines.")
