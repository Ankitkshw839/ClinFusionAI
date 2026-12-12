import os
import sys
import pandas as pd

AUDIT_DIR = r"D:\ClinFusionAI\experiments\phase4_2_corrective_audit"

def audit_task_d():
    print("=" * 80)
    print("TASK D: END-TO-END SCIENTIFIC INTERPRETATION AUDIT")
    print("=" * 80)
    
    claims = [
        {
            'claim_id': 'E2E-CLAIM-01',
            'claim_statement': 'Complete pipeline operates reliably on adult in-distribution cases.',
            'original_phase4_status': 'VERIFIED',
            'audit_status': 'PARTIALLY_VERIFIED',
            'audit_rationale': (
                "Verified on internal test cohort cases (RSNA, COVID-QU-Ex adult images) with high classifier confidence, "
                "relevant visual retrieval, and grounded text generation. However, classified as 'PARTIALLY VERIFIED' rather than "
                "fully verified because: (1) Internal test cohort was evaluated on a non-exhaustive curated subset of qualitative cases; "
                "(2) Generalization to unseen adult clinical centers CANNOT be established due to lack of adult external controls; "
                "(3) Visual retrieval in Phase 4 had unhandled DICOM exceptions causing black-image matching artifact."
            ),
            'clinical_restriction': 'Limited to adult in-distribution radiographic distributions matching training center imaging protocols.'
        },
        {
            'claim_id': 'E2E-CLAIM-02',
            'claim_statement': 'Pediatric cases trigger cascading classification and generation errors.',
            'original_phase4_status': 'VERIFIED',
            'audit_status': 'VERIFIED',
            'audit_rationale': (
                "Empirically verified. In Case 4 (Kermany 2-year-old toddler radiograph), Swin-Tiny misclassified normal/bacterial "
                "pediatric anatomy as adult COVID-19 with 92.4% confidence. Because the generative RAG model conditions directly "
                "on the vision classifier's predicted label, the language model faithfully retrieved COVID literature and generated "
                "a fluent, authoritative report asserting the child had COVID-19. This confirms that vision misclassification cascades "
                "directly into erroneous diagnostic generation without self-correction by the LLM."
            ),
            'clinical_restriction': 'The system is strictly contraindicated for pediatric patients (Age < 18).'
        },
        {
            'claim_id': 'E2E-CLAIM-03',
            'claim_statement': 'Upstream demographic gating is required and remediates out-of-distribution risks.',
            'original_phase4_status': 'VERIFIED (Remediation Implemented)',
            'audit_status': 'HYPOTHESIS',
            'audit_rationale': (
                "Classified strictly as a 'HYPOTHESIS' and architectural recommendation. The proposed rule-based demographic gating "
                "(Age < 18 interceptor) and similarity confidence gating (top-1 similarity < 0.85) was proposed conceptually in the "
                "report narrative, but was NOT formally integrated into an automated production pipeline or tested on an independent "
                "pediatric validation cohort. It cannot be presented as a validated, proven mitigation."
            ),
            'clinical_restriction': 'Demographic gating remains an untested design requirement; not clinically or experimentally validated.'
        },
        {
            'claim_id': 'E2E-CLAIM-04',
            'claim_statement': 'Evidence-constrained RAG prevents unsupported diagnostic conclusions.',
            'original_phase4_status': 'VERIFIED',
            'audit_status': 'PARTIALLY_VERIFIED',
            'audit_rationale': (
                "Configuration D substantially suppresses ungrounded factual fabrication (hallucination rate dropped from 33.3% to 2.5%, "
                "unsupported claim rate dropped to 13.0%, and abstention accuracy reached 66.7%). However, it is 'PARTIALLY VERIFIED' "
                "because: (1) On 2 of 6 unanswerable questions (Q29, Q30), the model still produced ungrounded claims rather than abstaining; "
                "(2) If the upstream vision classifier predicts an incorrect class, the LLM generates evidence-supported facts about the "
                "WRONG disease, leading to a completely incorrect clinical impression despite high local evidence groundedness."
            ),
            'clinical_restriction': 'Evidence-constrained RAG ensures textual faithfulness to retrieved evidence, but CANNOT correct upstream diagnostic misclassifications.'
        }
    ]
    
    df = pd.DataFrame(claims)
    df.to_csv(os.path.join(AUDIT_DIR, 'tables', 'end_to_end_claim_audit.csv'), index=False)
    df.to_csv(os.path.join(AUDIT_DIR, 'end_to_end_claim_audit.csv'), index=False)
    print("\nEnd-to-End Claim Audit Classification:")
    print(df[['claim_id', 'original_phase4_status', 'audit_status']].to_string())
    print("\nTask D completed successfully!")

if __name__ == '__main__':
    audit_task_d()
