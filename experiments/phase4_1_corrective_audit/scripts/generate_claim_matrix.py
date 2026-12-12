import pandas as pd

def generate_claim_matrix():
    claims = [
        {
            'claim_id': 1,
            'claim_statement': 'Zero image-level duplication between external cohort and internal training/val/test datasets.',
            'classification': 'VERIFIED',
            'empirical_evidence': 'SHA-256 pixel hashes of all 842 external images were computed and matched against all internal manifest hashes. Zero hash collisions detected.',
            'scientific_caveats': 'Confirms unique image files; does not preclude identical patients captured in different orientations if unindexed in public releases.'
        },
        {
            'claim_id': 2,
            'claim_statement': 'Zero patient-level overlap between external cohort and internal datasets.',
            'classification': 'PARTIALLY VERIFIED',
            'empirical_evidence': 'Extracted filename stems (616 apparent patient clusters) and source metadata show zero overlap with internal RSNA and COVID-QU-Ex patient IDs.',
            'scientific_caveats': 'Raw DICOM headers were stripped in public Kermany and Sethy distributions; certified hospital-grade patient identity cannot be verified with absolute certainty.'
        },
        {
            'claim_id': 3,
            'claim_statement': 'Strong external generalization failure across both frozen architectures under out-of-distribution evaluation.',
            'classification': 'VERIFIED',
            'empirical_evidence': 'Macro-F1 dropped by -59.70% in Swin-Tiny (81.01% -> 32.64%) and by -67.52% in DenseNet121 (80.17% -> 26.04%). Accuracy dropped by over 50%.',
            'scientific_caveats': 'Failure is driven by extreme demographic domain shift (pediatric cohort) rather than in-distribution test inadequacy.'
        },
        {
            'claim_id': 4,
            'claim_statement': 'Normal pediatric thymic shadow is the causal driver of COVID-19 false-positive overcalling.',
            'classification': 'HYPOTHESIS',
            'empirical_evidence': 'Radiologically plausible that superior mediastinal thymic opacities mimic bilateral ground glass, but no anatomical segmentations or ablation controls exist.',
            'scientific_caveats': '100% confounded with Kermany low-kVp acquisition, AP projection geometry, and lossy JPEG quantization. Causation is unproven.'
        },
        {
            'claim_id': 5,
            'claim_statement': 'Swin-Tiny demonstrates statistically significant superiority over DenseNet121.',
            'classification': 'PARTIALLY VERIFIED',
            'empirical_evidence': 'On this specific 842-image cohort, Swin-Tiny achieved higher accuracy (McNemar p = 4.87e-05) and Macro-F1 (paired bootstrap +6.62%, p < 0.001).',
            'scientific_caveats': 'Represents dataset-specific residual robustness on an OOD cohort; does NOT prove general architectural superiority across clinical populations.'
        },
        {
            'claim_id': 6,
            'claim_statement': 'Pathological confidence inversion occurs where models are more confident on errors than on correct predictions.',
            'classification': 'VERIFIED',
            'empirical_evidence': 'Swin-Tiny mean confidence on errors is 81.24% (median 87.80%) vs 74.57% (median 76.80%) on correct predictions. 60.1% of errors have confidence >= 80%.',
            'scientific_caveats': 'Occurs specifically on out-of-distribution pediatric scans where normal anatomy triggers high-certainty feature activations.'
        },
        {
            'claim_id': 7,
            'claim_statement': 'Severe calibration deterioration occurs under external distribution shift.',
            'classification': 'VERIFIED',
            'empirical_evidence': 'Expected Calibration Error reached 41.18% in Swin-Tiny and 29.66% in DenseNet121. Validation temperature scaling provided modest relief (ECE 36.21% and 27.14%) but failed to restore calibration.',
            'scientific_caveats': 'Scalar temperature scaling cannot rectify classification errors or non-uniform domain divergence.'
        },
        {
            'claim_id': 8,
            'claim_statement': 'Adult population external generalization has been validated.',
            'classification': 'UNSUPPORTED',
            'empirical_evidence': 'The external cohort contains only 33 adult images (100% COVID-19 web scrapes, zero adult Normal or adult Pneumonia controls).',
            'scientific_caveats': 'Cannot evaluate adult out-of-distribution generalization with 33 uncalibrated web scrapes lacking clinical controls.'
        },
        {
            'claim_id': 9,
            'claim_statement': 'Models can generalize to pediatric patient populations.',
            'classification': 'RETRACTED',
            'empirical_evidence': 'Normal pediatric sensitivity is 14.14% (Swin) and 11.51% (DenseNet). 83.2% of healthy toddlers are misclassified as having COVID-19.',
            'scientific_caveats': 'Adult-trained models exhibit catastrophic diagnostic failure on pediatric chests; pediatric use is strictly contraindicated.'
        },
        {
            'claim_id': 10,
            'claim_statement': 'Classifiers must be subject to strict clinical deployment restrictions.',
            'classification': 'VERIFIED',
            'empirical_evidence': 'Models are non-cleared research prototypes with high false-alarm rates and dangerous overconfidence on non-adult populations.',
            'scientific_caveats': 'Mandates upstream age gating (Age >= 18) and out-of-distribution rejection mechanisms prior to any clinical investigation.'
        }
    ]
    
    df = pd.DataFrame(claims)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\tables\claim_verification_matrix.csv", index=False)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\claim_verification_matrix.csv", index=False)
    print("Claim verification matrix saved!")
    print(df[['claim_id', 'classification', 'claim_statement']].to_string())

if __name__ == '__main__':
    generate_claim_matrix()
