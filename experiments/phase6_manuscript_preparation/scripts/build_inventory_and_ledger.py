import os
import pandas as pd

p6_dir = r"D:\ClinFusionAI\experiments\phase6_manuscript_preparation"

# 1. Evidence Inventory
evidence_items = [
    {
        'evidence_id': 'EVID-01',
        'phase': 'Phase 1 / 1.5',
        'experiment_name': 'Dataset Audit & Harmonization',
        'source_file': 'experiments/phase1_5_dataset_reconstruction/dataset_provenance_registry.csv',
        'metric_or_claim': 'Reconstructed Cohort Total & Class Distribution',
        'reported_value': 'Total: 32,018 images; Normal: 21,007 (65.6%); Pneumonia: 6,775 (21.2%); COVID-19: 4,236 (13.2%)',
        'denominator': '32,018 total radiographs across 4 source repositories',
        'evaluation_split': 'Full Cohort',
        'statistical_test': 'Descriptive count / percentage frequency',
        'confidence_interval': 'Exact count',
        'evidence_status': 'VERIFIED',
        'manuscript_usage': 'Section 3.1 & Table 1 (Dataset Provenance)',
        'limitations': 'Class imbalance present (65.6% Normal); multi-source harmonization required label mapping',
        'verification_notes': 'Audited in Phase 1.5 and verified against master manifests'
    },
    {
        'evidence_id': 'EVID-02',
        'phase': 'Phase 1 / 1.6',
        'experiment_name': 'Source Confounding Diagnostic',
        'source_file': 'experiments/phase1_dataset_audit/results/dataset_statistics.csv',
        'metric_or_claim': 'Source-Class Confounding (Cramér\'s V)',
        'reported_value': 'Cramér\'s V = 0.6914; Source Prediction Acc: Metadata-only 97.74%, Raw-image ResNet-18 94.84%',
        'denominator': '32,018 radiographs',
        'evaluation_split': 'Full Cohort / Source diagnostic split',
        'statistical_test': 'Chi-square test of independence & Cramér\'s V association',
        'confidence_interval': 'N/A (Population statistic)',
        'evidence_status': 'VERIFIED',
        'manuscript_usage': 'Section 1 (Introduction), Section 3.1, & Section 5.1 (Dataset Audit)',
        'limitations': 'Severe shortcut learning risk: models can predict source hospital rather than pathology',
        'verification_notes': 'Verified in Phase 1.6; source classification exceeds disease classification accuracy'
    },
    {
        'evidence_id': 'EVID-03',
        'phase': 'Phase 1.5 / 1.6',
        'experiment_name': 'Partitioning & Duplicate Audit',
        'source_file': 'experiments/phase1_5_dataset_reconstruction/manifests/test_manifest.csv',
        'metric_or_claim': 'Dataset Partitioning & Exact Duplicate Leakage',
        'reported_value': 'Train: 21,676 (67.7%); Val: 4,672 (14.6%); Internal Test: 4,828 (15.1%); External Quarantined: 842 (2.6%). Zero verified exact duplicates across splits.',
        'denominator': '32,018 total reconstructed images',
        'evaluation_split': 'Train / Val / Test / External',
        'statistical_test': 'SHA-256 exact bitwise hash matching across all split manifests',
        'confidence_interval': 'Exact count (Zero duplicates)',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 3.2 & Section 3.3 (Data Integrity and Leakage Audit)',
        'limitations': 'Patient-level independence cannot be proven for records lacking authentic patient identifiers (COVID collections)',
        'verification_notes': 'Verified in Phase 1.6; zero exact hash duplicates found, but patient overlap cannot be fully ruled out for missing IDs'
    },
    {
        'evidence_id': 'EVID-04',
        'phase': 'Phase 2.3 / 5 / 5.1.1',
        'experiment_name': 'Four-Architecture Benchmark (Arm 2)',
        'source_file': 'experiments/phase5_1_1_final_numerical_reconciliation/architecture_comparison_reconciliation.csv',
        'metric_or_claim': 'Architecture-Level Mean Performance Across 3 Seeds',
        'reported_value': 'Swin-Tiny: 80.42% ± 0.80% (Acc: 80.53% ± 1.01%); DenseNet121: 79.72% ± 0.52% (Acc: 80.24% ± 0.54%); EfficientNet-B0: 77.43% ± 0.56% (Acc: 77.98% ± 0.73%); ResNet50: 76.60% ± 1.44% (Acc: 76.52% ± 1.01%)',
        'denominator': '4,828 internal test images across 3 independent training seeds per architecture',
        'evaluation_split': 'Internal Test Cohort (N = 4,828)',
        'statistical_test': 'Sample Mean ± Standard Deviation across 3 seeds (ddof=1)',
        'confidence_interval': 'Swin 95% CI: [78.43%, 82.41%]; DenseNet 95% CI: [78.44%, 81.01%]',
        'evidence_status': 'VERIFIED',
        'manuscript_usage': 'Section 5.2 & Table 3 (Four-Architecture Benchmarking)',
        'limitations': '5-epoch pilot training budget; does not establish asymptotic convergence',
        'verification_notes': 'Verified across 12 individual prediction files in Phase 5, Phase 5.1, and Phase 5.1.1'
    },
    {
        'evidence_id': 'EVID-05',
        'phase': 'Phase 5 / 5.1 / 5.1.1',
        'experiment_name': 'Architecture-Level Statistical Significance',
        'source_file': 'experiments/phase5_1_1_final_numerical_reconciliation/architecture_comparison_reconciliation.csv',
        'metric_or_claim': 'Swin-Tiny vs DenseNet121 Cross-Seed Aggregate Difference',
        'reported_value': 'Macro-F1 difference: +0.70% (sample s = 1.27%, SE = 0.73%, t = 0.9554, p = 0.4402)',
        'denominator': 'N = 3 matched seed pairs across 4,828 test images',
        'evaluation_split': 'Internal Test Cohort (N = 4,828)',
        'statistical_test': 'Paired Student-t test across N=3 seed differences (df=2)',
        'confidence_interval': 'Student-t 95% CI: [-2.46%, +3.86%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.2 (Architecture Benchmarking) & Section 6 (Discussion)',
        'limitations': 'High cross-seed uncertainty (df=2); non-significance cannot be equated with equivalence',
        'verification_notes': 'Reconciled in Phase 5.1.1. On seed 456, DenseNet121 achieved higher macro-F1 (80.17% vs 79.51%)'
    },
    {
        'evidence_id': 'EVID-06',
        'phase': 'Phase 2.3 / 5 / 5.1.1',
        'experiment_name': 'Frozen Checkpoint Selection Comparison',
        'source_file': 'experiments/phase5_1_1_final_numerical_reconciliation/architecture_comparison_reconciliation.csv',
        'metric_or_claim': 'Swin-Tiny Seed 123 vs DenseNet121 Seed 456 Checkpoint Difference',
        'reported_value': 'Macro-F1: 81.01% vs 80.17% (Diff: +0.84%, unadjusted p = 0.0640, Holm-adjusted p = 0.1168); Acc: 81.61% vs 79.93% (Diff: +1.68%, McNemar p = 0.0005)',
        'denominator': '4,828 internal test images',
        'evaluation_split': 'Internal Test Cohort (N = 4,828)',
        'statistical_test': 'Paired bootstrap (B=2,500) for Macro-F1; McNemar continuity-corrected for Accuracy',
        'confidence_interval': 'Bootstrap 95% CI on Macro-F1 diff: [-0.04%, +1.74%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.2 (Selected Checkpoint Performance)',
        'limitations': 'Comparison between two specific deployed files; must not be cited as architecture-level superiority',
        'verification_notes': 'Reconciled in Phase 5.1.1. Macro-F1 difference is NOT statistically significant after Holm correction'
    },
    {
        'evidence_id': 'EVID-07',
        'phase': 'Phase 3.2 / Phase 4',
        'experiment_name': 'Locked External Validation',
        'source_file': 'experiments/phase4_external_validation/reports/external_validation_report.md',
        'metric_or_claim': 'External Generalization Failure Metrics',
        'reported_value': 'Swin-Tiny: Acc 38.12%, Bal Acc 43.83%, Macro-F1 32.64%, ROC-AUC 0.6110, COVID-19 Precision 4.26%; DenseNet121: Acc 30.64%, Bal Acc 38.38%, Macro-F1 26.04%, ROC-AUC 0.6131',
        'denominator': '842 external images (809 pediatric Kermany + 33 adult web COVID)',
        'evaluation_split': 'External Cohort (N = 842: 304 Normal, 505 Pneumonia, 33 COVID-19)',
        'statistical_test': 'Point estimation on quarantined external cohort',
        'confidence_interval': 'Swin-Tiny 95% CI Acc: [34.8%, 41.5%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.3 & Table 4 (External Validation Failure)',
        'limitations': 'Perfect confounding between disease class, patient age (pediatric vs adult), and source site; COVID-19 cohort size (N=33) inadequate',
        'verification_notes': 'Audited in Phase 4.1. Catastrophic performance drop confirms models do not generalize under domain shift'
    },
    {
        'evidence_id': 'EVID-08',
        'phase': 'Phase 3 / 3.1 / 5',
        'experiment_name': 'Explainability & Quantitative Localization',
        'source_file': 'experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv',
        'metric_or_claim': 'Grad-CAM Localization Concordance on RSNA Lesions',
        'reported_value': 'Pointing Game Hit Rate: Swin 26.11% ± 43.9% vs DenseNet 22.19% ± 41.6% (Diff: +3.93%, p=0.043); Energy Inside Box: Swin 14.23% ± 10.8% vs DenseNet 21.51% ± 15.6% (Diff: -7.28%, p<0.001); IoU Proxy: Swin 13.56% vs DenseNet 18.82%; Dice Proxy: Swin 22.32% vs DenseNet 29.65%',
        'denominator': '942 radiologist-annotated pneumonia bounding boxes from RSNA test cohort',
        'evaluation_split': 'RSNA Test Subset (N = 942 bounding boxes)',
        'statistical_test': 'Paired t-test and bootstrap 95% confidence intervals',
        'confidence_interval': 'Pointing Game Hit Diff 95% CI: [+0.11%, +7.54%]; Energy Inside Box Diff 95% CI: [-7.77%, -6.81%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.4 & Table 5 (Explainability and Localization)',
        'limitations': 'Peak activation falls outside annotated box in >73% of cases; IoU/Dice are coarse bounding-box overlap proxies, NOT segmentation',
        'verification_notes': 'Verified in Phase 3.1 and Phase 5.1. Grad-CAM provides visual illustrations, not causal localization'
    },
    {
        'evidence_id': 'EVID-09',
        'phase': 'Phase 3 / 3.1 / 5',
        'experiment_name': 'Adebayo Parameter Randomization Sanity Check',
        'source_file': 'experiments/phase3_1_corrective_audit/explainability_sanity_reaudit.md',
        'metric_or_claim': 'Model Parameter Sensitivity (Grad-CAM Sanity Check)',
        'reported_value': 'Spearman rank correlation to baseline CAM collapses: Stage 0 (Trained) = 1.0000; Stage 1 (Classifier Scrambled) = 0.1137; Stage 2 (DenseBlock 4 Scrambled) = 0.0812; Stage 3 (Full Backbone Randomization) = 0.0493',
        'denominator': '30 deterministic test radiographs across 4 cascading destruction stages',
        'evaluation_split': 'Sanity check test sample (N = 30)',
        'statistical_test': 'Spearman rank correlation coefficient across pixel attribution maps',
        'confidence_interval': 'Mean rank correlation across 30 cases',
        'evidence_status': 'VERIFIED',
        'manuscript_usage': 'Section 5.4 (Sanity Checks on Explainability)',
        'limitations': 'Label randomization test and pixel perturbation sensitivity curves were not performed',
        'verification_notes': 'Verified in Phase 3.1 and Phase 5. Grad-CAM passes the weight sensitivity test'
    },
    {
        'evidence_id': 'EVID-10',
        'phase': 'Phase 4.2 / 4.2.1 / 5',
        'experiment_name': 'Visual Radiograph Retrieval',
        'source_file': 'experiments/phase4_2_corrective_audit/final_reconciliation/visual_retrieval_paired_statistics.csv',
        'metric_or_claim': 'Visual Retrieval Accuracy (DenseNet121 vs Swin-Tiny)',
        'reported_value': 'DenseNet121 Precision@1 = 69.17% vs Swin-Tiny Precision@1 = 61.67% (Observed Difference: +7.50%, paired bootstrap p = 0.0008, McNemar b=92, c=47, p=0.0002); Spatial Baseline Precision@1 = 33.50%',
        'denominator': '600 test query radiographs evaluated against 6,000 training gallery radiographs',
        'evaluation_split': 'Visual Retrieval Benchmark (600 queries / 6,000 gallery)',
        'statistical_test': 'Paired bootstrap test (B=2,500) and McNemar test on top-1 retrieval accuracy',
        'confidence_interval': 'Bootstrap 95% CI on P@1 Diff: [+3.83%, +11.17%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.5 & Table 6 (Visual Radiograph Retrieval)',
        'limitations': 'Zero verified leakage among authentic IDs, but patient independence unproven for records with missing IDs',
        'verification_notes': 'Verified in Phase 4.2.1 and Phase 5. DenseNet121 significantly outperforms Swin-Tiny in visual retrieval'
    },
    {
        'evidence_id': 'EVID-11',
        'phase': 'Phase 4.2 / 4.2.1 / 5',
        'experiment_name': 'Medical Document Retrieval',
        'source_file': 'experiments/phase4_2_corrective_audit/final_reconciliation/medical_retrieval_paired_statistics.csv',
        'metric_or_claim': 'Deduplicated Medical Document Retrieval Accuracy',
        'reported_value': 'BM25 mAP = 0.9361 vs Dense MiniLM mAP = 0.8524 (Diff: +0.0837, paired p = 0.0408, Holm p = 0.1224); Hybrid RRF mAP = 0.8861 (BM25 vs Hybrid diff: +0.0500, p = 0.1432)',
        'denominator': '24 answerable clinical guideline questions on medical knowledge corpus',
        'evaluation_split': 'Medical Retrieval Benchmark (24 questions)',
        'statistical_test': 'Paired bootstrap test (B=2,500) and Holm-Bonferroni multiplicity correction',
        'confidence_interval': 'BM25 vs MiniLM 95% CI: [+0.0028, +0.1785]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.6 & Table 7 (Medical Literature Retrieval)',
        'limitations': 'Small benchmark (N=24 questions); queries heavily overlap with guideline section headings; no statistical significance after Holm correction',
        'verification_notes': 'Reconciled in Phase 5.1.1. Chunk-level inflated metrics (>1.0 mAP) were corrected to deduplicated document ranking'
    },
    {
        'evidence_id': 'EVID-12',
        'phase': 'Phase 4.2 / 4.2.1 / 5',
        'experiment_name': 'RAG Generation & Evidence Grounding',
        'source_file': 'experiments/phase4_2_corrective_audit/rag_metrics_recalculated.csv',
        'metric_or_claim': 'Atomic Claim Groundedness in Evidence-Constrained RAG',
        'reported_value': 'Config D (Evidence-Constrained): Strict Groundedness = 85.51% (59/69), Lenient Groundedness = 86.96% (60/69), Unsupported Claims = 13.04% (9/69), Abstention on Unanswerable = 66.67% (4/6), False Abstention = 4.17% (1/24); Config C: Strict = 77.27% (68/88), Lenient = 80.68% (71/88), Unsupported = 19.32% (17/88)',
        'denominator': 'Config D: 69 atomic claims across 24 answerable queries; Config C: 88 atomic claims',
        'evaluation_split': 'RAG Generation Benchmark (24 answerable + 6 unanswerable questions)',
        'statistical_test': 'Exact proportion evaluation on atomic proposition annotations',
        'confidence_interval': 'Exact counts (59/69, 68/88)',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.7 & Table 8 (RAG Evaluation)',
        'limitations': 'Configs A/B evaluated holistically at answer level and cannot be directly compared to C/D; annotators were ML engineers, not radiologists',
        'verification_notes': 'Audited in Phase 4.2.1 and Phase 5.1. Evidence constraints significantly reduce unsupported statements'
    },
    {
        'evidence_id': 'EVID-13',
        'phase': 'Phase 5 / 5.1 / 5.1.1',
        'experiment_name': 'Preprocessing Pipeline Ablation',
        'source_file': 'experiments/phase5_1_1_final_numerical_reconciliation/preprocessing_claim_reconciliation.csv',
        'metric_or_claim': 'Arm 4 (Compound Clipping + CLAHE) vs Arm 2 Pipeline Comparison',
        'reported_value': 'Mean test macro-F1 difference (Arm4 - Arm2): -0.59% ± 0.65% (SE: 0.26%, t = -2.2452, p = 0.0747, 95% CI: [-1.28%, +0.09%]); Mean val macro-F1 difference: -0.15% ± 1.92%',
        'denominator': 'N = 6 matched seed pairs (Swin-Tiny and EfficientNet-B0 across seeds 42, 123, 456)',
        'evaluation_split': 'Internal Test Cohort (4,828 images per model run)',
        'statistical_test': 'One-sample Student-t test across N=6 seed differences (df=5)',
        'confidence_interval': 'Student-t 95% CI: [-1.28%, +0.09%]',
        'evidence_status': 'VERIFIED_WITH_LIMITATIONS',
        'manuscript_usage': 'Section 5.8 & Table 9 (Preprocessing Ablation)',
        'limitations': 'Arm 4 is a compound pipeline (clipping + CLAHE); isolated CLAHE was never evaluated; interval crosses zero (p=0.0747)',
        'verification_notes': 'Reconciled in Phase 5.1.1. Standalone claim that CLAHE was ineffective is retracted; Arm 2 is preferred for computational efficiency'
    },
    {
        'evidence_id': 'EVID-14',
        'phase': 'Phase 3.1 / 4.2.1 / 5.1.1',
        'experiment_name': 'Latency Benchmarking Dissection',
        'source_file': 'experiments/phase5_1_1_final_numerical_reconciliation/latency_arithmetic_reconciliation.csv',
        'metric_or_claim': 'Point-of-Care vs Batched vs Full-Pipeline Latency',
        'reported_value': 'Point-of-care B=1 GPU forward pass: Swin-Tiny = 12.40 ms median vs DenseNet121 = 19.84 ms median; Batched B=32 per-sample: DenseNet121 = 2.11 ms vs Swin-Tiny = 3.06 ms; Full visual retrieval pipeline: Mean = 60.68 ms, Median = 68.89 ms, P95 = 80.31 ms',
        'denominator': 'Model-only: 200 iterations (50 warmup); Full pipeline: 50 end-to-end queries',
        'evaluation_split': 'Inference Benchmarks on NVIDIA RTX 4060 GPU and Host CPU',
        'statistical_test': 'Hardware timing with explicit torch.cuda.synchronize()',
        'confidence_interval': 'Distribution percentiles (Median, P95, Mean ± SD)',
        'evidence_status': 'VERIFIED',
        'manuscript_usage': 'Section 5.9 & Table 10 (Latency and Computational Profile)',
        'limitations': 'Component microbenchmarks were measured independently and must not be presented as additive profile slices of the full pipeline',
        'verification_notes': 'Reconciled in Phase 5.1.1. DenseNet kernel launch overhead makes it slower at B=1, but faster under high-throughput batching'
    },
    {
        'evidence_id': 'EVID-15',
        'phase': 'Phase 5 / 5.1 / 5.1.1',
        'experiment_name': 'End-to-End System Integration',
        'source_file': 'experiments/phase5_ablation_statistical_analysis/end_to_end_component_analysis.md',
        'metric_or_claim': 'Cascading Error Vulnerability in Vision-to-RAG Pipeline',
        'reported_value': 'Demonstrated failure mode in Case 4 (pediatric CXR misclassified as COVID-19 triggering false COVID-19 literature retrieval and false generative clinical impression)',
        'denominator': 'Qualitative trace analysis across 4 end-to-end cases',
        'evaluation_split': 'End-to-end qualitative evaluation sample',
        'statistical_test': 'Qualitative trace audit of prompt conditionality',
        'confidence_interval': 'Qualitative case demonstration',
        'evidence_status': 'EXPLORATORY',
        'manuscript_usage': 'Section 5.7 & Section 6 (Discussion: Cascading Errors)',
        'limitations': 'Empirical conditional probability across all 888 test classification errors was not systematically annotated; must be reported as an observed vulnerability, not a proven population rate',
        'verification_notes': 'Corrected in Phase 5.1 and 5.1.1. Represents a critical architectural design limitation'
    }
]

ev_df = pd.DataFrame(evidence_items)
ev_path = os.path.join(p6_dir, "phase6_evidence_inventory.csv")
ev_df.to_csv(ev_path, index=False)
ev_df.to_csv(os.path.join(p6_dir, "evidence_inventory", "phase6_evidence_inventory.csv"), index=False)
print(f"Saved Evidence Inventory to {ev_path} ({len(ev_df)} items)")

# 2. Claim Ledger
claim_items = [
    {
        'claim_id': 'CLM-01',
        'evidence_id': 'EVID-01',
        'manuscript_section': '3.1 Dataset Provenance',
        'claim_statement': 'The multi-source experimental cohort comprises 32,018 harmonized chest radiographs (21,007 Normal, 6,775 Non-COVID Pneumonia, and 4,236 COVID-19).',
        'claim_classification': 'VERIFIED',
        'permitted_language': 'Factual reporting of reconstructed dataset size and label breakdown.',
        'prohibited_language': 'Do not claim the dataset represents a natural clinical prevalence distribution.'
    },
    {
        'claim_id': 'CLM-02',
        'evidence_id': 'EVID-02',
        'manuscript_section': '1. Introduction & 5.1 Dataset Audit',
        'claim_statement': 'Substantial source-class confounding exists in public CXR compilations (Cramér\'s V = 0.6914); a shallow ResNet-18 achieves 94.84% accuracy in identifying the source repository from raw pixels.',
        'claim_classification': 'VERIFIED',
        'permitted_language': 'Source-class association poses an intrinsic risk of shortcut learning and site-specific artifact exploitation.',
        'prohibited_language': 'Do not claim harmonization completely eliminated source-specific confounding.'
    },
    {
        'claim_id': 'CLM-03',
        'evidence_id': 'EVID-03',
        'manuscript_section': '3.2 Data Integrity and Leakage Audit',
        'claim_statement': 'Zero exact duplicate images exist across partitions; however, patient-level independence cannot be established for datasets lacking authentic hospital patient identifiers.',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Exact bitwise deduplication was enforced, but missing identifiers preclude rigorous patient-split isolation for public COVID-19 collections.',
        'prohibited_language': 'Do not state that zero verified overlap among authentic IDs proves total patient independence.'
    },
    {
        'claim_id': 'CLM-04',
        'evidence_id': 'EVID-04',
        'manuscript_section': '5.2 Architecture Benchmarking',
        'claim_statement': 'Across three independent training seeds on the internal test cohort (N=4,828), Swin-Tiny achieved a mean macro-F1 of 80.42% ± 0.80% and DenseNet121 achieved 79.72% ± 0.52%, both outperforming EfficientNet-B0 (77.43% ± 0.56%) and ResNet50 (76.60% ± 1.44%).',
        'claim_classification': 'VERIFIED',
        'permitted_language': 'Report sample mean and standard deviation across seeds. DenseNet121 achieves competitive macro-F1 with 4x fewer parameters (6.96M vs 27.52M).',
        'prohibited_language': 'Do not claim 5-epoch training represents fully converged models.'
    },
    {
        'claim_id': 'CLM-05',
        'evidence_id': 'EVID-05',
        'manuscript_section': '5.2 Architecture Benchmarking & 6. Discussion',
        'claim_statement': 'The aggregate architecture-level mean difference between Swin-Tiny and DenseNet121 (+0.70%) is not statistically significant (Student-t df=2, 95% CI: [-2.46%, +3.86%], p = 0.4402).',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Swin-Tiny demonstrates no statistically significant macro-F1 superiority over DenseNet121 across seeds.',
        'prohibited_language': 'Do not equate p > 0.05 with proven equivalence or interchangeability.'
    },
    {
        'claim_id': 'CLM-06',
        'evidence_id': 'EVID-06',
        'manuscript_section': '5.2 Selected Checkpoint Performance',
        'claim_statement': 'Evaluating the two frozen checkpoint weights selected for downstream phases (Swin-Tiny Seed 123 vs DenseNet121 Seed 456) yields a macro-F1 difference of +0.84% (81.01% vs 80.17%, paired bootstrap 95% CI: [-0.04%, +1.74%], Holm-adjusted p = 0.1168).',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Clearly state this comparison evaluates the two specific selected checkpoints, not architecture-level mean expectation.',
        'prohibited_language': 'Do not cite this +0.84% checkpoint difference to assert Swin-Tiny is the superior architecture.'
    },
    {
        'claim_id': 'CLM-07',
        'evidence_id': 'EVID-07',
        'manuscript_section': '5.3 External Validation Failure',
        'claim_statement': 'When evaluated on an independent external cohort (N=842: 809 pediatric Kermany + 33 adult COVID-19), classification accuracy dropped catastrophically to 38.12% for Swin-Tiny and 30.64% for DenseNet121 (macro-F1: 32.64% and 26.04%).',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Document the severe failure of internal models under domain shift. Note that disease, age, and source repository are perfectly confounded in this cohort.',
        'prohibited_language': 'Do not attribute failure solely to pediatric age shift or claim the 33 COVID-19 images constitute a valid external COVID evaluation.'
    },
    {
        'claim_id': 'CLM-08',
        'evidence_id': 'EVID-08',
        'manuscript_section': '5.4 Explainability and Localization',
        'claim_statement': 'On 942 radiologist-annotated pneumonia bounding boxes, Grad-CAM pointing game hit rates were 26.11% for Swin-Tiny and 22.19% for DenseNet121; energy mass inside the pathology was 14.23% vs 21.51%.',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Classify Grad-CAM heatmaps as exploratory visual illustrations with weak concordance to radiologist annotations (>73% peak activations fall outside the box).',
        'prohibited_language': 'Do not describe IoU/Dice proxies as segmentation performance or claim Grad-CAM proves causal model reasoning.'
    },
    {
        'claim_id': 'CLM-09',
        'evidence_id': 'EVID-09',
        'manuscript_section': '5.4 Sanity Checks on Explainability',
        'claim_statement': 'Grad-CAM attributions for DenseNet121 passed the Adebayo parameter-randomization sanity check, with rank correlation collapsing from 1.0000 to 0.0493 upon cascading layer scrambling.',
        'claim_classification': 'VERIFIED',
        'permitted_language': 'Grad-CAM is sensitive to learned network weights and does not function merely as an edge or contrast detector.',
        'prohibited_language': 'Do not claim unperformed sanity checks (label randomization or pixel perturbation curves) passed.'
    },
    {
        'claim_id': 'CLM-10',
        'evidence_id': 'EVID-10',
        'manuscript_section': '5.5 Visual Radiograph Retrieval',
        'claim_statement': 'In training-gallery radiograph retrieval (600 queries / 6,000 gallery), DenseNet121 embeddings significantly outperformed Swin-Tiny in Precision@1 (69.17% vs 61.67%, difference +7.50%, 95% CI: [+3.83%, +11.17%], p = 0.0008).',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'DenseNet121 features yield significantly higher top-1 diagnostic category retrieval than Swin-Tiny on this benchmark.',
        'prohibited_language': 'Do not claim retrieval establishes clinical case matching without radiologist verification.'
    },
    {
        'claim_id': 'CLM-11',
        'evidence_id': 'EVID-11',
        'manuscript_section': '5.6 Medical Literature Retrieval',
        'claim_statement': 'On 24 clinical guideline queries under deduplicated document ranking, BM25 achieved an mAP of 0.9361 compared to 0.8524 for MiniLM (difference +0.0837, unadjusted p = 0.0408, Holm-adjusted p = 0.1224).',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'BM25 performs competitively on keyword-heavy guideline queries where headings match query terms.',
        'prohibited_language': 'Do not claim BM25 is universally superior to dense retrieval in open-domain clinical literature.'
    },
    {
        'claim_id': 'CLM-12',
        'evidence_id': 'EVID-12',
        'manuscript_section': '5.7 RAG Generation & Grounding',
        'claim_statement': 'In atomic claim evaluation of generative reports (Configs C & D), strict evidence constraints reduced unsupported claims from 19.32% (17/88) to 13.04% (9/69) and achieved 66.67% (4/6) abstention on unanswerable questions.',
        'claim_classification': 'VERIFIED_WITH_LIMITATIONS',
        'permitted_language': 'Evidence-constrained prompting improves atomic grounding and enables abstention on out-of-corpus queries.',
        'prohibited_language': 'Do not compare atomic claim metrics directly to answer-level holistic rates from Configs A/B; do not claim clinical accuracy without radiologist annotation.'
    },
    {
        'claim_id': 'CLM-13',
        'evidence_id': 'EVID-13',
        'manuscript_section': '5.8 Preprocessing Pipeline Comparison',
        'claim_statement': 'Comparing compound Arm 4 (clipping + CLAHE) to Arm 2 (standard letterbox) across six matched seed pairs yielded a mean test macro-F1 difference of -0.59% (Student-t 95% CI: [-1.28%, +0.09%], p = 0.0747).',
        'claim_classification': 'RETRACTED (Standalone CLAHE Claim Retracted; Compound Comparison Verified)',
        'permitted_language': 'Report the comparison strictly between compound Arm 4 and standard Arm 2 pipelines. Arm 2 is selected for computational parsimony.',
        'prohibited_language': 'FORMALLY RETRACTED: Do not state that CLAHE was independently shown to be ineffective or redundant.'
    },
    {
        'claim_id': 'CLM-14',
        'evidence_id': 'EVID-14',
        'manuscript_section': '5.9 Latency and Computational Profile',
        'claim_statement': 'Point-of-care single-image forward latency with CUDA synchronization is lower for Swin-Tiny (12.40 ms median) than DenseNet121 (19.84 ms median) due to kernel launch overhead; under batching (B=32), DenseNet121 is faster (2.11 ms vs 3.06 ms per sample). Full visual retrieval query latency averages 60.68 ms.',
        'claim_classification': 'VERIFIED',
        'permitted_language': 'Document trade-offs between point-of-care single-image latency and high-throughput batched inference.',
        'prohibited_language': 'Do not cite unbenchmarked proxy numbers (5.1 ms vs 8.2 ms) or present component microbenchmarks as an additive decomposition.'
    },
    {
        'claim_id': 'CLM-15',
        'evidence_id': 'EVID-15',
        'manuscript_section': '5.7 & 6. Discussion (Cascading Errors)',
        'claim_statement': 'The modular pipeline exhibits an architectural vulnerability where upstream visual classification errors propagate unconditionally into downstream retrieval and generative reporting, as demonstrated in Case 4.',
        'claim_classification': 'EXPLORATORY (Case Study Demonstration)',
        'permitted_language': 'Discuss error propagation as a demonstrated failure mode and critical architectural risk in multi-component clinical AI.',
        'prohibited_language': 'Do not claim an exact empirical cascading error probability of 1.0 (100%) across all test classification errors.'
    },
    {
        'claim_id': 'CLM-16',
        'evidence_id': 'N/A',
        'manuscript_section': 'Throughout Manuscript',
        'claim_statement': 'ClinFusionAI is a clinically validated diagnostic system suitable for point-of-care hospital deployment.',
        'claim_classification': 'RETRACTED / STRICTLY PROHIBITED',
        'permitted_language': 'NONE. The system is strictly a modular research prototype.',
        'prohibited_language': 'Any claim of clinical utility, clinical readiness, or diagnostic efficacy is strictly prohibited.'
    }
]

cl_df = pd.DataFrame(claim_items)
cl_path = os.path.join(p6_dir, "phase6_claim_ledger.csv")
cl_df.to_csv(cl_path, index=False)
cl_df.to_csv(os.path.join(p6_dir, "claim_ledger", "phase6_claim_ledger.csv"), index=False)
print(f"Saved Claim Ledger to {cl_path} ({len(cl_df)} items)")
