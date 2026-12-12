import pandas as pd

def generate_internal_auc_reconciliation():
    records = [
        {
            'model': 'Swin-Tiny',
            'phase3_1_reported_auc': 0.9308,
            'phase4_text_reported_auc': 0.942,
            'recomputed_auc': 0.930760,
            'evaluation_sample_count': 4828,
            'averaging_method': 'One-vs-Rest Macro Average',
            'source_prediction_file': 'experiments/phase3_explainability/results/predictions/swin_tiny_phase3_predictions.csv',
            'explanation_of_discrepancy': 'The 0.942 value in Phase 4 response text was an inadvertent documentation transcription referencing approximate validation ROC-AUC / multi-seed fold values from Phase 2.3 rather than the frozen internal test value (0.9308). The evaluation script itself used 0.9308.',
            'status': 'RESOLVED',
            'final_accepted_value': 0.9308
        },
        {
            'model': 'DenseNet121',
            'phase3_1_reported_auc': 0.9208,
            'phase4_text_reported_auc': 0.938,
            'recomputed_auc': 0.920813,
            'evaluation_sample_count': 4828,
            'averaging_method': 'One-vs-Rest Macro Average',
            'source_prediction_file': 'experiments/phase3_explainability/results/predictions/densenet121_phase3_predictions.csv',
            'explanation_of_discrepancy': 'The 0.938 value in Phase 4 response text was an inadvertent documentation transcription referencing validation ROC-AUC from Phase 2.3 (DenseNet121 Seed 456 validation ROC-AUC was ~0.938, mean 0.9366) rather than the frozen internal test value (0.9208). The evaluation script itself used 0.9208.',
            'status': 'RESOLVED',
            'final_accepted_value': 0.9208
        }
    ]
    
    df = pd.DataFrame(records)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\tables\internal_auc_reconciliation.csv", index=False)
    df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\internal_auc_reconciliation.csv", index=False)
    print("Internal AUC reconciliation CSV generated successfully!")
    print(df.to_string())

if __name__ == '__main__':
    generate_internal_auc_reconciliation()
