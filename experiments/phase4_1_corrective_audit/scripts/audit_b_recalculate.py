import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    roc_auc_score, log_loss, confusion_matrix, brier_score_loss
)

def multiclass_brier_score(y_true_indices, probs):
    N, C = probs.shape
    y_one_hot = np.zeros((N, C))
    y_one_hot[np.arange(N), y_true_indices] = 1.0
    return float(np.mean(np.sum((probs - y_one_hot) ** 2, axis=1)))

def audit_b_recalculate():
    pred_path = r"D:\ClinFusionAI\experiments\phase4_external_validation\predictions\external_image_predictions.csv"
    df = pd.read_csv(pred_path)
    print(f"Loaded {len(df)} predictions from {pred_path}")
    
    classes = ['Normal', 'Non-COVID Pneumonia', 'COVID-19']
    class_to_idx = {c: i for i, c in enumerate(classes)}
    
    y_true_names = df['ground_truth_class_name'].values
    y_true_idx = df['ground_truth_class_id'].values
    
    # Check consistency of ground truth class id and name
    for i, row in df.iterrows():
        assert class_to_idx[row['ground_truth_class_name']] == row['ground_truth_class_id'], f"Mismatch at row {i}"
        
    overall_records = []
    per_class_records = []
    cm_records = []
    
    for prefix, model_name in [('swin', 'Swin-Tiny'), ('densenet', 'DenseNet121')]:
        y_pred_names = df[f'{prefix}_predicted_class_name'].values
        y_pred_idx = df[f'{prefix}_predicted_class_id'].values
        
        # Check consistency of prediction id and name
        for i, row in df.iterrows():
            assert class_to_idx[row[f'{prefix}_predicted_class_name']] == row[f'{prefix}_predicted_class_id']
            
        prob_cols = [f'{prefix}_prob_normal', f'{prefix}_prob_pneumonia', f'{prefix}_prob_covid']
        probs = df[prob_cols].values
        
        # Verify argmax matches predicted class
        probs_argmax = np.argmax(probs, axis=1)
        np.testing.assert_array_equal(probs_argmax, y_pred_idx)
        
        # Compute Overall Metrics
        acc = accuracy_score(y_true_idx, y_pred_idx)
        bal_acc = balanced_accuracy_score(y_true_idx, y_pred_idx)
        
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
            y_true_idx, y_pred_idx, average='macro', zero_division=0
        )
        _, _, weighted_f1, _ = precision_recall_fscore_support(
            y_true_idx, y_pred_idx, average='weighted', zero_division=0
        )
        
        macro_roc_auc = roc_auc_score(y_true_idx, probs, multi_class='ovr', average='macro')
        nll = log_loss(y_true_idx, probs)
        brier = multiclass_brier_score(y_true_idx, probs)
        
        overall_records.append({
            'model': model_name,
            'cohort': 'External Test (N=842)',
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'macro_precision': macro_prec,
            'macro_recall': macro_rec,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'macro_roc_auc': macro_roc_auc,
            'negative_log_likelihood': nll,
            'brier_score': brier
        })
        
        # Per class metrics
        prec_arr, rec_arr, f1_arr, supp_arr = precision_recall_fscore_support(
            y_true_idx, y_pred_idx, labels=[0, 1, 2], zero_division=0
        )
        
        cm = confusion_matrix(y_true_idx, y_pred_idx, labels=[0, 1, 2])
        
        for c_idx, c_name in enumerate(classes):
            tp = int(cm[c_idx, c_idx])
            fn = int(np.sum(cm[c_idx, :]) - tp)
            fp = int(np.sum(cm[:, c_idx]) - tp)
            tn = int(np.sum(cm) - tp - fn - fp)
            
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            prec = prec_arr[c_idx]
            rec = rec_arr[c_idx]
            f1 = f1_arr[c_idx]
            supp = supp_arr[c_idx]
            
            # One-vs-Rest ROC-AUC
            y_true_bin = (y_true_idx == c_idx).astype(int)
            ovr_auc = roc_auc_score(y_true_bin, probs[:, c_idx])
            
            per_class_records.append({
                'model': model_name,
                'class_name': c_name,
                'class_id': c_idx,
                'support': int(supp),
                'true_positives': tp,
                'false_positives': fp,
                'false_negatives': fn,
                'true_negatives': tn,
                'sensitivity': float(sens),
                'specificity': float(spec),
                'precision': float(prec),
                'recall': float(rec),
                'f1': float(f1),
                'ovr_roc_auc': float(ovr_auc)
            })
            
            # Confusion matrix record
            for pred_c_idx, pred_c_name in enumerate(classes):
                cm_records.append({
                    'model': model_name,
                    'true_class': c_name,
                    'predicted_class': pred_c_name,
                    'count': int(cm[c_idx, pred_c_idx])
                })
                
    overall_df = pd.DataFrame(overall_records)
    per_class_df = pd.DataFrame(per_class_records)
    cm_df = pd.DataFrame(cm_records)
    
    # Save to metrics and tables in phase4_1
    overall_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\metrics\external_metrics_recomputed.csv", index=False)
    overall_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\external_metrics_recomputed.csv", index=False)
    
    per_class_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\metrics\external_per_class_recomputed.csv", index=False)
    per_class_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\external_per_class_recomputed.csv", index=False)
    
    cm_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\tables\confusion_matrix_reconciliation.csv", index=False)
    cm_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\confusion_matrix_reconciliation.csv", index=False)
    
    print("Recalculation complete!")
    print("\n--- RECOMPUTED OVERALL METRICS ---")
    print(overall_df.to_string())
    print("\n--- RECOMPUTED PER-CLASS METRICS ---")
    print(per_class_df.to_string())

if __name__ == '__main__':
    audit_b_recalculate()
