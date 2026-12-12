import json
import pandas as pd
import numpy as np

def run_error_analysis():
    preds_file = r"D:\ClinFusionAI\experiments\phase4_external_validation\predictions\external_image_predictions.csv"
    df = pd.read_csv(preds_file)
    
    classes = ['Normal', 'Non-COVID Pneumonia', 'COVID-19']
    
    summary = {
        "cohort_size": len(df),
        "class_counts": df['ground_truth_class_name'].value_counts().to_dict(),
        "subcohort_counts": df['origin_subcohort'].value_counts().to_dict(),
        "age_group_counts": df['age_group'].value_counts().to_dict(),
        "swin_tiny": {},
        "densenet121": {},
        "comparative_breakdown": {}
    }
    
    for prefix, name in [('swin', 'swin_tiny'), ('densenet', 'densenet121')]:
        pred_col = f'{prefix}_predicted_class_name'
        conf_col = f'{prefix}_confidence'
        calib_conf_col = f'{prefix}_calibrated_confidence'
        correct_col = f'{prefix}_is_correct'
        
        is_error = ~df[correct_col]
        error_df = df[is_error]
        
        total_errors = int(len(error_df))
        error_rate = float(total_errors / len(df))
        
        # High confidence errors (raw confidence >= 0.80)
        high_conf_errors = error_df[error_df[conf_col] >= 0.80]
        # High confidence errors on calibrated confidence >= 0.80
        high_conf_calib_errors = error_df[error_df[calib_conf_col] >= 0.80]
        
        # Subcohort error distribution
        subcohort_errors = error_df['origin_subcohort'].value_counts().to_dict()
        subcohort_error_rates = {}
        for sub, count in df['origin_subcohort'].value_counts().items():
            err_count = subcohort_errors.get(sub, 0)
            subcohort_error_rates[sub] = {
                "errors": int(err_count),
                "total": int(count),
                "error_rate": float(err_count / count)
            }
            
        # Error category classification
        cat1 = df[(df['ground_truth_class_name'] == 'Normal') & (df[pred_col] == 'COVID-19')] # Catastrophic false alarm
        cat2 = df[(df['ground_truth_class_name'] == 'Normal') & (df[pred_col] == 'Non-COVID Pneumonia')] # False positive pneumonia
        cat3 = df[(df['ground_truth_class_name'] == 'Non-COVID Pneumonia') & (df[pred_col] == 'Normal')] # False negative pneumonia
        cat4_a = df[(df['ground_truth_class_name'] == 'Non-COVID Pneumonia') & (df[pred_col] == 'COVID-19')] # Pneumonia -> COVID
        cat4_b = df[(df['ground_truth_class_name'] == 'COVID-19') & (df[pred_col] == 'Non-COVID Pneumonia')] # COVID -> Pneumonia
        cat5 = df[(df['ground_truth_class_name'] == 'COVID-19') & (df[pred_col] == 'Normal')] # Missed COVID
        
        confusion_breakdown = {}
        for t in classes:
            confusion_breakdown[t] = {}
            for p in classes:
                confusion_breakdown[t][p] = int(((df['ground_truth_class_name'] == t) & (df[pred_col] == p)).sum())
                
        summary[name] = {
            "total_errors": total_errors,
            "error_rate": error_rate,
            "accuracy": float(df[correct_col].mean()),
            "high_conf_errors_count": int(len(high_conf_errors)),
            "high_conf_error_percentage_of_all_errors": float(len(high_conf_errors) / total_errors) if total_errors > 0 else 0.0,
            "calibrated_high_conf_errors_count": int(len(high_conf_calib_errors)),
            "mean_confidence_on_errors": float(error_df[conf_col].mean()),
            "mean_confidence_on_correct": float(df[df[correct_col]][conf_col].mean()),
            "mean_calibrated_confidence_on_errors": float(error_df[calib_conf_col].mean()),
            "mean_calibrated_confidence_on_correct": float(df[df[correct_col]][calib_conf_col].mean()),
            "error_categories": {
                "cat1_normal_to_covid": int(len(cat1)),
                "cat2_normal_to_pneumonia": int(len(cat2)),
                "cat3_pneumonia_to_normal": int(len(cat3)),
                "cat4_pneumonia_to_covid": int(len(cat4_a)),
                "cat4_covid_to_pneumonia": int(len(cat4_b)),
                "cat5_covid_to_normal": int(len(cat5)),
                "cat6_high_confidence_raw_errors": int(len(high_conf_errors)),
                "cat6_high_confidence_calibrated_errors": int(len(high_conf_calib_errors))
            },
            "subcohort_error_breakdown": subcohort_error_rates,
            "confusion_breakdown": confusion_breakdown
        }
        
    # Comparative metrics
    both_correct = int(((df['swin_is_correct']) & (df['densenet_is_correct'])).sum())
    both_error = int(((~df['swin_is_correct']) & (~df['densenet_is_correct'])).sum())
    swin_only_correct = int(((df['swin_is_correct']) & (~df['densenet_is_correct'])).sum())
    dn_only_correct = int(((~df['swin_is_correct']) & (df['densenet_is_correct'])).sum())
    
    summary["comparative_breakdown"] = {
        "both_correct": both_correct,
        "both_error": both_error,
        "swin_only_correct": swin_only_correct,
        "dn_only_correct": dn_only_correct
    }
    
    out_file = r"D:\ClinFusionAI\experiments\phase4_external_validation\metrics\error_summary.json"
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=2)
        
    print(f"Error summary saved to {out_file}")
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    run_error_analysis()
