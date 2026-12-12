import pandas as pd
import numpy as np

def run_audit_d():
    pred_path = r"D:\ClinFusionAI\experiments\phase4_external_validation\predictions\external_image_predictions.csv"
    df = pd.read_csv(pred_path)
    
    print(f"Total cohort: {len(df)}")
    
    classes = ['Normal', 'Non-COVID Pneumonia', 'COVID-19']
    
    results = {}
    
    for prefix, model_name in [('swin', 'Swin-Tiny'), ('densenet', 'DenseNet121')]:
        pred_col = f'{prefix}_predicted_class_name'
        conf_col = f'{prefix}_confidence'
        calib_conf_col = f'{prefix}_calibrated_confidence'
        correct_col = f'{prefix}_is_correct'
        
        # 1. COVID-19 false positives among Normal images
        fp_norm_covid = len(df[(df['ground_truth_class_name'] == 'Normal') & (df[pred_col] == 'COVID-19')])
        
        # 2. COVID-19 false positives among Pneumonia images
        fp_pneu_covid = len(df[(df['ground_truth_class_name'] == 'Non-COVID Pneumonia') & (df[pred_col] == 'COVID-19')])
        
        # Total COVID-19 false positives
        total_covid_fp = len(df[(df['ground_truth_class_name'] != 'COVID-19') & (df[pred_col] == 'COVID-19')])
        
        # 3. COVID-19 false-negative cases
        fn_covid = len(df[(df['ground_truth_class_name'] == 'COVID-19') & (df[pred_col] != 'COVID-19')])
        
        # Class-specific error rates
        class_error_rates = {}
        for c in classes:
            c_df = df[df['ground_truth_class_name'] == c]
            errs = len(c_df[c_df[pred_col] != c])
            class_error_rates[c] = {
                'total': len(c_df),
                'errors': errs,
                'error_rate': errs / len(c_df)
            }
            
        # Confidence distribution for correct predictions
        correct_conf = df[df[correct_col]][conf_col]
        error_conf = df[~df[correct_col]][conf_col]
        
        correct_calib_conf = df[df[correct_col]][calib_conf_col]
        error_calib_conf = df[~df[correct_col]][calib_conf_col]
        
        # High-confidence incorrect predictions (>= 0.80 and >= 0.90)
        high_conf_80 = len(df[(~df[correct_col]) & (df[conf_col] >= 0.80)])
        high_conf_90 = len(df[(~df[correct_col]) & (df[conf_col] >= 0.90)])
        
        calib_high_conf_80 = len(df[(~df[correct_col]) & (df[calib_conf_col] >= 0.80)])
        calib_high_conf_90 = len(df[(~df[correct_col]) & (df[calib_conf_col] >= 0.90)])
        
        # Confusion matrix on pediatric images (Kermany: N=809)
        ped_df = df[df['origin_subcohort'].str.contains('Kermany')]
        ped_cm = pd.crosstab(ped_df['ground_truth_class_name'], ped_df[pred_col])
        
        results[model_name] = {
            'fp_norm_covid': fp_norm_covid,
            'fp_pneu_covid': fp_pneu_covid,
            'total_covid_fp': total_covid_fp,
            'fn_covid': fn_covid,
            'class_error_rates': class_error_rates,
            'correct_conf_stats': {
                'mean': float(correct_conf.mean()),
                'std': float(correct_conf.std()),
                'median': float(correct_conf.median()),
                'p25': float(correct_conf.quantile(0.25)),
                'p75': float(correct_conf.quantile(0.75))
            },
            'error_conf_stats': {
                'mean': float(error_conf.mean()),
                'std': float(error_conf.std()),
                'median': float(error_conf.median()),
                'p25': float(error_conf.quantile(0.25)),
                'p75': float(error_conf.quantile(0.75))
            },
            'correct_calib_conf_stats': {
                'mean': float(correct_calib_conf.mean()),
                'std': float(correct_calib_conf.std()),
                'median': float(correct_calib_conf.median())
            },
            'error_calib_conf_stats': {
                'mean': float(error_calib_conf.mean()),
                'std': float(error_calib_conf.std()),
                'median': float(error_calib_conf.median())
            },
            'high_conf_80': high_conf_80,
            'high_conf_90': high_conf_90,
            'calib_high_conf_80': calib_high_conf_80,
            'calib_high_conf_90': calib_high_conf_90,
            'ped_cm': ped_cm.to_dict()
        }
        
    import json
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    run_audit_d()
