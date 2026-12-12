import pandas as pd
import numpy as np
from sklearn.metrics import log_loss

def multiclass_brier(y_true, probs):
    N, C = probs.shape
    one_hot = np.zeros((N, C))
    one_hot[np.arange(N), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

def compute_ece_mce(y_true, probs, n_bins=15):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    mce = 0.0
    
    bin_data = []
    
    for i in range(n_bins):
        b_low = bin_boundaries[i]
        b_high = bin_boundaries[i + 1]
        
        in_bin = (confidences > b_low) & (confidences <= b_high) if i > 0 else (confidences >= b_low) & (confidences <= b_high)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            diff = np.abs(acc_in_bin - conf_in_bin)
            ece += diff * prop_in_bin
            mce = max(mce, diff)
            bin_data.append({
                'bin': i + 1,
                'range': f"[{b_low:.2f}, {b_high:.2f}]",
                'count': int(np.sum(in_bin)),
                'accuracy': float(acc_in_bin),
                'confidence': float(conf_in_bin),
                'gap': float(diff)
            })
            
    return ece, mce, bin_data

def run_audit_f():
    pred_path = r"D:\ClinFusionAI\experiments\phase4_external_validation\predictions\external_image_predictions.csv"
    df = pd.read_csv(pred_path)
    
    y_true = df['ground_truth_class_id'].values
    
    # Check temperatures
    # T_swin = 1.2687538862228394
    # T_dn = 1.1301144361495972
    
    calib_recs = []
    
    for prefix, m_name, T_val in [
        ('swin', 'Swin-Tiny', 1.2687538862228394),
        ('densenet', 'DenseNet121', 1.1301144361495972)
    ]:
        raw_probs = df[[f'{prefix}_prob_normal', f'{prefix}_prob_pneumonia', f'{prefix}_prob_covid']].values
        calib_probs = df[[f'{prefix}_calibrated_prob_normal', f'{prefix}_calibrated_prob_pneumonia', f'{prefix}_calibrated_prob_covid']].values
        
        # Raw
        raw_ece, raw_mce, raw_bins = compute_ece_mce(y_true, raw_probs, n_bins=15)
        raw_nll = log_loss(y_true, raw_probs)
        raw_brier = multiclass_brier(y_true, raw_probs)
        raw_conf = float(np.mean(np.max(raw_probs, axis=1)))
        
        calib_recs.append({
            'model': m_name,
            'state': 'Raw (Uncalibrated)',
            'temperature': 1.0,
            'ece_15bins': raw_ece,
            'mce': raw_mce,
            'brier_score': raw_brier,
            'nll': raw_nll,
            'mean_confidence': raw_conf
        })
        
        # Calibrated
        cal_ece, cal_mce, cal_bins = compute_ece_mce(y_true, calib_probs, n_bins=15)
        cal_nll = log_loss(y_true, calib_probs)
        cal_brier = multiclass_brier(y_true, calib_probs)
        cal_conf = float(np.mean(np.max(calib_probs, axis=1)))
        
        calib_recs.append({
            'model': m_name,
            'state': 'Calibrated (Val Temperature)',
            'temperature': T_val,
            'ece_15bins': cal_ece,
            'mce': cal_mce,
            'brier_score': cal_brier,
            'nll': cal_nll,
            'mean_confidence': cal_conf
        })
        
    calib_df = pd.DataFrame(calib_recs)
    print("--- RECOMPUTED CALIBRATION METRICS ---")
    print(calib_df.to_string())

if __name__ == '__main__':
    run_audit_f()
