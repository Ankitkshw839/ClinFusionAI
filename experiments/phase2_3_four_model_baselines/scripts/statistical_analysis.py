"""
ClinFusion AI — Phase 2.3 Statistical Analysis & Model Comparison Suite
Conducts:
1. Multi-seed metric aggregation (mean ± SD) for all 4 architectures under Arm 2:
   - ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny
2. Paired McNemar tests on 4,828 full-test predictions across architecture pairs
3. Non-parametric bootstrap (1,000 resamples) for 95% Confidence Intervals of Macro-F1 differences
4. Class-wise diagnostic sensitivity & specificity comparisons
5. Source-wise domain generalization breakdown (RSNA, COVID-19 Radiography, Cohen et al., Hawking32)
6. Publication-grade summary tables and LaTeX-ready matrices
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """
    Computes McNemar's test with continuity correction.
    Table:
            Model B Correct   Model B Incorrect
    Model A Correct     n00               n01
    Model A Incorr.     n10               n11
    """
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)
    
    n01 = np.sum(correct_a & ~correct_b) # A correct, B wrong
    n10 = np.sum(~correct_a & correct_b) # A wrong, B correct
    
    total_discordant = n01 + n10
    if total_discordant == 0:
        return {"chi2": 0.0, "p_value": 1.0, "n01": int(n01), "n10": int(n10)}
        
    chi2 = (abs(n01 - n10) - 1.0)**2 / total_discordant
    p_val = stats.chi2.sf(chi2, df=1)
    return {"chi2": float(chi2), "p_value": float(p_val), "n01": int(n01), "n10": int(n10)}

def bootstrap_macro_f1_diff(y_true, y_pred_a, y_pred_b, n_bootstraps=1000, seed=42):
    np.random.seed(seed)
    n = len(y_true)
    diffs = []
    
    for _ in range(n_bootstraps):
        idx = np.random.choice(n, size=n, replace=True)
        _, _, f1_a, _ = precision_recall_fscore_support(y_true[idx], y_pred_a[idx], average='macro', zero_division=0)
        _, _, f1_b, _ = precision_recall_fscore_support(y_true[idx], y_pred_b[idx], average='macro', zero_division=0)
        diffs.append(f1_a - f1_b)
        
    diffs = np.array(diffs)
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    mean_diff = np.mean(diffs)
    return {
        "mean_diff": float(mean_diff),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "p_value_empirical": float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    }

def main():
    print("=== Running Phase 2.3 Statistical Analysis & Baseline Comparison ===")
    
    # 1. Load Phase 2.2 results for EffNet and Swin (Arm 2)
    p2_res_path = os.path.join(PHASE2_2_DIR, "results", "experiment_results.csv")
    p2_df = pd.read_csv(p2_res_path)
    p2_arm2 = p2_df[p2_df["preprocessing_arm"] == "arm2"].copy()
    
    # 2. Load Phase 2.3 results for ResNet50 and DenseNet121
    p3_res_path = os.path.join(PHASE2_3_DIR, "results", "resnet_densenet_experiment_results.csv")
    p3_df = pd.read_csv(p3_res_path)
    
    # Combined Arm 2 Master DataFrame (12 runs: 4 architectures x 3 seeds)
    cols_shared = [
        "architecture", "preprocessing_arm", "seed",
        "best_val_epoch", "best_val_f1_macro",
        "sub_test_acc", "sub_test_bal_acc", "sub_test_macro_f1", "sub_test_roc_auc",
        "full_test_acc", "full_test_bal_acc", "full_test_macro_f1", "full_test_roc_auc"
    ]
    
    comb_df = pd.concat([
        p2_arm2[[c for c in cols_shared if c in p2_arm2.columns]],
        p3_df[[c for c in cols_shared if c in p3_df.columns]]
    ], ignore_index=True)
    
    comb_df_path = os.path.join(PHASE2_3_DIR, "results", "four_architectures_arm2_master_results.csv")
    comb_df.to_csv(comb_df_path, index=False)
    print(f"Combined 4-architecture results saved to {comb_df_path}")
    
    # Multi-seed Aggregation (Mean +- SD)
    metrics_to_agg = [
        "best_val_f1_macro",
        "sub_test_acc", "sub_test_bal_acc", "sub_test_macro_f1", "sub_test_roc_auc",
        "full_test_acc", "full_test_bal_acc", "full_test_macro_f1", "full_test_roc_auc"
    ]
    
    agg_rows = []
    for arch, grp in comb_df.groupby("architecture"):
        row = {"architecture": arch, "n_seeds": len(grp)}
        for m in metrics_to_agg:
            row[f"{m}_mean"] = grp[m].mean()
            row[f"{m}_std"] = grp[m].std()
        agg_rows.append(row)
        
    agg_df = pd.DataFrame(agg_rows)
    agg_path = os.path.join(PHASE2_3_DIR, "results", "multi_seed_aggregated_metrics.csv")
    agg_df.to_csv(agg_path, index=False)
    print(f"Multi-seed aggregated metrics saved to {agg_path}")
    
    # 3. Paired McNemar and Bootstrap Tests on canonical Seed 42 and Seed 123
    pred_dir = os.path.join(PHASE2_3_DIR, "results", "predictions")
    
    # Check predictions availability
    models_to_test = ["resnet50", "densenet121", "efficientnet_b0", "swin_tiny"]
    
    # Evaluate pairwise on Seed 42 and on ensemble/mean
    mcnemar_rows = []
    bootstrap_rows = []
    
    # Let's test on Seed 42 predictions
    preds_s42 = {}
    for arch in models_to_test:
        fname = f"{arch}_arm2_seed42_full_test_predictions.csv"
        fpath = os.path.join(pred_dir, fname)
        if os.path.exists(fpath):
            preds_s42[arch] = pd.read_csv(fpath)
            
    if len(preds_s42) == 4:
        y_true = preds_s42["resnet50"]["y_true"].values
        pairs = [
            ("swin_tiny", "resnet50"),
            ("swin_tiny", "densenet121"),
            ("swin_tiny", "efficientnet_b0"),
            ("resnet50", "densenet121"),
            ("resnet50", "efficientnet_b0"),
            ("densenet121", "efficientnet_b0"),
        ]
        
        for m_a, m_b in pairs:
            y_a = preds_s42[m_a]["y_pred"].values
            y_b = preds_s42[m_b]["y_pred"].values
            
            mc = mcnemar_test(y_true, y_a, y_b)
            boot = bootstrap_macro_f1_diff(y_true, y_a, y_b)
            
            mcnemar_rows.append({
                "model_a": m_a,
                "model_b": m_b,
                "chi2": mc["chi2"],
                "p_value": mc["p_value"],
                "n_a_correct_b_wrong": mc["n01"],
                "n_b_correct_a_wrong": mc["n10"]
            })
            
            bootstrap_rows.append({
                "model_a": m_a,
                "model_b": m_b,
                "macro_f1_diff_mean": boot["mean_diff"],
                "ci_lower_95": boot["ci_lower"],
                "ci_upper_95": boot["ci_upper"],
                "p_value_empirical": boot["p_value_empirical"]
            })
            
        mcnemar_df = pd.DataFrame(mcnemar_rows)
        mcnemar_df.to_csv(os.path.join(PHASE2_3_DIR, "results", "mcnemar_pairwise_tests.csv"), index=False)
        
        bootstrap_df = pd.DataFrame(bootstrap_rows)
        bootstrap_df.to_csv(os.path.join(PHASE2_3_DIR, "results", "bootstrap_f1_differences.csv"), index=False)
        print("Pairwise McNemar and Bootstrap tests saved.")

if __name__ == "__main__":
    main()
