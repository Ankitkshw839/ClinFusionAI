import os
import sys
import json
import hashlib
import glob
import pandas as pd
import numpy as np

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")

def compute_sha256(filepath):
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            sha.update(chunk)
    return sha.hexdigest()

def main():
    print("=== Auditing Phase 2.2 Artifacts ===")
    
    # 1. Inspect checkpoints
    ckpt_base = os.path.join(PHASE2_2_DIR, "checkpoints")
    ckpt_records = []
    
    # 12 expected experiments:
    # E01 - E06: efficientnet_b0
    # E07 - E12: swin_tiny
    expected_experiments = [
        {"exp_code": "E01", "arch": "efficientnet_b0", "arm": "arm2", "seed": 42},
        {"exp_code": "E02", "arch": "efficientnet_b0", "arm": "arm2", "seed": 123},
        {"exp_code": "E03", "arch": "efficientnet_b0", "arm": "arm2", "seed": 456},
        {"exp_code": "E04", "arch": "efficientnet_b0", "arm": "arm4", "seed": 42},
        {"exp_code": "E05", "arch": "efficientnet_b0", "arm": "arm4", "seed": 123},
        {"exp_code": "E06", "arch": "efficientnet_b0", "arm": "arm4", "seed": 456},
        {"exp_code": "E07", "arch": "swin_tiny", "arm": "arm2", "seed": 42},
        {"exp_code": "E08", "arch": "swin_tiny", "arm": "arm2", "seed": 123},
        {"exp_code": "E09", "arch": "swin_tiny", "arm": "arm2", "seed": 456},
        {"exp_code": "E10", "arch": "swin_tiny", "arm": "arm4", "seed": 42},
        {"exp_code": "E11", "arch": "swin_tiny", "arm": "arm4", "seed": 123},
        {"exp_code": "E12", "arch": "swin_tiny", "arm": "arm4", "seed": 456},
    ]
    
    hist_dir = os.path.join(PHASE2_2_DIR, "results", "training_history")
    
    audit_rows = []
    
    for exp in expected_experiments:
        code = exp["exp_code"]
        arch = exp["arch"]
        arm = exp["arm"]
        seed = exp["seed"]
        
        ckpt_folder = os.path.join(ckpt_base, arch, f"{arm}_seed{seed}")
        best_pt = os.path.join(ckpt_folder, "best_model.pt")
        final_pt = os.path.join(ckpt_folder, "final_model.pt")
        
        best_exists = os.path.exists(best_pt)
        best_size = os.path.getsize(best_pt) if best_exists else 0
        best_hash = compute_sha256(best_pt) if best_exists else "MISSING"
        
        final_exists = os.path.exists(final_pt)
        final_size = os.path.getsize(final_pt) if final_exists else 0
        final_hash = compute_sha256(final_pt) if final_exists else "MISSING"
        
        # History JSON
        hist_file = os.path.join(hist_dir, f"{arch}_{arm}_seed{seed}_history.json")
        hist_exists = os.path.exists(hist_file)
        epoch_count = 0
        best_val_f1_hist = None
        best_val_epoch = None
        
        if hist_exists:
            with open(hist_file, 'r') as f:
                hdata = json.load(f)
                if isinstance(hdata, dict):
                    epoch_count = len(hdata.get("history", []))
                    best_val_epoch = hdata.get("best_val_epoch")
                    best_val_f1_hist = hdata.get("best_val_f1")
                elif isinstance(hdata, list):
                    epoch_count = len(hdata)
                    for ep in hdata:
                        v_f1 = ep.get("val_macro_f1") or ep.get("val_f1_macro", 0)
                        if best_val_f1_hist is None or v_f1 > best_val_f1_hist:
                            best_val_f1_hist = v_f1
                            best_val_epoch = ep.get("epoch")
        
        audit_rows.append({
            "exp_code": code,
            "architecture": arch,
            "preprocessing_arm": arm,
            "seed": seed,
            "best_model_exists": best_exists,
            "best_model_bytes": best_size,
            "best_model_sha256": best_hash,
            "final_model_exists": final_exists,
            "final_model_bytes": final_size,
            "final_model_sha256": final_hash,
            "history_exists": hist_exists,
            "history_epochs": epoch_count,
            "best_val_macro_f1_history": best_val_f1_hist,
            "best_val_epoch": best_val_epoch
        })
        
    audit_df = pd.DataFrame(audit_rows)
    audit_csv = os.path.join(OUT_DIR, "results", "phase2_2_audit_table.csv")
    audit_df.to_csv(audit_csv, index=False)
    print(f"Audit table saved to {audit_csv}")
    
    # Read experiment_results.csv from Phase 2.2
    exp_res_path = os.path.join(PHASE2_2_DIR, "results", "experiment_results.csv")
    if os.path.exists(exp_res_path):
        res_df = pd.read_csv(exp_res_path)
        print("\nPhase 2.2 experiment_results.csv summary:")
        cols = ["experiment_code", "architecture", "preprocessing_arm", "seed", "best_val_f1_macro", "sub_test_macro_f1", "full_test_macro_f1"]
        print(res_df[cols].to_string(index=False))
        
        # Merge audit_df with res_df
        merged = pd.merge(audit_df, res_df[["experiment_code", "best_val_f1_macro", "sub_test_macro_f1", "full_test_macro_f1"]], left_on="exp_code", right_on="experiment_code", how="left")
        merged.to_csv(audit_csv, index=False)
        print(f"Updated audit table saved to {audit_csv}")
        
    return audit_df

if __name__ == "__main__":
    main()
