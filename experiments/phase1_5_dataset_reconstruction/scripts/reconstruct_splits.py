import os
import sys
import time
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def run_split_reconstruction():
    print("=== CLIN FUSION AI: PHASE 1.5 - MULTI-SOURCE SPLIT RECONSTRUCTION ===")
    t0 = time.time()
    
    base_dir = r"D:\ClinFusionAI"
    p15_dir = os.path.join(base_dir, "experiments", "phase1_5_dataset_reconstruction")
    results_dir = os.path.join(p15_dir, "results")
    manifests_dir = os.path.join(p15_dir, "manifests")
    reports_dir = os.path.join(p15_dir, "reports")
    os.makedirs(manifests_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    grouped_manifest_path = os.path.join(results_dir, "deduplicated_grouped_manifest.csv.gz")
    if not os.path.exists(grouped_manifest_path):
        print(f"Error: Grouped manifest not found at {grouped_manifest_path}. Run run_deduplication_and_grouping.py first.")
        return
        
    print(f"Loading grouped manifest from {grouped_manifest_path}...")
    df = pd.read_csv(grouped_manifest_path, compression='gzip')
    print(f"Total cohort size: {len(df)} images across {df['leakage_group_id'].nunique()} independent groups.")
    
    # -------------------------------------------------------------------------
    # 1. External Test Cohort Designation
    # -------------------------------------------------------------------------
    # In Phase 1.5, we establish a pristine, un-leaked external benchmark.
    # Hawking32 / Sethy benchmark images or a clean multi-source holdout.
    # To prevent contamination:
    # Any image belonging to Hawking32 test set or designated external set:
    hawking_mask = df['source_dataset'] == 'Hawking32/Sethy'
    hawking_groups = df[hawking_mask]['leakage_group_id'].unique()
    
    # Check if any Hawking groups overlap with RSNA or COVID-19 Radiography
    overlap_groups = df[df['leakage_group_id'].isin(hawking_groups)].groupby('leakage_group_id')['source_dataset'].nunique()
    multi_source_hawking = overlap_groups[overlap_groups > 1].index.tolist()
    print(f"Hawking32 groups overlapping with other sources (scraped duplicates): {len(multi_source_hawking)}")
    
    # External test set should strictly be un-contaminated Hawking32 images (no duplicate with internal train)
    external_mask = hawking_mask & (~df['leakage_group_id'].isin(multi_source_hawking))
    df_external = df[external_mask].copy().reset_index(drop=True)
    df_internal = df[~external_mask].copy().reset_index(drop=True)
    
    print(f"\nCohort Partitioning:")
    print(f"  Internal Development Pool: {len(df_internal)} images across {df_internal['leakage_group_id'].nunique()} groups")
    print(f"  External Validation Cohort: {len(df_external)} images across {df_external['leakage_group_id'].nunique()} groups")
    
    # -------------------------------------------------------------------------
    # 2. Group-Aware Stratified Splitting for Internal Development Pool
    # -------------------------------------------------------------------------
    # Target: 70% Train, 15% Val, 15% Test
    # Grouped strictly by `leakage_group_id` so NO patient or duplicate ever crosses splits!
    print("\nExecuting Group-Aware Stratified Splitting (70% Train / 15% Val / 15% Test)...")
    
    # Represent each group by its primary class for stratified folding
    group_info = df_internal.groupby('leakage_group_id').agg({
        'harmonized_class_id': lambda x: x.mode()[0],
        'image_identifier': 'count'
    }).reset_index()
    
    # StratifiedGroupKFold with k=20 (each fold ~5%)
    # Train = 14 folds (70%), Val = 3 folds (15%), Test = 3 folds (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    
    groups = df_internal['leakage_group_id'].values
    y = df_internal['harmonized_class_id'].values
    
    fold_assignments = np.zeros(len(df_internal), dtype=int)
    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(df_internal, y, groups)):
        fold_assignments[test_idx] = fold_idx
        
    df_internal['fold'] = fold_assignments
    
    # Assign splits:
    # Folds 0-13 -> Train (14 folds = 70%)
    # Folds 14-16 -> Val (3 folds = 15%)
    # Folds 17-19 -> Test (3 folds = 15%)
    split_col = np.empty(len(df_internal), dtype=object)
    split_col[df_internal['fold'] < 14] = 'train'
    split_col[(df_internal['fold'] >= 14) & (df_internal['fold'] < 17)] = 'val'
    split_col[df_internal['fold'] >= 17] = 'test'
    df_internal['split'] = split_col
    
    df_train = df_internal[df_internal['split'] == 'train'].copy().reset_index(drop=True)
    df_val = df_internal[df_internal['split'] == 'val'].copy().reset_index(drop=True)
    df_test = df_internal[df_internal['split'] == 'test'].copy().reset_index(drop=True)
    
    # -------------------------------------------------------------------------
    # 3. Verification of Zero Patient and Duplicate Leakage
    # -------------------------------------------------------------------------
    print("\n--- RIGOROUS LEAKAGE VERIFICATION ---")
    train_groups = set(df_train['leakage_group_id'].unique())
    val_groups = set(df_val['leakage_group_id'].unique())
    test_groups = set(df_test['leakage_group_id'].unique())
    ext_groups = set(df_external['leakage_group_id'].unique())
    
    leakage_train_val = len(train_groups.intersection(val_groups))
    leakage_train_test = len(train_groups.intersection(test_groups))
    leakage_val_test = len(val_groups.intersection(test_groups))
    leakage_train_ext = len(train_groups.intersection(ext_groups))
    leakage_test_ext = len(test_groups.intersection(ext_groups))
    
    print(f"Group Leakage (Train vs Val): {leakage_train_val} groups")
    print(f"Group Leakage (Train vs Test): {leakage_train_test} groups")
    print(f"Group Leakage (Val vs Test): {leakage_val_test} groups")
    print(f"Group Leakage (Train vs External): {leakage_train_ext} groups")
    print(f"Group Leakage (Test vs External): {leakage_test_ext} groups")
    
    assert leakage_train_val == 0, "FATAL: Group leakage detected between Train and Val!"
    assert leakage_train_test == 0, "FATAL: Group leakage detected between Train and Test!"
    assert leakage_val_test == 0, "FATAL: Group leakage detected between Val and Test!"
    assert leakage_train_ext == 0, "FATAL: Group leakage detected between Train and External!"
    
    print("VERDICT: ZERO LEAKAGE VERIFIED across all splits!")
    
    # -------------------------------------------------------------------------
    # 4. Save Manifests and Reports
    # -------------------------------------------------------------------------
    manifest_cols = [
        'image_identifier', 'file_path', 'source_dataset', 'patient_id', 
        'leakage_group_id', 'harmonized_class_id', 'harmonized_class_name',
        'width', 'height', 'pixel_mean', 'pixel_std', 'pixel_sha256'
    ]
    
    train_csv = os.path.join(manifests_dir, "train_manifest.csv")
    val_csv = os.path.join(manifests_dir, "val_manifest.csv")
    test_csv = os.path.join(manifests_dir, "test_manifest.csv")
    ext_csv = os.path.join(manifests_dir, "external_test_manifest.csv")
    
    df_train[manifest_cols].to_csv(train_csv, index=False)
    df_val[manifest_cols].to_csv(val_csv, index=False)
    df_test[manifest_cols].to_csv(test_csv, index=False)
    df_external[manifest_cols].to_csv(ext_csv, index=False)
    
    # Split summary table
    summary_records = []
    for split_name, sub_df in [('Train', df_train), ('Validation', df_val), ('Internal Test', df_test), ('External Test', df_external)]:
        c_dist = sub_df['harmonized_class_name'].value_counts().to_dict()
        s_dist = sub_df['source_dataset'].value_counts().to_dict()
        summary_records.append({
            'Split': split_name,
            'Total Images': len(sub_df),
            'Unique Groups': sub_df['leakage_group_id'].nunique(),
            'Normal (0)': c_dist.get('Normal', 0),
            'Non-COVID Pneumonia (1)': c_dist.get('Non-COVID Pneumonia', 0),
            'COVID-19 (2)': c_dist.get('COVID-19', 0),
            'Sources': ", ".join([f"{k}: {v}" for k, v in s_dist.items()])
        })
    df_summary = pd.DataFrame(summary_records)
    summary_csv = os.path.join(results_dir, "reconstructed_split_summary.csv")
    df_summary.to_csv(summary_csv, index=False)
    
    print("\n--- RECONSTRUCTED SPLIT SUMMARY ---")
    print(df_summary[['Split', 'Total Images', 'Unique Groups', 'Normal (0)', 'Non-COVID Pneumonia (1)', 'COVID-19 (2)']])
    
    # Format df_summary as markdown table
    summary_md_lines = ["| Split | Total Images | Unique Groups | Normal (0) | Non-COVID Pneumonia (1) | COVID-19 (2) | Sources |",
                        "|---|---|---|---|---|---|---|"]
    for _, r in df_summary.iterrows():
        summary_md_lines.append(f"| {r['Split']} | {r['Total Images']:,} | {r['Unique Groups']:,} | {r['Normal (0)']:,} | {r['Non-COVID Pneumonia (1)']:,} | {r['COVID-19 (2)']:,} | {r['Sources']} |")
    summary_md_table = "\n".join(summary_md_lines)

    # Save Split Validation Report
    report_path = os.path.join(reports_dir, "split_validation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"""# ClinFusion AI — Phase 1.5: Reconstructed Split Validation Report

## 1. Split Construction Protocol
Splitting was executed using group-aware stratified partitioning (`StratifiedGroupKFold`) based on unique `leakage_group_id`. Every duplicate pair, near-duplicate pair, and longitudinal patient study is strictly quarantined within a single split.

## 2. Reconstructed Split Summary

{summary_md_table}

## 3. Leakage Verification Results
- **Train vs Validation Group Overlap:** {leakage_train_val} (PASSED)
- **Train vs Internal Test Group Overlap:** {leakage_train_test} (PASSED)
- **Validation vs Internal Test Group Overlap:** {leakage_val_test} (PASSED)
- **Train vs External Test Group Overlap:** {leakage_train_ext} (PASSED)

Cross-split patient leakage: **0.00%**
Cross-split duplicate leakage: **0.00%**

Manifests generated:
- `file:///{train_csv.replace(os.sep, '/')}`
- `file:///{val_csv.replace(os.sep, '/')}`
- `file:///{test_csv.replace(os.sep, '/')}`
- `file:///{ext_csv.replace(os.sep, '/')}`
""")
    print(f"\nSaved Split Validation Report to: {report_path}")
    print(f"Split reconstruction completed in {time.time()-t0:.2f} seconds.")

if __name__ == "__main__":
    run_split_reconstruction()
