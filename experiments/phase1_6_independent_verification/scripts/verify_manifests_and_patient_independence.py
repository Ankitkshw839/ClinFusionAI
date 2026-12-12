import os
import sys
import json
import pandas as pd
import numpy as np

def audit_manifests_and_patients():
    print("=== CLIN FUSION AI: PHASE 1.6 - AUDIT OF MANIFESTS & PATIENT INDEPENDENCE ===")
    
    base_dir = r"D:\ClinFusionAI"
    p15_manifest_dir = os.path.join(base_dir, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    p16_results_dir = os.path.join(base_dir, "experiments", "phase1_6_independent_verification", "results")
    os.makedirs(p16_results_dir, exist_ok=True)
    
    splits = {
        'train': os.path.join(p15_manifest_dir, "train_manifest.csv"),
        'val': os.path.join(p15_manifest_dir, "val_manifest.csv"),
        'test': os.path.join(p15_manifest_dir, "test_manifest.csv"),
        'external_test': os.path.join(p15_manifest_dir, "external_test_manifest.csv")
    }
    
    dfs = {}
    missing_files = []
    
    print("\n[1/5] Loading and Verifying Physical Existence of Manifest Images...")
    for split_name, path in splits.items():
        if not os.path.exists(path):
            print(f"FATAL: Manifest {path} does not exist!")
            return
        df = pd.read_csv(path)
        df['split'] = split_name
        dfs[split_name] = df
        print(f"  Loaded {split_name}: {len(df)} rows, columns={list(df.columns)}")
        
        # Verify physical file existence
        for idx, row in df.iterrows():
            fpath = row['file_path']
            if not os.path.exists(fpath):
                missing_files.append({'split': split_name, 'file_path': fpath, 'identifier': row['image_identifier']})
                
    print(f"Physical existence check: {len(missing_files)} missing files out of {sum(len(d) for d in dfs.values())} total records.")
    
    df_all = pd.concat(dfs.values(), ignore_index=True)
    print(f"\nTotal combined cohort size: {len(df_all)} records.")
    
    # -------------------------------------------------------------------------
    # 2. Manifest Reconciliation & Distribution Audit
    # -------------------------------------------------------------------------
    print("\n[2/5] Reconciling Manifest Totals with Phase 1.5 Reported Statistics...")
    summary_table = []
    for split_name, df in dfs.items():
        c_counts = df['harmonized_class_name'].value_counts().to_dict()
        s_counts = df['source_dataset'].value_counts().to_dict()
        
        # Check authentic patient IDs (non-null, non-empty, non-Kaggle)
        rsna_patients = df[df['source_dataset'] == 'RSNA']['patient_id'].nunique()
        cohen_patients = df[df['source_dataset'] == 'Cohen et al.']['patient_id'].nunique()
        kaggle_count = len(df[df['source_dataset'] == 'COVID-19 Radiography'])
        hawking_count = len(df[df['source_dataset'] == 'Hawking32/Sethy'])
        
        summary_table.append({
            'split': split_name,
            'total_images': len(df),
            'unique_groups': df['leakage_group_id'].nunique(),
            'unique_identifiers': df['image_identifier'].nunique(),
            'normal_0': c_counts.get('Normal', 0),
            'pneumonia_1': c_counts.get('Non-COVID Pneumonia', 0),
            'covid19_2': c_counts.get('COVID-19', 0),
            'rsna_patients': rsna_patients,
            'cohen_patients': cohen_patients,
            'kaggle_unverifiable_patients': kaggle_count,
            'hawking_exam_indices': hawking_count,
            'sources_breakdown': s_counts
        })
        
    df_reconcile = pd.DataFrame(summary_table)
    reconcile_csv = os.path.join(p16_results_dir, "manifest_reconciliation_audit.csv")
    df_reconcile.to_csv(reconcile_csv, index=False)
    print(df_reconcile[['split', 'total_images', 'unique_groups', 'normal_0', 'pneumonia_1', 'covid19_2']])
    
    # -------------------------------------------------------------------------
    # 3. Patient ID Taxonomy & Independence Analysis
    # -------------------------------------------------------------------------
    print("\n[3/5] Inspecting Patient Identifier Provenance across Datasets...")
    provenance_audit = []
    for src in df_all['source_dataset'].unique():
        sub = df_all[df_all['source_dataset'] == src]
        pids = sub['patient_id'].dropna().astype(str).tolist()
        non_null_pids = [p for p in pids if p != 'None' and p != '' and p != 'nan']
        
        id_type = "UNKNOWN"
        verifiable = False
        notes = ""
        
        if src == 'RSNA':
            id_type = "AUTHENTIC_DICOM_GUID"
            verifiable = True
            notes = "Native DICOM PatientID tag (e.g., 0004cfab-14fd-4e49-80ba-63a80b6bddd6), 1:1 image-to-patient"
        elif src == 'Cohen et al.':
            id_type = "AUTHENTIC_CLINICAL_RESEARCH_ID"
            verifiable = True
            notes = "Direct from clinical metadata.csv patientid, longitudinal studies grouped by Cohen_<id>"
        elif src == 'COVID-19 Radiography':
            id_type = "UNVERIFIABLE_ABSENT"
            verifiable = False
            notes = "Patient identity absent in release. Filename numbers (COVID-1) are scrape indices, not verified patients"
        elif src == 'Hawking32/Sethy':
            id_type = "EXAM_INDEX"
            verifiable = False
            notes = "Aggregated scrape folder indices; authentic patient independence unverifiable across source papers"
            
        provenance_audit.append({
            'source_dataset': src,
            'total_images': len(sub),
            'non_null_patient_entries': len(non_null_pids),
            'unique_patient_strings': len(set(non_null_pids)),
            'identifier_type': id_type,
            'patient_independence_verifiable': verifiable,
            'clinical_notes': notes
        })
        
    df_prov = pd.DataFrame(provenance_audit)
    prov_csv = os.path.join(p16_results_dir, "patient_identifier_provenance_audit.csv")
    df_prov.to_csv(prov_csv, index=False)
    print(df_prov[['source_dataset', 'total_images', 'unique_patient_strings', 'identifier_type', 'patient_independence_verifiable']])
    
    # -------------------------------------------------------------------------
    # 4. Rigorous Cross-Split Patient & Group Leakage Verification
    # -------------------------------------------------------------------------
    print("\n[4/5] Computing Cross-Split Overlap & Leakage Metrics...")
    split_names = list(splits.keys())
    leakage_matrix = []
    
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            d1, d2 = dfs[s1], dfs[s2]
            
            # 1. Image identifier overlap
            overlap_img = set(d1['image_identifier']).intersection(set(d2['image_identifier']))
            
            # 2. File path overlap
            overlap_path = set(d1['file_path']).intersection(set(d2['file_path']))
            
            # 3. Leakage group ID overlap
            overlap_grp = set(d1['leakage_group_id']).intersection(set(d2['leakage_group_id']))
            
            # 4. Verified authentic patient ID overlap (RSNA & Cohen only)
            auth_p1 = set(d1[d1['source_dataset'].isin(['RSNA', 'Cohen et al.'])]['patient_id'].dropna())
            auth_p2 = set(d2[d2['source_dataset'].isin(['RSNA', 'Cohen et al.'])]['patient_id'].dropna())
            overlap_auth_patients = auth_p1.intersection(auth_p2)
            
            leakage_matrix.append({
                'split_1': s1,
                'split_2': s2,
                'image_identifier_overlap': len(overlap_img),
                'file_path_overlap': len(overlap_path),
                'leakage_group_overlap': len(overlap_grp),
                'verified_patient_overlap': len(overlap_auth_patients),
                'status': 'PASSED' if (len(overlap_img) == 0 and len(overlap_path) == 0 and len(overlap_grp) == 0 and len(overlap_auth_patients) == 0) else 'FAILED'
            })
            
    df_leak = pd.DataFrame(leakage_matrix)
    leak_csv = os.path.join(p16_results_dir, "cross_split_leakage_audit.csv")
    df_leak.to_csv(leak_csv, index=False)
    print(df_leak[['split_1', 'split_2', 'leakage_group_overlap', 'verified_patient_overlap', 'status']])
    
    # -------------------------------------------------------------------------
    # 5. Cluster Composition & Group Heterogeneity Inspection
    # -------------------------------------------------------------------------
    print("\n[5/5] Auditing Leakage Group Cluster Internal Composition...")
    group_stats = []
    grouped = df_all.groupby('leakage_group_id')
    
    multi_image_groups = 0
    multi_source_groups = 0
    multi_class_groups = 0
    multi_patient_groups = 0
    
    suspicious_clusters = []
    
    for gid, grp in grouped:
        n_imgs = len(grp)
        n_srcs = grp['source_dataset'].nunique()
        n_cls = grp['harmonized_class_id'].nunique()
        
        # Authentic patients in cluster
        auth_pids = grp[grp['source_dataset'].isin(['RSNA', 'Cohen et al.'])]['patient_id'].dropna().unique()
        n_auth_pids = len(auth_pids)
        
        if n_imgs > 1:
            multi_image_groups += 1
        if n_srcs > 1:
            multi_source_groups += 1
        if n_cls > 1:
            multi_class_groups += 1
            suspicious_clusters.append({
                'leakage_group_id': gid,
                'num_images': n_imgs,
                'sources': list(grp['source_dataset'].unique()),
                'classes': list(grp['harmonized_class_name'].unique()),
                'images': list(grp['image_identifier']),
                'split': grp['split'].iloc[0]
            })
        if n_auth_pids > 1:
            multi_patient_groups += 1
            
    print(f"  Total Groups: {len(grouped)}")
    print(f"  Multi-image clusters: {multi_image_groups}")
    print(f"  Multi-source clusters (cross-dataset duplicate bridging): {multi_source_groups}")
    print(f"  Multi-class clusters (conflicting labels between duplicates): {multi_class_groups}")
    print(f"  Clusters containing multiple authentic patient IDs: {multi_patient_groups}")
    
    cluster_audit_json = os.path.join(p16_results_dir, "cluster_heterogeneity_audit.json")
    with open(cluster_audit_json, 'w') as f:
        json.dump({
            'total_groups': len(grouped),
            'multi_image_groups': multi_image_groups,
            'multi_source_groups': multi_source_groups,
            'multi_class_groups': multi_class_groups,
            'multi_patient_groups': multi_patient_groups,
            'conflicting_label_clusters': suspicious_clusters
        }, f, indent=2)
        
    print(f"\nSaved Manifest Reconciliation Audit: {reconcile_csv}")
    print(f"Saved Patient Identifier Provenance Audit: {prov_csv}")
    print(f"Saved Cross-Split Leakage Audit: {leak_csv}")
    print(f"Saved Cluster Heterogeneity Audit: {cluster_audit_json}")

if __name__ == "__main__":
    audit_manifests_and_patients()
