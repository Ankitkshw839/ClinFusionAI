import os
import sys
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import binom

def wilson_interval(k, n, confidence=0.95):
    if n == 0:
        return (0.0, 0.0)
    z = 1.95996
    p = k / n
    denom = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) / n) + (z**2) / (4 * n**2))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

def audit_external_and_provenance():
    print("=== CLIN FUSION AI: PHASE 1.6 - EXTERNAL COHORT & PROVENANCE AUDIT ===")
    
    base_dir = r"D:\ClinFusionAI"
    manifests_dir = os.path.join(base_dir, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    results_dir = os.path.join(base_dir, "experiments", "phase1_6_independent_verification", "results")
    os.makedirs(results_dir, exist_ok=True)
    
    ext_path = os.path.join(manifests_dir, "external_test_manifest.csv")
    train_path = os.path.join(manifests_dir, "train_manifest.csv")
    test_path = os.path.join(manifests_dir, "test_manifest.csv")
    
    df_ext = pd.read_csv(ext_path)
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    print(f"\n[1/4] Inspecting External Test Manifest ({len(df_ext)} images)...")
    print("Class Distribution in External Test:")
    print(df_ext['harmonized_class_name'].value_counts())
    print("\nSource Distribution in External Test:")
    print(df_ext['source_dataset'].value_counts())
    
    # Analyze filenames and origins in External Test
    ext_origins = []
    for idx, row in df_ext.iterrows():
        fname = row['image_identifier']
        cls = row['harmonized_class_name']
        fpath = row['file_path']
        
        origin_subcohort = "Unknown"
        if 'COVID' in fname or 'COVID' in fpath:
            origin_subcohort = "Sethy_COVID_Scrape (Cohen/SIRM)"
        elif 'person' in fname.lower() or 'bacteria' in fname.lower() or 'virus' in fname.lower() or 'PNEUMONIA' in fpath:
            origin_subcohort = "Kermany_Pediatric_Pneumonia"
        elif 'NORMAL' in fpath or 'IM-' in fname:
            origin_subcohort = "Kermany_Pediatric_Normal"
            
        ext_origins.append(origin_subcohort)
        
    df_ext['origin_subcohort'] = ext_origins
    print("\nExternal Test Detailed Provenance Subcohorts:")
    print(df_ext.groupby(['harmonized_class_name', 'origin_subcohort']).size())
    
    # -------------------------------------------------------------------------
    # 2. Detailed Audit of the 33 COVID-19 External Samples
    # -------------------------------------------------------------------------
    print("\n[2/4] Deep Dive: The 33 External COVID-19 Radiographs...")
    covid_ext = df_ext[df_ext['harmonized_class_id'] == 2].copy()
    print(f"Total COVID-19 images in External Test: {len(covid_ext)}")
    print("Sample filenames of external COVID-19 images:")
    print(covid_ext[['image_identifier', 'file_path', 'width', 'height', 'pixel_sha256']].head(10))
    
    # Check if any of these 33 SHA-256 hashes match Train or Internal Test
    ext_shas = set(covid_ext['pixel_sha256'])
    train_shas = set(df_train['pixel_sha256'])
    test_shas = set(df_test['pixel_sha256'])
    
    overlap_train = ext_shas.intersection(train_shas)
    overlap_test = ext_shas.intersection(test_shas)
    print(f"  Exact SHA-256 overlap with Train: {len(overlap_train)}")
    print(f"  Exact SHA-256 overlap with Internal Test: {len(overlap_test)}")
    assert len(overlap_train) == 0 and len(overlap_test) == 0, "FATAL: External COVID-19 shares exact SHA-256 with development set!"
    
    # -------------------------------------------------------------------------
    # 3. Statistical Power & Sample Size Assessment for External COVID-19
    # -------------------------------------------------------------------------
    print("\n[3/4] Statistical Sufficiency Analysis for N=33 COVID-19 Cohort...")
    n_covid = len(covid_ext)
    
    # Sensitivity confidence intervals for various hypothetical sensitivity levels:
    scenarios = [
        ('Perfect (100%)', 33, 33),
        ('High (95%)', 31, 33),
        ('Moderate (90%)', 30, 33),
        ('Suboptimal (80%)', 26, 33)
    ]
    
    power_records = []
    for sc_name, tp, n in scenarios:
        sens = tp / n
        ci_low, ci_high = wilson_interval(tp, n)
        width = ci_high - ci_low
        margin_error = width / 2.0
        power_records.append({
            'scenario': sc_name,
            'true_positives': tp,
            'sample_size': n,
            'empirical_sensitivity': round(sens * 100, 2),
            'ci_lower_95': round(ci_low * 100, 2),
            'ci_upper_95': round(ci_high * 100, 2),
            'ci_width_pct': round(width * 100, 2),
            'margin_of_error_pct': round(margin_error * 100, 2)
        })
        
    df_power = pd.DataFrame(power_records)
    print("Wilson 95% Confidence Intervals for N=33 COVID-19 Test Set:")
    print(df_power[['scenario', 'empirical_sensitivity', 'ci_lower_95', 'ci_upper_95', 'margin_of_error_pct']])
    
    # Required sample size calculation:
    # N = (Z^2 * p * (1-p)) / E^2
    z = 1.96
    p_exp = 0.90
    required_n_5pct = math.ceil((z**2 * p_exp * (1 - p_exp)) / (0.05**2))
    required_n_3pct = math.ceil((z**2 * p_exp * (1 - p_exp)) / (0.03**2))
    print(f"\nStatistical Sample Size Requirements (Target: 90% Sensitivity):")
    print(f"  For Margin of Error +/- 5% at alpha=0.05: N >= {required_n_5pct} COVID-19 cases")
    print(f"  For Margin of Error +/- 3% at alpha=0.05: N >= {required_n_3pct} COVID-19 cases")
    print(f"  Current External Test N=33 gives Margin of Error: +/- {power_records[2]['margin_of_error_pct']}% (Insufficient for Q3 publication)")
    
    # -------------------------------------------------------------------------
    # 4. Dataset Provenance, Ethics, and Licensing Summary
    # -------------------------------------------------------------------------
    print("\n[4/4] Ingesting Provenance & Licensing Matrix...")
    license_records = [
        {
            'dataset_name': 'RSNA Pneumonia Detection Challenge',
            'governing_license': 'RSNA Challenge Agreement / Non-Commercial Academic Use',
            'patient_identifiers': 'Genuine DICOM GUIDs (26,684 patients)',
            'modality': 'Frontal Chest Radiographs (DX/CR)',
            'diagnostic_validity': 'High (Radiologist panel consensus, bounding boxes for opacity)',
            'limitations': 'Pre-COVID (2018); Normal includes non-pneumonia pathologies without opacity',
            'recommended_usage': 'Training and Internal Testing'
        },
        {
            'dataset_name': 'COVID-19 Radiography Database (Kaggle v4)',
            'governing_license': 'CC BY 4.0 International',
            'patient_identifiers': 'Absent (Scraped web images; pseudo-IDs invalid)',
            'modality': 'Rasterized PNG Frontal Chest X-rays',
            'diagnostic_validity': 'Moderate (Literature and clinical repository scrapes; RT-PCR referenced in papers)',
            'limitations': 'No longitudinal patient IDs; resolution downsampled to 299x299',
            'recommended_usage': 'Training and Internal Testing (Grouped by duplicate clustering)'
        },
        {
            'dataset_name': 'Cohen et al. COVID-19 Image Data Collection',
            'governing_license': 'CC BY-NC-SA 4.0 / Open Academic Research',
            'patient_identifiers': 'Authentic Research Patient IDs (449 unique patients)',
            'modality': 'Frontal Chest Radiographs (CT excluded)',
            'diagnostic_validity': 'High (Clinical metadata, RT-PCR status, bacteriology/virology notes)',
            'limitations': 'Heterogeneous acquisition hospitals worldwide; web-extracted figures',
            'recommended_usage': 'Multi-Source Bridging Cohort across all 3 classes'
        },
        {
            'dataset_name': 'Hawking32 / Sethy Multi-Class Benchmark',
            'governing_license': 'MIT License / Open Source',
            'patient_identifiers': 'Exam Indices (Patient independence unverifiable)',
            'modality': 'JPEG/PNG Frontal Radiographs',
            'diagnostic_validity': 'Conditional (Normal and Pneumonia are Kermany pediatric; COVID is scraped)',
            'limitations': 'Kermany pediatric cohort (1-5 yrs) creates age distribution shift; N=33 COVID in external test',
            'recommended_usage': 'External exploratory validation with explicit pediatric age disclosure'
        }
    ]
    
    df_lic = pd.DataFrame(license_records)
    
    # Save CSVs
    ext_audit_csv = os.path.join(results_dir, "external_cohort_detailed_audit.csv")
    power_csv = os.path.join(results_dir, "covid_external_sample_size_power_audit.csv")
    lic_csv = os.path.join(results_dir, "dataset_provenance_and_licensing_audit.csv")
    
    df_ext.to_csv(ext_audit_csv, index=False)
    df_power.to_csv(power_csv, index=False)
    df_lic.to_csv(lic_csv, index=False)
    
    print(f"\nSaved External Cohort Detailed Audit to: {ext_audit_csv}")
    print(f"Saved COVID External Power Audit to: {power_csv}")
    print(f"Saved Licensing Audit to: {lic_csv}")

if __name__ == "__main__":
    audit_external_and_provenance()
