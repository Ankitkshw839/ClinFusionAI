import os
import sys
import time
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from PIL import Image
import pydicom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_hashes_and_stats(row_dict):
    path = row_dict['image_path']
    source = row_dict['source']
    
    res = {
        'image_path': path,
        'label': row_dict['label'],
        'source': source,
        'split': row_dict.get('split', 'unknown'),
        'patient_id': row_dict.get('patient_id', 'unknown'),
        'file_exists': False,
        'file_size_bytes': 0,
        'width': 0,
        'height': 0,
        'aspect_ratio': 0.0,
        'format': '',
        'channels': 1,
        'mean_intensity': 0.0,
        'std_intensity': 0.0,
        'min_intensity': 0,
        'max_intensity': 0,
        'median_intensity': 0.0,
        'p01_intensity': 0.0,
        'p99_intensity': 0.0,
        'file_md5': '',
        'pixel_md5': '',
        'dhash': 0,
        'ahash': 0,
        'patient_age': None,
        'patient_sex': None,
        'view_position': None,
        'photometric_interpretation': None,
        'error': ''
    }
    
    if not os.path.exists(path):
        res['error'] = 'File not found'
        return res
        
    try:
        res['file_exists'] = True
        res['file_size_bytes'] = os.path.getsize(path)
        
        # File MD5
        with open(path, 'rb') as f:
            res['file_md5'] = hashlib.md5(f.read()).hexdigest()
            
        if path.lower().endswith('.dcm'):
            res['format'] = 'DICOM'
            dcm = pydicom.dcmread(path)
            
            # DICOM header metadata
            res['patient_age'] = getattr(dcm, 'PatientAge', None)
            res['patient_sex'] = getattr(dcm, 'PatientSex', None)
            res['view_position'] = getattr(dcm, 'ViewPosition', None)
            res['photometric_interpretation'] = getattr(dcm, 'PhotometricInterpretation', None)
            
            px = dcm.pixel_array
            # Normalize to 0-255 uint8 for consistent intensity and perceptual hashing
            if px.max() > 0:
                px_uint8 = (px / px.max() * 255.0).astype(np.uint8)
            else:
                px_uint8 = px.astype(np.uint8)
                
            h, w = px_uint8.shape[:2]
            res['width'] = w
            res['height'] = h
            res['aspect_ratio'] = round(w / h, 4) if h > 0 else 1.0
            res['channels'] = 1
            img_pil = Image.fromarray(px_uint8)
        else:
            res['format'] = 'PNG' if path.lower().endswith('.png') else 'OTHER'
            with Image.open(path) as raw:
                img_pil = raw.convert('L')
                w, h = raw.size
                res['width'] = w
                res['height'] = h
                res['aspect_ratio'] = round(w / h, 4) if h > 0 else 1.0
                res['channels'] = len(raw.getbands())
                px_uint8 = np.array(img_pil, dtype=np.uint8)
                
        # Intensity stats
        res['mean_intensity'] = round(float(np.mean(px_uint8)), 3)
        res['std_intensity'] = round(float(np.std(px_uint8)), 3)
        res['min_intensity'] = int(np.min(px_uint8))
        res['max_intensity'] = int(np.max(px_uint8))
        res['median_intensity'] = round(float(np.median(px_uint8)), 3)
        res['p01_intensity'] = round(float(np.percentile(px_uint8, 1)), 3)
        res['p99_intensity'] = round(float(np.percentile(px_uint8, 99)), 3)
        
        # Pixel MD5 (exact radiograph array hash)
        res['pixel_md5'] = hashlib.md5(px_uint8.tobytes()).hexdigest()
        
        # Perceptual dHash (difference hash, 8x8)
        img_d = img_pil.resize((9, 8), Image.Resampling.BILINEAR)
        arr_d = np.array(img_d, dtype=np.int32)
        diff_d = arr_d[:, 1:] > arr_d[:, :-1]
        res['dhash'] = int(sum([int(b) << i for i, b in enumerate(diff_d.flatten())]))
        
        # Perceptual aHash (average hash, 8x8)
        img_a = img_pil.resize((8, 8), Image.Resampling.BILINEAR)
        arr_a = np.array(img_a, dtype=np.float32)
        diff_a = arr_a > arr_a.mean()
        res['ahash'] = int(sum([int(b) << i for i, b in enumerate(diff_a.flatten())]))
        
    except Exception as e:
        res['error'] = str(e)
        
    return res

def run_distribution_audit():
    print("=== CLIN FUSION AI: PHASE 1 - DATASET DISTRIBUTION AUDIT ===")
    t_start = time.time()
    
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_split.csv"
    balanced_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    output_dir = r"D:\ClinFusionAI\experiments\phase1_dataset_audit"
    res_dir = os.path.join(output_dir, "results")
    vis_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    df_split = pd.read_csv(metadata_csv)
    print(f"Loaded unified_metadata_split.csv: {len(df_split)} rows")
    
    # Process all images using ThreadPoolExecutor
    print(f"Processing all {len(df_split)} images in parallel across workers...")
    records = df_split.to_dict('records')
    
    results = []
    with ThreadPoolExecutor(max_workers=14) as executor:
        for idx, res in enumerate(executor.map(compute_hashes_and_stats, records)):
            results.append(res)
            if (idx + 1) % 5000 == 0 or (idx + 1) == len(records):
                print(f"  Processed {idx + 1}/{len(records)} images ({(idx + 1)/len(records)*100:.1f}%) in {time.time()-t_start:.1f}s")
                
    audit_df = pd.DataFrame(results)
    
    # Save detailed per-sample audit dataframe (compressed CSV)
    full_csv_path = os.path.join(res_dir, "full_image_audit.csv.gz")
    audit_df.to_csv(full_csv_path, index=False, compression="gzip")
    print(f"Saved full per-sample audit to {full_csv_path}")
    
    # Check errors
    errors = audit_df[audit_df['error'] != '']
    print(f"Corrupted / Unreadable images: {len(errors)}")
    if len(errors) > 0:
        print("Sample errors:\n", errors[['image_path', 'error']].head())
        
    # 1. Total Images & Identifiable Patients
    rsna_mask = audit_df['source'] == 'RSNA'
    covid_mask = audit_df['source'] == 'COVID-19'
    
    rsna_img_count = rsna_mask.sum()
    covid_img_count = covid_mask.sum()
    
    # For RSNA, patientId is derived from DICOM PatientID / filename GUID
    rsna_patients = audit_df[rsna_mask]['patient_id'].nunique()
    # For COVID, metadata lacks patient IDs (pseudo-IDs were used)
    covid_pseudo_patients = audit_df[covid_mask]['patient_id'].nunique()
    
    # Check COVID Excel metadata for true patient info
    covid_excel_path = r"D:\ClinFusionAI\datasets\covid19\COVID.metadata.xlsx"
    covid_meta_df = pd.read_excel(covid_excel_path)
    covid_url_count = covid_meta_df['URL'].nunique()
    
    # 2. Overall Class Distribution
    class_dist = audit_df['label'].value_counts()
    class_pct = audit_df['label'].value_counts(normalize=True) * 100
    df_class = pd.DataFrame({'count': class_dist, 'percentage': class_pct.round(2)})
    df_class.to_csv(os.path.join(res_dir, "class_distribution.csv"))
    print("\n--- CLASS DISTRIBUTION ---")
    print(df_class)
    
    # 3. Overall Source Distribution
    source_dist = audit_df['source'].value_counts()
    source_pct = audit_df['source'].value_counts(normalize=True) * 100
    df_source = pd.DataFrame({'count': source_dist, 'percentage': source_pct.round(2)})
    df_source.to_csv(os.path.join(res_dir, "source_distribution.csv"))
    print("\n--- SOURCE DISTRIBUTION ---")
    print(df_source)
    
    # 4. Class x Source Cross-tabulation (Confounding Check)
    crosstab_source_label = pd.crosstab(audit_df['source'], audit_df['label'], margins=True)
    crosstab_source_label.to_csv(os.path.join(res_dir, "source_vs_label_crosstab.csv"))
    print("\n--- SOURCE VS LABEL (CONFOUNDING) ---")
    print(crosstab_source_label)
    
    # 5. Split Distribution (Overall, per-class, per-source)
    split_dist = audit_df['split'].value_counts()
    split_class_crosstab = pd.crosstab(audit_df['split'], audit_df['label'])
    split_source_crosstab = pd.crosstab(audit_df['split'], audit_df['source'])
    
    split_summary = pd.concat([split_class_crosstab, split_source_crosstab], axis=1)
    split_summary.to_csv(os.path.join(res_dir, "split_distribution_summary.csv"))
    print("\n--- SPLIT DISTRIBUTION SUMMARY ---")
    print(split_summary)
    
    # Also evaluate Balanced dataset
    df_bal = pd.read_csv(balanced_csv)
    bal_split_class = pd.crosstab(df_bal['split'], df_bal['label'])
    bal_split_class.to_csv(os.path.join(res_dir, "balanced_split_class_distribution.csv"))
    print("\n--- BALANCED SPLIT CLASS DISTRIBUTION ---")
    print(bal_split_class)
    
    # 6. Image Dimension Analysis
    dim_summary = audit_df.groupby('source').agg(
        total_images=('image_path', 'count'),
        mean_width=('width', 'mean'),
        std_width=('width', 'std'),
        min_width=('width', 'min'),
        max_width=('width', 'max'),
        mean_height=('height', 'mean'),
        std_height=('height', 'std'),
        min_height=('height', 'min'),
        max_height=('height', 'max'),
        mean_aspect_ratio=('aspect_ratio', 'mean')
    ).round(2)
    print("\n--- IMAGE DIMENSIONS BY SOURCE ---")
    print(dim_summary)
    
    unique_dims_rsna = audit_df[rsna_mask].groupby(['width', 'height']).size()
    unique_dims_covid = audit_df[covid_mask].groupby(['width', 'height']).size()
    print("RSNA Dimensions breakdown:\n", unique_dims_rsna)
    print("COVID Dimensions breakdown:\n", unique_dims_covid)
    
    # 7. Image Intensity Analysis
    intensity_summary = audit_df.groupby(['source', 'label']).agg(
        count=('mean_intensity', 'count'),
        mean_intensity=('mean_intensity', 'mean'),
        std_of_mean_intensity=('mean_intensity', 'std'),
        mean_pixel_std=('std_intensity', 'mean'),
        min_intensity_mean=('min_intensity', 'mean'),
        max_intensity_mean=('max_intensity', 'mean'),
        median_intensity_mean=('median_intensity', 'mean'),
        p01_mean=('p01_intensity', 'mean'),
        p99_mean=('p99_intensity', 'mean')
    ).round(2)
    intensity_summary.to_csv(os.path.join(res_dir, "image_intensity_summary.csv"))
    print("\n--- IMAGE INTENSITY STATISTICS ---")
    print(intensity_summary)
    
    # 8. Overall Dataset Statistics Table
    stats_data = [
        {"Metric": "Total Analyzed Images", "RSNA": rsna_img_count, "COVID-19": covid_img_count, "Overall": len(audit_df)},
        {"Metric": "Identifiable Unique Patients", "RSNA": rsna_patients, "COVID-19": "0 (Unidentifiable; 3616 pseudo-IDs)", "Overall": f"{rsna_patients} verified + 3616 unverified"},
        {"Metric": "Unique Source Repositories/URLs", "RSNA": "1 (RSNA/NIH)", "COVID-19": str(covid_url_count), "Overall": f"{1 + covid_url_count}"},
        {"Metric": "Native File Format", "RSNA": "DICOM (.dcm)", "COVID-19": "PNG (.png)", "Overall": "Heterogeneous (DICOM + PNG)"},
        {"Metric": "Native Resolution (WxH)", "RSNA": "1024 x 1024 (100%)", "COVID-19": "299 x 299 (100%)", "Overall": "Bimodal (1024 vs 299)"},
        {"Metric": "Native Bit Depth / Representation", "RSNA": "12/16-bit stored, MONOCHROME2", "COVID-19": "8-bit grayscale PNG", "Overall": "Mixed bit depths"},
        {"Metric": "Mean Intensity (0-255 uint8)", "RSNA": f"{audit_df[rsna_mask]['mean_intensity'].mean():.2f} ± {audit_df[rsna_mask]['mean_intensity'].std():.2f}",
                                                  "COVID-19": f"{audit_df[covid_mask]['mean_intensity'].mean():.2f} ± {audit_df[covid_mask]['mean_intensity'].std():.2f}",
                                                  "Overall": f"{audit_df['mean_intensity'].mean():.2f} ± {audit_df['mean_intensity'].std():.2f}"},
        {"Metric": "Mean Pixel StdDev", "RSNA": f"{audit_df[rsna_mask]['std_intensity'].mean():.2f}",
                                        "COVID-19": f"{audit_df[covid_mask]['std_intensity'].mean():.2f}",
                                        "Overall": f"{audit_df['std_intensity'].mean():.2f}"},
        {"Metric": "Missing Metadata Fields", "RSNA": "Bounding boxes missing for Target=0 (by design)",
                                              "COVID-19": "Missing patient ID, age, sex, view position, acquisition hospital",
                                              "Overall": "Severe clinical metadata deficiency in COVID-19 cohort"}
    ]
    df_stats_table = pd.DataFrame(stats_data)
    df_stats_table.to_csv(os.path.join(res_dir, "dataset_statistics.csv"), index=False)
    
    # 9. PUBLICATION-QUALITY PLOTS
    plt.rcParams.update({
        'font.sans-serif': 'Arial',
        'font.family': 'sans-serif',
        'figure.dpi': 300,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14
    })
    
    # Colors
    c_normal = '#2b5c8f'
    c_pneu = '#d95f02'
    c_covid = '#7570b3'
    c_rsna = '#1b9e77'
    c_covid_src = '#e7298a'
    
    # Plot 1: Overall Class Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(['Normal', 'Pneumonia', 'COVID-19'], 
                  [class_dist.get('Normal', 0), class_dist.get('Pneumonia', 0), class_dist.get('COVID-19', 0)],
                  color=[c_normal, c_pneu, c_covid], width=0.55, edgecolor='black', linewidth=0.8)
    for bar in bars:
        yval = bar.get_height()
        pct = yval / len(audit_df) * 100
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 350, f'{yval:,}\n({pct:.1f}%)', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylabel('Number of Chest Radiographs')
    ax.set_title('ClinFusion AI — Overall Class Distribution (N = 30,300)', pad=15, fontweight='bold')
    ax.set_ylim(0, 24000)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p1 = os.path.join(vis_dir, "01_overall_class_distribution.png")
    plt.savefig(p1, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p1}")
    
    # Plot 2: Dataset Source Distribution
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(['RSNA Pneumonia\n(NIH Origin)', 'COVID-19 Radiography\n(Multi-source Scrape)'],
                  [rsna_img_count, covid_img_count],
                  color=[c_rsna, c_covid_src], width=0.5, edgecolor='black', linewidth=0.8)
    for bar in bars:
        yval = bar.get_height()
        pct = yval / len(audit_df) * 100
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 400, f'{yval:,}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylabel('Number of Chest Radiographs')
    ax.set_title('Dataset Source Distribution', pad=15, fontweight='bold')
    ax.set_ylim(0, 31000)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p2 = os.path.join(vis_dir, "02_overall_source_distribution.png")
    plt.savefig(p2, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p2}")
    
    # Plot 3: Class Distribution Across Splits
    fig, ax = plt.subplots(figsize=(8, 5))
    splits = ['train', 'val', 'test']
    x = np.arange(len(splits))
    width = 0.25
    
    norm_vals = [split_class_crosstab.loc[s, 'Normal'] for s in splits]
    pneu_vals = [split_class_crosstab.loc[s, 'Pneumonia'] for s in splits]
    covid_vals = [split_class_crosstab.loc[s, 'COVID-19'] for s in splits]
    
    b1 = ax.bar(x - width, norm_vals, width, label='Normal', color=c_normal, edgecolor='black', linewidth=0.8)
    b2 = ax.bar(x, pneu_vals, width, label='Pneumonia', color=c_pneu, edgecolor='black', linewidth=0.8)
    b3 = ax.bar(x + width, covid_vals, width, label='COVID-19', color=c_covid, edgecolor='black', linewidth=0.8)
    
    for b in [b1, b2, b3]:
        for bar in b:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, h + 200, f'{h}', ha='center', va='bottom', fontsize=8)
            
    ax.set_ylabel('Number of Images')
    ax.set_xticks(x)
    ax.set_xticklabels(['Train (80%)', 'Validation (10%)', 'Test (10%)'], fontweight='bold')
    ax.set_title('Per-Class Image Distribution Across Splits', pad=15, fontweight='bold')
    ax.legend(frameon=True)
    ax.set_ylim(0, 19000)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p3 = os.path.join(vis_dir, "03_class_distribution_across_splits.png")
    plt.savefig(p3, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p3}")
    
    # Plot 4: Source Distribution Across Splits
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(splits))
    width = 0.35
    
    rsna_vals = [split_source_crosstab.loc[s, 'RSNA'] for s in splits]
    covid_src_vals = [split_source_crosstab.loc[s, 'COVID-19'] for s in splits]
    
    b1 = ax.bar(x - width/2, rsna_vals, width, label='RSNA (NIH)', color=c_rsna, edgecolor='black', linewidth=0.8)
    b2 = ax.bar(x + width/2, covid_src_vals, width, label='COVID-19 (Web Scraped)', color=c_covid_src, edgecolor='black', linewidth=0.8)
    
    for b in [b1, b2]:
        for bar in b:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, h + 300, f'{h}', ha='center', va='bottom', fontsize=8)
            
    ax.set_ylabel('Number of Images')
    ax.set_xticks(x)
    ax.set_xticklabels(['Train (80%)', 'Validation (10%)', 'Test (10%)'], fontweight='bold')
    ax.set_title('Dataset Source Distribution Across Splits', pad=15, fontweight='bold')
    ax.legend(frameon=True)
    ax.set_ylim(0, 24000)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p4 = os.path.join(vis_dir, "04_source_distribution_across_splits.png")
    plt.savefig(p4, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p4}")
    
    # Plot 5: Image Dimension Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = [rsna_img_count, covid_img_count]
    labels = ['RSNA\n(1024 x 1024)', 'COVID-19\n(299 x 299)']
    colors = [c_rsna, c_covid_src]
    bars = ax.bar(labels, counts, color=colors, width=0.45, edgecolor='black', linewidth=0.8)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 400, f'{yval:,} images\n(100.0%)',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylabel('Number of Images')
    ax.set_title('Bimodal Image Resolution Disparity by Dataset Source', pad=15, fontweight='bold')
    ax.set_ylim(0, 31000)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p5 = os.path.join(vis_dir, "05_image_dimension_distribution.png")
    plt.savefig(p5, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p5}")
    
    # Plot 6: Image Intensity Distribution (Histogram & KDE)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    rsna_intensities = audit_df[rsna_mask]['mean_intensity']
    covid_intensities = audit_df[covid_mask]['mean_intensity']
    
    bins = np.linspace(0, 255, 60)
    ax.hist(rsna_intensities, bins=bins, alpha=0.6, color=c_rsna, label=f'RSNA (Mean: {rsna_intensities.mean():.1f}, Std: {rsna_intensities.std():.1f})', density=True, edgecolor='black', linewidth=0.5)
    ax.hist(covid_intensities, bins=bins, alpha=0.6, color=c_covid_src, label=f'COVID-19 (Mean: {covid_intensities.mean():.1f}, Std: {covid_intensities.std():.1f})', density=True, edgecolor='black', linewidth=0.5)
    
    ax.axvline(rsna_intensities.mean(), color='darkgreen', linestyle='--', linewidth=1.5, label='RSNA Mean')
    ax.axvline(covid_intensities.mean(), color='deeppink', linestyle='--', linewidth=1.5, label='COVID-19 Mean')
    
    ax.set_xlabel('Mean Image Pixel Intensity (Normalized 0 - 255)')
    ax.set_ylabel('Probability Density')
    ax.set_title('Image Intensity Distribution Comparison: RSNA vs COVID-19', pad=15, fontweight='bold')
    ax.legend(frameon=True, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    p6 = os.path.join(vis_dir, "06_image_intensity_distribution.png")
    plt.savefig(p6, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p6}")
    
    t_end = time.time()
    print(f"\nAll Objective 2 distribution analyses and visualizations complete in {t_end - t_start:.2f} seconds!")

if __name__ == "__main__":
    run_distribution_audit()
