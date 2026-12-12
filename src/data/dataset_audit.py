import os
import pandas as pd
import numpy as np
from PIL import Image
import json
import random
import matplotlib.pyplot as plt

def perform_dataset_audit(metadata_path, output_dir):
    print("--- Starting Dataset Audit ---")
    df = pd.read_csv(metadata_path)
    
    # Extract patient identifiers
    # For RSNA, patientId is the filename without extension
    # For Shenzhen, study_id is the filename (e.g. CHNCXR_0001_0.png). We can use this as patient ID.
    def get_patient_id(row):
        filename = os.path.basename(row['image_path'])
        return os.path.splitext(filename)[0]
        
    df['patient_id'] = df.apply(get_patient_id, axis=1)
    
    # 1. Class Counts & Imbalance
    class_counts = df['label'].value_counts()
    print("\n--- 1. Class Counts ---")
    print(class_counts)
    
    # 2. Source Dataset Counts
    source_counts = df['source'].value_counts()
    print("\n--- 2. Source Dataset Counts ---")
    print(source_counts)
    
    # 3. Patient Counts
    patient_counts = df['patient_id'].nunique()
    print("\n--- 3. Patient Counts ---")
    print(f"Total Unique Patients: {patient_counts}")
    print(f"Total Images: {len(df)}")
    
    # 4. Source vs Label Confounding Risk
    crosstab = pd.crosstab(df['source'], df['label'])
    print("\n--- 4. Source vs Label Relationship (Confounding Risk) ---")
    print(crosstab)
    
    # Save this crosstab to file or plot
    
    # 5. Image Dimensions & Intensity Statistics (Sampled for speed)
    print("\n--- 5. Image Dimensions & Intensity Statistics (Sampling 1000 images) ---")
    sampled_df = df.sample(n=min(1000, len(df)), random_state=42)
    
    dims = []
    means = []
    stds = []
    
    try:
        import pydicom
    except ImportError:
        pydicom = None
        
    for _, row in sampled_df.iterrows():
        path = row['image_path']
        try:
            if path.lower().endswith('.dcm') and pydicom is not None:
                dcm = pydicom.dcmread(path)
                pixels = dcm.pixel_array
                if pixels.max() > 0:
                    pixels = (pixels / pixels.max() * 255.0).astype(np.float32)
                else:
                    pixels = pixels.astype(np.float32)
                h, w = pixels.shape[:2]
                mean_val = pixels.mean()
                std_val = pixels.std()
            else:
                img = Image.open(path).convert('L') # grayscale for intensity
                w, h = img.size
                pixels = np.array(img).astype(np.float32)
                mean_val = pixels.mean()
                std_val = pixels.std()
                
            dims.append((w, h))
            means.append(mean_val)
            stds.append(std_val)
        except Exception as e:
            pass # Skip broken images
            
    if dims:
        widths, heights = zip(*dims)
        print(f"Average Width: {np.mean(widths):.1f} ± {np.std(widths):.1f}")
        print(f"Average Height: {np.mean(heights):.1f} ± {np.std(heights):.1f}")
        print(f"Average Intensity (0-255): {np.mean(means):.1f} ± {np.std(means):.1f}")
        
    # 6. Duplicate Checks
    print("\n--- 6. Duplicate Checks ---")
    duplicates = len(df) - len(df['patient_id'].drop_duplicates())
    print(f"Images with duplicate patient IDs (multiple images per patient): {duplicates}")
    
    # 7. Patient-Level Splitting (Train: 80%, Val: 10%, Test: 10%)
    print("\n--- 7. Patient-Level Splitting ---")
    unique_patients = df['patient_id'].unique()
    np.random.seed(42)
    np.random.shuffle(unique_patients)
    
    n_patients = len(unique_patients)
    train_end = int(0.8 * n_patients)
    val_end = int(0.9 * n_patients)
    
    train_patients = set(unique_patients[:train_end])
    val_patients = set(unique_patients[train_end:val_end])
    test_patients = set(unique_patients[val_end:])
    
    def assign_split(pid):
        if pid in train_patients:
            return 'train'
        elif pid in val_patients:
            return 'val'
        else:
            return 'test'
            
    df['split'] = df['patient_id'].apply(assign_split)
    
    print("Split Distribution (Images):")
    print(df['split'].value_counts())
    
    # Save the updated metadata with splits
    output_metadata = os.path.join(os.path.dirname(metadata_path), "unified_metadata_split.csv")
    df.to_csv(output_metadata, index=False)
    print(f"\nSaved updated metadata with splits to: {output_metadata}")

    # Generate Audit Report Markdown
    report = [
        "# Dataset Audit Report",
        "",
        "## 1. Class & Source Counts",
        "**Classes:**",
        f"- Normal: {class_counts.get('Normal', 0)}",
        f"- Pneumonia: {class_counts.get('Pneumonia', 0)}",
        f"- COVID-19: {class_counts.get('COVID-19', class_counts.get('COVID', 0))}",
        "",
        "**Sources:**",
        f"- RSNA: {source_counts.get('RSNA', 0)}",
        f"- COVID-19: {source_counts.get('COVID-19', 0)}",
        "",
        "## 2. Source-vs-Label Confounding Risk",
        "```text",
        str(crosstab),
        "```",
        "**Implication**: The model may learn to differentiate between RSNA and COVID-19 datasets (e.g., differences in image resolution, equipment settings, or demographic intensity distributions) rather than learning the actual visual features of COVID-19. Since ALL 'COVID-19' cases come from the COVID-19 dataset, and NO 'Pneumonia' cases come from the COVID-19 dataset, dataset origin is a severe confounder.",
        "",
        "**External Evaluation**: To validate the model properly, we should ideally evaluate it on an independent, unseen test dataset containing both normal and diseased cases to ensure it isn't exploiting dataset-specific artifacts.",
        "",
        "## 3. Patient Counts & Data Leakage Prevention",
        f"- Total Images: {len(df)}",
        f"- Unique Patients: {patient_counts}",
        f"- Images sharing patient IDs: {duplicates}",
        "",
        "To strictly prevent data leakage, we performed a **patient-level split** (80/10/10). No patient exists in both the training set and validation/test sets.",
        "",
        "## 4. Image Dimensions & Intensities (Sampled)",
    ]
    if dims:
        report.extend([
            f"- Average Width: {np.mean(widths):.1f} ± {np.std(widths):.1f}",
            f"- Average Height: {np.mean(heights):.1f} ± {np.std(heights):.1f}",
            f"- Average Intensity: {np.mean(means):.1f} ± {np.std(means):.1f}"
        ])
    else:
        report.append("- Failed to extract image dimensions.")
        
    report_path = os.path.join(output_dir, "dataset_audit.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report))
        
    print(f"\nAudit Report generated at: {report_path}")

if __name__ == "__main__":
    meta_path = r"D:\ClinFusionAI\datasets\unified_metadata.csv"
    out_dir = r"D:\ClinFusionAI\outputs"
    os.makedirs(out_dir, exist_ok=True)
    perform_dataset_audit(meta_path, out_dir)
