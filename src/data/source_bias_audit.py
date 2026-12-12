import os
import pandas as pd
import numpy as np
from PIL import Image
import pydicom
import hashlib
from tqdm import tqdm

def get_file_hash(filepath):
    """Calculate MD5 hash of a file."""
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            buf = f.read(8192)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(8192)
        return hasher.hexdigest()
    except Exception:
        return None

def perform_source_bias_audit(metadata_path):
    print("--- 1. Class x Source Distribution ---")
    df = pd.read_csv(metadata_path)
    crosstab = pd.crosstab(df['source'], df['label'])
    print(crosstab)
    print("\n--- 2. Source-Level Information ---")
    for source in df['source'].unique():
        source_df = df[df['source'] == source]
        print(f"\nSource: {source}")
        print(f"  Total Images: {len(source_df)}")
        print(f"  Classes Represented: {dict(source_df['label'].value_counts())}")
        if 'patient_id' in source_df.columns:
            print(f"  Unique Patients: {source_df['patient_id'].nunique()}")
        print(f"  Split Distribution: {dict(source_df['split'].value_counts())}")

    print("\n--- 3. Image-Level Statistics (Sampling up to 1000 per source) ---")
    
    stats_records = []
    
    for source in df['source'].unique():
        source_df = df[df['source'] == source]
        sample_df = source_df.sample(n=min(1000, len(source_df)), random_state=42)
        
        widths = []
        heights = []
        aspect_ratios = []
        means = []
        stds = []
        sizes = []
        formats = []
        
        for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc=f"Analyzing {source}"):
            path = row['image_path']
            try:
                sizes.append(os.path.getsize(path))
                if path.lower().endswith('.dcm'):
                    formats.append('DICOM')
                    dcm = pydicom.dcmread(path)
                    pixels = dcm.pixel_array
                    if pixels.max() > 0:
                        pixels = (pixels / pixels.max() * 255.0).astype(np.float32)
                    else:
                        pixels = pixels.astype(np.float32)
                    h, w = pixels.shape[:2]
                else:
                    formats.append(os.path.splitext(path)[1].upper()[1:])
                    img = Image.open(path).convert('L')
                    w, h = img.size
                    pixels = np.array(img).astype(np.float32)
                
                widths.append(w)
                heights.append(h)
                aspect_ratios.append(w / h if h > 0 else 0)
                means.append(pixels.mean())
                stds.append(pixels.std())
            except Exception:
                pass
                
        if widths:
            print(f"\n{source} Image Statistics:")
            print(f"  Resolution (WxH): {np.mean(widths):.1f} x {np.mean(heights):.1f}")
            print(f"  Aspect Ratio: {np.mean(aspect_ratios):.3f}")
            print(f"  Mean Intensity (0-255): {np.mean(means):.1f} (std: {np.std(means):.1f})")
            print(f"  Pixel StdDev: {np.mean(stds):.1f}")
            print(f"  File Size: {np.mean(sizes) / 1024:.1f} KB")
            format_counts = pd.Series(formats).value_counts()
            print(f"  Formats: {dict(format_counts)}")

    print("\n--- 4. Cross-Split Duplicate Check (Exact File Match) ---")
    
    # We will sample 2000 images across the entire dataset to check for duplicates to save time,
    # or actually we can hash the entire dataset if we have time.
    # Given there are 30k images, hashing 30k images takes ~1 minute on a modern SSD. Let's try it.
    print("Hashing all files to find cross-split duplicates...")
    
    hashes = {}
    duplicates_found = 0
    cross_split_leakage = 0
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Hashing files"):
        h = get_file_hash(row['image_path'])
        if h:
            if h in hashes:
                duplicates_found += 1
                if hashes[h] != row['split']:
                    cross_split_leakage += 1
            else:
                hashes[h] = row['split']
                
    print(f"\nTotal Exact Duplicates Found: {duplicates_found}")
    print(f"Cross-Split Leaks (Train/Val/Test overlapping identical images): {cross_split_leakage}")
    if cross_split_leakage == 0:
        print("PASS: No exact identical image files leaked across splits.")
    else:
        print("FAIL: Found exact identical image files overlapping across splits!")


if __name__ == "__main__":
    meta_path = r"D:\ClinFusionAI\datasets\unified_metadata_split.csv"
    perform_source_bias_audit(meta_path)
