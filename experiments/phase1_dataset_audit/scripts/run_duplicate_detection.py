import os
import sys
import time
import json
import pandas as pd
import numpy as np

def popcount64_arr(arr):
    """Vectorized 64-bit popcount using parallel bit-twiddling (Hamming weight)."""
    arr = arr - ((arr >> 1) & 0x5555555555555555)
    arr = (arr & 0x3333333333333333) + ((arr >> 2) & 0x3333333333333333)
    arr = (arr + (arr >> 4)) & 0x0F0F0F0F0F0F0F0F
    return ((arr * 0x0101010101010101) >> 56).astype(np.uint8)

def run_duplicate_audit():
    print("=== CLIN FUSION AI: PHASE 1 - DUPLICATE & NEAR-DUPLICATE AUDIT ===")
    t_start = time.time()
    
    output_dir = r"D:\ClinFusionAI\experiments\phase1_dataset_audit"
    res_dir = os.path.join(output_dir, "results")
    dup_dir = os.path.join(output_dir, "duplicate_analysis")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(dup_dir, exist_ok=True)
    
    audit_csv = os.path.join(res_dir, "full_image_audit.csv.gz")
    if not os.path.exists(audit_csv):
        print(f"Error: {audit_csv} not found.")
        return
        
    print(f"Loading full image audit dataset from {audit_csv}...")
    df = pd.read_csv(audit_csv)
    n_total = len(df)
    print(f"Loaded {n_total} image records.")
    
    duplicate_records = []
    already_seen_pairs = set()
    
    # 1. Exact File Hash Duplicates (Byte-for-byte identical files)
    print("\n--- 1. Evaluating Exact File Hashes (MD5) ---")
    file_md5_groups = df.groupby('file_md5').indices
    exact_file_pairs = []
    for md5, indices in file_md5_groups.items():
        if len(indices) > 1:
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    idx1, idx2 = sorted([indices[i], indices[j]])
                    exact_file_pairs.append((idx1, idx2))
                    
    print(f"Found {len(exact_file_pairs)} exact file duplicate pairs.")
    for idx1, idx2 in exact_file_pairs:
        pair_key = (idx1, idx2)
        r1, r2 = df.iloc[idx1], df.iloc[idx2]
        is_leak = (r1['split'] != r2['split'])
        already_seen_pairs.add(pair_key)
        duplicate_records.append({
            'image1_path': r1['image_path'],
            'image2_path': r2['image_path'],
            'image1_name': os.path.basename(r1['image_path']),
            'image2_name': os.path.basename(r2['image_path']),
            'duplicate_type': 'exact_file_md5',
            'hamming_distance': 0,
            'similarity_pct': 100.0,
            'source1': r1['source'],
            'source2': r2['source'],
            'cross_dataset': (r1['source'] != r2['source']),
            'split1': r1['split'],
            'split2': r2['split'],
            'cross_split_leakage': is_leak,
            'patient_id1': r1['patient_id'],
            'patient_id2': r2['patient_id'],
            'same_patient_id': (r1['patient_id'] == r2['patient_id']),
            'label1': r1['label'],
            'label2': r2['label'],
            'label_mismatch': (r1['label'] != r2['label']),
            'recommendation': 'CRITICAL_REVIEW: Remove cross-split file leak' if is_leak else 'FLAG_DUPLICATE: Identical file'
        })
        
    # 2. Exact Pixel MD5 Duplicates
    print("\n--- 2. Evaluating Exact Pixel MD5 Duplicates ---")
    pixel_md5_groups = df.groupby('pixel_md5').indices
    exact_pixel_pairs = []
    for md5, indices in pixel_md5_groups.items():
        if len(indices) > 1:
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    idx1, idx2 = sorted([indices[i], indices[j]])
                    exact_pixel_pairs.append((idx1, idx2))
                    pair_key = (idx1, idx2)
                    if pair_key not in already_seen_pairs:
                        already_seen_pairs.add(pair_key)
                        r1, r2 = df.iloc[idx1], df.iloc[idx2]
                        is_leak = (r1['split'] != r2['split'])
                        duplicate_records.append({
                            'image1_path': r1['image_path'],
                            'image2_path': r2['image_path'],
                            'image1_name': os.path.basename(r1['image_path']),
                            'image2_name': os.path.basename(r2['image_path']),
                            'duplicate_type': 'exact_pixel_array',
                            'hamming_distance': 0,
                            'similarity_pct': 100.0,
                            'source1': r1['source'],
                            'source2': r2['source'],
                            'cross_dataset': (r1['source'] != r2['source']),
                            'split1': r1['split'],
                            'split2': r2['split'],
                            'cross_split_leakage': is_leak,
                            'patient_id1': r1['patient_id'],
                            'patient_id2': r2['patient_id'],
                            'same_patient_id': (r1['patient_id'] == r2['patient_id']),
                            'label1': r1['label'],
                            'label2': r2['label'],
                            'label_mismatch': (r1['label'] != r2['label']),
                            'recommendation': 'CRITICAL_REVIEW: Exact pixel cross-split leak' if is_leak else 'FLAG_DUPLICATE: Identical radiograph array'
                        })
                        
    print(f"Found {len(exact_pixel_pairs)} exact pixel duplicate pairs.")
    
    # 3. Exhaustive Vectorized Pairwise Perceptual Hash (dHash) Comparison
    # Threshold: Hamming distance <= 2 (Similarity >= 96.88%)
    print("\n--- 3. Running Vectorized Pairwise Perceptual Hash (dHash) Comparison (Hamming <= 2) ---")
    dhashes = df['dhash'].values.astype(np.uint64)
    chunk_size = 1000
    n_chunks = (n_total + chunk_size - 1) // chunk_size
    near_dup_count = 0
    
    t0_scan = time.time()
    for ci in range(n_chunks):
        start_i = ci * chunk_size
        end_i = min(start_i + chunk_size, n_total)
        chunk_hashes = dhashes[start_i:end_i]
        
        # Compare against remaining samples (to avoid duplicate symmetric pairs)
        comp_hashes = dhashes[start_i:]
        diff = chunk_hashes[:, None] ^ comp_hashes[None, :]
        dist = popcount64_arr(diff)
        
        # Filter matches <= 2 (exclude diagonal i == j)
        matches = np.argwhere(dist <= 2)
        for row_idx, col_idx in matches:
            idx1 = start_i + row_idx
            idx2 = start_i + col_idx
            if idx1 < idx2:
                d = int(dist[row_idx, col_idx])
                pair_key = (idx1, idx2)
                near_dup_count += 1
                if pair_key not in already_seen_pairs:
                    already_seen_pairs.add(pair_key)
                    r1, r2 = df.iloc[idx1], df.iloc[idx2]
                    sim_pct = round((64.0 - d) / 64.0 * 100.0, 2)
                    is_leak = (r1['split'] != r2['split'])
                    dup_type = 'perceptual_exact' if d == 0 else f'near_duplicate_hamming_{d}'
                    rec = 'MANUAL_INSPECTION_URGENT: Near-duplicate across splits' if is_leak else 'MANUAL_INSPECTION: Near-duplicate images'
                    duplicate_records.append({
                        'image1_path': r1['image_path'],
                        'image2_path': r2['image_path'],
                        'image1_name': os.path.basename(r1['image_path']),
                        'image2_name': os.path.basename(r2['image_path']),
                        'duplicate_type': dup_type,
                        'hamming_distance': d,
                        'similarity_pct': sim_pct,
                        'source1': r1['source'],
                        'source2': r2['source'],
                        'cross_dataset': (r1['source'] != r2['source']),
                        'split1': r1['split'],
                        'split2': r2['split'],
                        'cross_split_leakage': is_leak,
                        'patient_id1': r1['patient_id'],
                        'patient_id2': r2['patient_id'],
                        'same_patient_id': (r1['patient_id'] == r2['patient_id']),
                        'label1': r1['label'],
                        'label2': r2['label'],
                        'label_mismatch': (r1['label'] != r2['label']),
                        'recommendation': rec
                    })
                    
        if (ci + 1) % 10 == 0 or (ci + 1) == n_chunks:
            print(f"  Scanned chunk {ci + 1}/{n_chunks} ({(ci + 1)/n_chunks*100:.1f}%) in {time.time()-t0_scan:.1f}s")
            
    print(f"Finished exhaustive scan: {near_dup_count} perceptual near-matches (Hamming <= 2) detected.")
    
    dup_df = pd.DataFrame(duplicate_records)
    
    # Save duplicate detection report CSV
    report_csv_path1 = os.path.join(res_dir, "duplicate_detection_report.csv")
    report_csv_path2 = os.path.join(dup_dir, "duplicate_detection_report.csv")
    dup_df.to_csv(report_csv_path1, index=False)
    dup_df.to_csv(report_csv_path2, index=False)
    print(f"\nSaved duplicate report ({len(dup_df)} total pairs) to:")
    print(f"  {report_csv_path1}")
    print(f"  {report_csv_path2}")
    
    summary = {
        'total_images_analyzed': n_total,
        'exact_file_duplicate_pairs': len(exact_file_pairs),
        'exact_pixel_duplicate_pairs': len(exact_pixel_pairs),
        'perceptual_matches_hamming_le_2': near_dup_count,
        'total_flagged_unique_pairs': len(dup_df),
        'cross_split_leakage_pairs': int(dup_df['cross_split_leakage'].sum()) if len(dup_df) > 0 else 0,
        'cross_dataset_pairs': int(dup_df['cross_dataset'].sum()) if len(dup_df) > 0 else 0,
        'label_mismatch_pairs': int(dup_df['label_mismatch'].sum()) if len(dup_df) > 0 else 0
    }
    
    summary_path = os.path.join(dup_dir, "duplicate_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("\n--- DUPLICATE AUDIT SUMMARY ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")
        
    # Generate Review Report Markdown
    md_lines = [
        "# Duplicate and Near-Duplicate Image Review Report",
        "",
        "## 1. Executive Summary",
        f"- **Total Images Analyzed:** {n_total:,}",
        f"- **Exact File MD5 Duplicates:** {summary['exact_file_duplicate_pairs']}",
        f"- **Exact Pixel Array Duplicates:** {summary['exact_pixel_duplicate_pairs']}",
        f"- **Perceptual Matches (Hamming Distance ≤ 2):** {summary['perceptual_matches_hamming_le_2']}",
        f"- **Total Unique Flagged Pairs:** {len(dup_df)}",
        f"- **Cross-Split Leakage Pairs:** {summary['cross_split_leakage_pairs']}",
        f"- **Cross-Dataset Overlap Pairs (RSNA vs COVID-19):** {summary['cross_dataset_pairs']}",
        f"- **Conflicting Label Pairs:** {summary['label_mismatch_pairs']}",
        "",
        "## 2. Integrity Assessment",
    ]
    
    if summary['cross_split_leakage_pairs'] > 0:
        md_lines.append(f"> [!WARNING] **Cross-Split Near-Duplicates Detected**: {summary['cross_split_leakage_pairs']} image pair(s) exhibit near-identical visual fingerprints (Hamming distance ≤ 2) across train, validation, and test splits. In a medical imaging context, these represent either multi-exposure radiographs from the same patient or repeated web-scraped images with minor compression differences.")
    else:
        md_lines.append("> [!NOTE] **No Exact Cross-Split Duplicates**: Cryptographic and perceptual checks detected no cross-split duplicate pairs under the tested Hamming threshold.")
        
    if summary['cross_dataset_pairs'] > 0:
        md_lines.append(f"> [!IMPORTANT] **Cross-Dataset Collision**: {summary['cross_dataset_pairs']} image pair(s) appear across RSNA and COVID-19 datasets.")
    else:
        md_lines.append("> [!NOTE] **No Direct Cross-Dataset Collisions**: No identical images were found shared between RSNA and COVID-19 repositories.")
        
    md_lines.extend([
        "",
        "## 3. Recommended Manual Review Protocol",
        "1. **Never automatically delete images based solely on similarity hashes**: In chest radiography, different patients with standard PA projections of normal lung anatomy can exhibit naturally high structural similarity without being the same patient.",
        "2. **Priority 1 (Cross-Split Leaks)**: Any pair where `cross_split_leakage == True` must be visually inspected. If verified as identical or multi-frame series from the same patient, the instance in the test/validation set must be pruned.",
        "3. **Priority 2 (Conflicting Labels)**: Any pair where `label_mismatch == True` (e.g. one labeled Normal, other Pneumonia) requires radiological ground truth adjudication.",
        "4. **Priority 3 (Perceptual Exact Matches Hamming = 0)**: Inspect images with identical dHash to detect re-scanned or re-compressed uploads in the COVID-19 cohort.",
        "",
        "Detailed pair-by-pair data has been persisted to `results/duplicate_detection_report.csv`."
    ])
    
    rev_path = os.path.join(dup_dir, "duplicate_review_report.md")
    with open(rev_path, 'w') as f:
        f.write("\n".join(md_lines))
    print(f"Saved review report to {rev_path}")
    print(f"Audit completed in {time.time()-t_start:.2f}s")

if __name__ == "__main__":
    run_duplicate_audit()
