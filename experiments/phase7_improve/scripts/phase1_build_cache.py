"""
Phase 1 Helper: Precompute and cache Arm 2 (letterbox-padded, bicubic 224x224 uint8 grayscale)
images to disk as memory-mapped .npy arrays for fast multi-seed training and evaluation.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
PHASE6_DIR = os.path.join(BASE_DIR, "experiments", "phase6_fix")
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
CACHE_DIR = os.path.join(OUT_DIR, "cache", "arm2_224")
os.makedirs(CACHE_DIR, exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.pipelines import letterbox_pad_to_square
from clinfusion.data.dataset import load_xray_image


def process_one(path: str) -> np.ndarray:
    try:
        img = load_xray_image(path)
        padded, _ = letterbox_pad_to_square(img, fill_color=0)
        resized = padded.resize((224, 224), Image.Resampling.BICUBIC)
        return np.asarray(resized, dtype=np.uint8)
    except Exception:
        return np.zeros((224, 224), dtype=np.uint8)


def cache_split(name: str, csv_path: str, path_col: str, lbl_col: str):
    npy_path = os.path.join(CACHE_DIR, f"{name}_imgs.npy")
    lbl_path = os.path.join(CACHE_DIR, f"{name}_labels.npy")
    if os.path.exists(npy_path) and os.path.exists(lbl_path):
        arr = np.load(npy_path, mmap_mode="r")
        print(f"  {name}: already cached {arr.shape}")
        return

    df = pd.read_csv(csv_path)
    paths = df[path_col].tolist()
    labels = df[lbl_col].astype(np.int64).values
    print(f"  Caching {name} ({len(paths)} images)...")

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(process_one, paths))

    arr = np.stack(imgs, axis=0).astype(np.uint8)
    np.save(npy_path, arr)
    np.save(lbl_path, labels)
    print(f"  Saved {npy_path} ({arr.nbytes / 1e6:.1f} MB)")


def main():
    print("=== Caching Arm 2 (224x224 uint8) Images to Disk ===")
    splits = [
        ("train_clean", os.path.join(PHASE5_DIR, "manifests", "train_manifest_clean.csv"), "file_path", "harmonized_class_id"),
        ("val_clean", os.path.join(PHASE5_DIR, "manifests", "val_manifest_clean.csv"), "file_path", "harmonized_class_id"),
        ("internal_test", os.path.join(MANIFEST_DIR, "test_manifest.csv"), "file_path", "harmonized_class_id"),
        ("legacy_ext_full", os.path.join(MANIFEST_DIR, "external_test_manifest.csv"), "file_path", "harmonized_class_id"),
        ("legacy_ext_dedup_clean", os.path.join(PHASE6_DIR, "manifests", "legacy_external_dedup_vs_clean_train.csv"), "file_path", "harmonized_class_id"),
        ("adult_ext_full", os.path.join(PHASE5_DIR, "manifests", "adult_external_manifest.csv"), "path", "label"),
        ("adult_ext_dedup", os.path.join(PHASE6_DIR, "manifests", "adult_external_dedup.csv"), "path", "label"),
    ]
    for name, csv_path, pcol, lcol in splits:
        cache_split(name, csv_path, pcol, lcol)
    print("Done caching all splits.")


if __name__ == "__main__":
    main()
