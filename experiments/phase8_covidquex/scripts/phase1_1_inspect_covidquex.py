"""
Phase 1.1: Inspect COVID-QU-Ex folder layout, split x class counts, image sizes,
filename-inferred sources, lateral views, and BIMCV subject-ID cross-split overlaps.
"""

import os
import re
import json
from collections import Counter
import pandas as pd
from PIL import Image

BASE_DIR = r"D:\ClinFusionAI"
CQX_ROOT = os.path.join(BASE_DIR, "datasets", "covid_qu_ex", "Lung Segmentation Data", "Lung Segmentation Data")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
os.makedirs(os.path.join(OUT_DIR, "metrics"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "manifests"), exist_ok=True)

CLASS_MAP = {"Normal": 0, "Non-COVID": 1, "COVID-19": 2}
LABEL_NAMES = {0: "Normal", 1: "Non-COVID Pneumonia", 2: "COVID-19"}


def infer_source_and_subject(filename: str):
    fn_low = filename.lower()
    if fn_low.startswith("sub-s"):
        m = re.match(r"(sub-s\d+)", fn_low)
        subj = m.group(1) if m else filename
        is_lat = ("_vp-ll_" in fn_low) or ("_vp-lateral_" in fn_low)
        return "BIMCV_COVID19", subj, is_lat
    if "cohen" in fn_low:
        return "Cohen", filename, False
    if "sirm" in fn_low:
        return "SIRM", filename, False
    if "rsna" in fn_low:
        return "RSNA", filename, False
    if "padchest" in fn_low:
        return "PadChest", filename, False
    return "unknown", filename, False


def main():
    rows = []
    size_counts = Counter()
    lat_count = 0

    for sp in ["Train", "Val", "Test"]:
        for cls_folder, lbl_id in CLASS_MAP.items():
            img_dir = os.path.join(CQX_ROOT, sp, cls_folder, "images")
            msk_dir = os.path.join(CQX_ROOT, sp, cls_folder, "lung masks")
            files = sorted(os.listdir(img_dir))
            for idx, fn in enumerate(files):
                ip = os.path.join(img_dir, fn)
                mp = os.path.join(msk_dir, fn)
                has_mask = os.path.exists(mp)
                src, subj, is_lat = infer_source_and_subject(fn)
                if is_lat:
                    lat_count += 1
                # Sample image sizes on first 200 per split/class (plus check all if fast)
                if idx < 200:
                    with Image.open(ip) as im:
                        size_counts[im.size] += 1
                rows.append({
                    "path": ip,
                    "mask_path": mp if has_mask else "",
                    "filename": fn,
                    "label": lbl_id,
                    "label_name": LABEL_NAMES[lbl_id],
                    "cqx_folder": cls_folder,
                    "source": src,
                    "subject_id": subj,
                    "is_lateral_tag": is_lat,
                    "original_split": sp,
                })

    df = pd.DataFrame(rows)
    print(f"Total COVID-QU-Ex LungSeg images: {len(df)}")
    print(f"Missing lung masks: {(df['mask_path'] == '').sum()}")
    print(f"Sampled image sizes (first 200 per split/class): {dict(size_counts)}")
    print(f"BIMCV lateral-view tagged images (_vp-ll_/_vp-lateral_): {lat_count}")

    print("\n--- Split x Class Counts ---")
    ct_sc = pd.crosstab(df["original_split"], df["label_name"])
    print(ct_sc)

    print("\n--- Class x Inferred Source Counts ---")
    ct_cs = pd.crosstab(df["label_name"], df["source"])
    print(ct_cs)

    # Check BIMCV subject overlap across splits
    bimcv = df[df["source"] == "BIMCV_COVID19"]
    tr_subj = set(bimcv[bimcv["original_split"] == "Train"]["subject_id"])
    va_subj = set(bimcv[bimcv["original_split"] == "Val"]["subject_id"])
    te_subj = set(bimcv[bimcv["original_split"] == "Test"]["subject_id"])
    print(f"\nBIMCV unique subjects: Train={len(tr_subj)}, Val={len(va_subj)}, Test={len(te_subj)}")
    print(f"BIMCV subject overlap: Train&Val={len(tr_subj & va_subj)}, Train&Test={len(tr_subj & te_subj)}, Val&Test={len(va_subj & te_subj)}")

    df.to_csv(os.path.join(OUT_DIR, "manifests", "covidquex_raw_index.csv"), index=False)
    ct_sc.to_csv(os.path.join(OUT_DIR, "metrics", "phase1_1_split_x_class_raw.csv"))
    ct_cs.to_csv(os.path.join(OUT_DIR, "metrics", "phase1_1_class_x_source_raw.csv"))

    info = {
        "total_images": len(df),
        "missing_masks": int((df["mask_path"] == "").sum()),
        "sampled_sizes": {f"{k[0]}x{k[1]}": v for k, v in size_counts.items()},
        "lateral_tagged_bimcv": lat_count,
        "bimcv_subjects": {"train": len(tr_subj), "val": len(va_subj), "test": len(te_subj)},
        "bimcv_cross_split_subject_overlap": {
            "train_val": len(tr_subj & va_subj),
            "train_test": len(tr_subj & te_subj),
            "val_test": len(va_subj & te_subj),
        },
    }
    with open(os.path.join(OUT_DIR, "metrics", "phase1_1_inspection.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
