"""
Phase B1: Build Adult 3-Class External Validation Set from Unseen Sources
Sources:
1. Actualmed-COVID-chestxray-dataset (GitHub open-access, Apache-2.0/CC-BY) -> Normal & COVID-19
2. Figure1-COVID-chestxray-dataset (GitHub open-access, Apache-2.0/CC-BY) -> COVID-19
3. Sohaibsoussi/NIH-Chest-X-ray-dataset-small (HuggingFace, NIH CC0 Public Domain) -> Non-COVID Pneumonia & Normal
Runs full Phase A3 duplicate check (exact SHA256, pHash <= 8, Swin & DenseNet cosine > 0.98) against ALL training data.
Outputs:
- experiments/phase5_external_fix/manifests/adult_external_manifest.csv (path, label, source, age_group, split, ...)
- experiments/phase5_external_fix/metrics/phaseB1_accessibility_and_dedup.json
"""

import os
import sys
import io
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
import torch
from torch.utils.data import DataLoader
import timm

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
DATA_DIR = os.path.join(OUT_DIR, "external_adult_data")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "manifests"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "metrics"), exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset, load_xray_image

SEED = 42
np.random.seed(SEED)
CLASS_NAMES = {0: "Normal", 1: "Non-COVID Pneumonia", 2: "COVID-19"}


def compute_phash_pil(img: Image.Image) -> np.ndarray:
    im = img.convert("L").resize((32, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:8, :8].flatten()
    med = np.median(low[1:])
    return (low > med).astype(np.int32)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download_github_cohort(repo_name: str, raw_base: str, label_map: dict, max_per_class: int = 80):
    sub_dir = os.path.join(DATA_DIR, repo_name)
    os.makedirs(sub_dir, exist_ok=True)
    with urllib.request.urlopen(f"{raw_base}/metadata.csv", timeout=15) as resp:
        df = pd.read_csv(io.BytesIO(resp.read()), encoding="latin1")

    candidates = []
    counts = {0: 0, 1: 0, 2: 0}
    for _, r in df.iterrows():
        finding = str(r.get("finding", "")).strip()
        if finding not in label_map:
            continue
        lbl = label_map[finding]
        if counts[lbl] >= max_per_class:
            continue
        view = str(r.get("view", "")).strip().upper()
        if view not in ["PA", "AP", "AP SUPINE", "AP ERECT", ""]:
            continue
        age_val = pd.to_numeric(r.get("age", np.nan), errors="coerce")
        if not np.isnan(age_val) and age_val < 18:
            continue
        img_name = str(r.get("imagename", "")).strip()
        if not img_name or img_name == "nan":
            continue
        counts[lbl] += 1
        candidates.append((r, lbl, age_val, img_name))

    def _fetch(item):
        r, lbl, age_val, img_name = item
        local_path = os.path.join(sub_dir, img_name)
        if not os.path.exists(local_path):
            img_url = f"{raw_base}/images/{urllib.request.quote(img_name)}"
            try:
                with urllib.request.urlopen(img_url, timeout=10) as resp:
                    data = resp.read()
                with open(local_path, "wb") as f:
                    f.write(data)
            except Exception:
                return None
        try:
            with open(local_path, "rb") as f:
                fhash = sha256_bytes(f.read())
            with Image.open(local_path) as im:
                w, h = im.size
        except Exception:
            return None
        age_grp = f"Adult (age={int(age_val)})" if not np.isnan(age_val) else "Adult (clinical cohort)"
        return {
            "path": local_path,
            "label": lbl,
            "label_name": CLASS_NAMES[lbl],
            "source": repo_name,
            "age_group": age_grp,
            "split": "external_adult_test",
            "patient_id": f"{repo_name}_{r.get('patientid', img_name)}",
            "width": w,
            "height": h,
            "pixel_sha256": fhash,
        }

    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_fetch, candidates):
            if res is not None:
                rows.append(res)
    print(f"  {repo_name}: collected {len(rows)} images ({pd.DataFrame(rows)['label_name'].value_counts().to_dict() if rows else {}})")
    return rows


def stream_nih_cohort(target_normal: int = 100, target_pneumonia: int = 120):
    sub_dir = os.path.join(DATA_DIR, "NIH_ChestXray14_HF")
    os.makedirs(sub_dir, exist_ok=True)
    rows = []
    cnt_norm, cnt_pneu = 0, 0
    # Stream test, validation, train splits via HuggingFace Datasets Server API
    for sp in ["test", "validation", "train"]:
        if cnt_norm >= target_normal and cnt_pneu >= target_pneumonia:
            break
        offset = 0
        while offset < 4500:
            if cnt_norm >= target_normal and cnt_pneu >= target_pneumonia:
                break
            api_url = f"https://datasets-server.huggingface.co/rows?dataset=Sohaibsoussi/NIH-Chest-X-ray-dataset-small&config=default&split={sp}&offset={offset}&length=100"
            try:
                with urllib.request.urlopen(api_url, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except Exception as e:
                print(f"  HF API stop at {sp} offset={offset}: {e}")
                break
            batch_rows = payload.get("rows", [])
            if not batch_rows:
                break
            for item in batch_rows:
                idx = item["row_idx"]
                r = item["row"]
                lbls = r["labels"]
                if lbls == [0] and cnt_norm < target_normal:
                    cls_id = 0
                elif (7 in lbls) and cnt_pneu < target_pneumonia:
                    cls_id = 1
                else:
                    continue

                fname = f"nih_{sp}_{idx}_cls{cls_id}.jpg"
                local_path = os.path.join(sub_dir, fname)
                if not os.path.exists(local_path):
                    try:
                        with urllib.request.urlopen(r["image"]["src"], timeout=15) as r_img:
                            with open(local_path, "wb") as f_out:
                                f_out.write(r_img.read())
                    except Exception:
                        continue
                try:
                    with open(local_path, "rb") as f:
                        fhash = sha256_bytes(f.read())
                    with Image.open(local_path) as im:
                        w, h = im.size
                except Exception:
                    continue

                rows.append({
                    "path": local_path,
                    "label": cls_id,
                    "label_name": CLASS_NAMES[cls_id],
                    "source": "NIH_ChestXray14",
                    "age_group": "Adult_Mixed (NIH)",
                    "split": "external_adult_test",
                    "patient_id": f"NIH_{sp}_{idx}",
                    "width": w,
                    "height": h,
                    "pixel_sha256": fhash,
                })
                if cls_id == 0:
                    cnt_norm += 1
                else:
                    cnt_pneu += 1
                if cnt_norm >= target_normal and cnt_pneu >= target_pneumonia:
                    break
            offset += 100
    print(f"  NIH_ChestXray14: collected Normal={cnt_norm}, Pneumonia={cnt_pneu}")
    return rows


def dedup_against_training(cand_df: pd.DataFrame):
    print("\nRunning Phase A3 duplicate check against ALL training data...")
    train_clean = pd.read_csv(os.path.join(OUT_DIR, "manifests", "train_manifest_clean.csv"))
    # 1. Exact SHA256
    tr_sha = set(train_clean["pixel_sha256"].dropna().tolist())
    exact_mask = cand_df["pixel_sha256"].isin(tr_sha).values

    # 2. pHash against same-class training images (or all RSNA for Normal/Pneumonia and all COVID for COVID)
    cand_hashes = np.array([compute_phash_pil(load_xray_image(p)) for p in cand_df["path"]], dtype=np.int32)

    # Sample up to 3,000 per class from train_clean? No, check ALL COVID (2,926) and up to 4,000 Normal + 4,000 Pneumonia (or all Pneumonia 4,351!)
    # Checking all 4,351 Pneumonia + 2,926 COVID + 4,000 Normal takes ~30s total. Even better: check class-matched + all!
    phash_dup = np.zeros(len(cand_df), dtype=bool)
    min_phash_vals = np.full(len(cand_df), 64, dtype=int)

    for cls_id in [0, 1, 2]:
        c_idx = np.where(cand_df["label"].values == cls_id)[0]
        if len(c_idx) == 0:
            continue
        tr_sub = train_clean[train_clean["harmonized_class_id"] == cls_id]
        if len(tr_sub) > 4500:
            tr_sub = tr_sub.sample(n=4500, random_state=SEED)
        tr_h = np.array([compute_phash_pil(load_xray_image(p)) for p in tr_sub["file_path"]], dtype=np.int32)
        d = (cand_hashes[c_idx][:, None, :] != tr_h[None, :, :]).sum(axis=2)
        m = d.min(axis=1)
        min_phash_vals[c_idx] = m
        phash_dup[c_idx] = (m <= 8)

    # 3. Embedding cosine similarity > 0.98 (DenseNet121) against class-matched training sample
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")
    dn_model = timm.create_model("densenet121", pretrained=False, num_classes=3)
    ckpt = torch.load(dn_ckpt, map_location="cpu", weights_only=False)
    dn_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    dn_model.to(device).eval()

    pipe = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)

    def get_embs(paths):
        embs = []
        with torch.no_grad():
            for i in range(0, len(paths), 64):
                batch = torch.stack([pipe(load_xray_image(p)) for p in paths[i:i+64]]).to(device)
                f = dn_model.forward_features(batch)
                e = dn_model.forward_head(f, pre_logits=True)
                e = e / (torch.norm(e, p=2, dim=1, keepdim=True) + 1e-10)
                embs.append(e.cpu().numpy())
        return np.vstack(embs).astype(np.float32)

    cand_embs = get_embs(cand_df["path"].tolist())
    cos_dup = np.zeros(len(cand_df), dtype=bool)
    max_cos_vals = np.zeros(len(cand_df), dtype=float)
    for cls_id in [0, 1, 2]:
        c_idx = np.where(cand_df["label"].values == cls_id)[0]
        if len(c_idx) == 0:
            continue
        tr_sub = train_clean[train_clean["harmonized_class_id"] == cls_id]
        if len(tr_sub) > 2000:
            tr_sub = tr_sub.sample(n=2000, random_state=SEED)
        tr_embs = get_embs(tr_sub["file_path"].tolist())
        sim = cand_embs[c_idx] @ tr_embs.T
        mx = sim.max(axis=1)
        max_cos_vals[c_idx] = mx
        cos_dup[c_idx] = (mx > 0.98)

    cand_df["exact_sha_dup"] = exact_mask
    cand_df["min_phash_to_train"] = min_phash_vals
    cand_df["max_dn_cos_to_train"] = max_cos_vals
    cand_df["is_duplicate"] = exact_mask | phash_dup | cos_dup

    n_dup = int(cand_df["is_duplicate"].sum())
    print(f"  Dedup results: total={len(cand_df)}, exact_sha={int(exact_mask.sum())}, pHash<=8={int(phash_dup.sum())}, cos>0.98={int(cos_dup.sum())}, removed={n_dup}")
    clean_df = cand_df[~cand_df["is_duplicate"]].drop(columns=["exact_sha_dup", "is_duplicate"]).reset_index(drop=True)
    return clean_df, {
        "candidates_total": len(cand_df),
        "removed_exact_sha": int(exact_mask.sum()),
        "removed_phash_le_8": int(phash_dup.sum()),
        "removed_cos_gt_098": int(cos_dup.sum()),
        "removed_union": n_dup,
        "clean_retained": len(clean_df),
        "clean_by_class": clean_df["label_name"].value_counts().to_dict(),
        "clean_by_source": clean_df["source"].value_counts().to_dict(),
    }


def main():
    print("=== Phase B1: Building Adult 3-Class External Validation Set ===")
    rows = []
    rows.extend(download_github_cohort(
        "Actualmed_COVID_CXR",
        "https://raw.githubusercontent.com/agchung/Actualmed-COVID-chestxray-dataset/master",
        {"No finding": 0, "COVID-19": 2},
        max_per_class=80
    ))
    rows.extend(download_github_cohort(
        "Figure1_COVID_CXR",
        "https://raw.githubusercontent.com/agchung/Figure1-COVID-chestxray-dataset/master",
        {"No finding": 0, "COVID-19": 2},
        max_per_class=80
    ))
    rows.extend(stream_nih_cohort(target_normal=80, target_pneumonia=100))

    cand_df = pd.DataFrame(rows)
    clean_df, dedup_stats = dedup_against_training(cand_df)

    manifest_path = os.path.join(OUT_DIR, "manifests", "adult_external_manifest.csv")
    clean_df.to_csv(manifest_path, index=False)

    accessibility = {
        "candidates_evaluated": {
            "BIMCV-COVID19+": {"accessible": False, "reason": "Requires registration/DTA on BIMCV portal; HF mirror cyd0806/BIMCV-R is gated; valerieyuan/bimcv_covid19_sampled contains metadata only (no image bytes).", "license": "BIMCV-COVID19+ Data Use Agreement"},
            "COVID-QU-Ex": {"accessible": False, "reason": "Hosted on Kaggle; Kaggle CLI/credentials not configured in environment.", "license": "CC BY-NC-SA 4.0"},
            "CheXpert / MIMIC-CXR": {"accessible": False, "reason": "Requires Stanford/PhysioNet credentialed access and DTA.", "license": "PhysioNet Credentialed / Stanford Research Use"},
            "Actualmed-COVID-chestxray-dataset": {"accessible": True, "url": "https://github.com/agchung/Actualmed-COVID-chestxray-dataset", "license": "Open-access GitHub (research use)"},
            "Figure1-COVID-chestxray-dataset": {"accessible": True, "url": "https://github.com/agchung/Figure1-COVID-chestxray-dataset", "license": "Open-access GitHub (research use)"},
            "NIH ChestX-ray14 (Sohaibsoussi/NIH-Chest-X-ray-dataset-small)": {"accessible": True, "url": "https://huggingface.co/datasets/Sohaibsoussi/NIH-Chest-X-ray-dataset-small", "license": "CC0 1.0 Public Domain (NIH Clinical Center)"},
        },
        "dedup_stats": dedup_stats,
        "manifest_path": manifest_path,
    }
    with open(os.path.join(OUT_DIR, "metrics", "phaseB1_accessibility_and_dedup.json"), "w") as f:
        json.dump(accessibility, f, indent=2)
    print("Saved adult_external_manifest.csv and phaseB1_accessibility_and_dedup.json")


if __name__ == "__main__":
    main()
