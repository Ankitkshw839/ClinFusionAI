"""
Phase 1.2, 1.3, 1.4:
- Single-pass extraction of SHA256, image size, int32 pHash, Swin-Tiny & DenseNet121 embeddings,
  and 224x224 Arm 2 images + lung masks for all 33,920 COVID-QU-Ex images.
- Deduplicates against:
  (1) train_manifest (21,676), (2) val_manifest (4,672), (3) test_manifest (4,828),
  (4) external_test_manifest (842, incl. 809 Kermany pediatric), (5) adult_external_manifest (135).
- Also deduplicates within COVID-QU-Ex across Train / Val / Test splits (priority: keep Test > Val > Train).
- Writes full & dedup manifests, summary tables (split x class, class x source), and caches 224x224 arrays.
"""

import os
import sys
import json
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import torch
import timm

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
PHASE6_DIR = os.path.join(BASE_DIR, "experiments", "phase6_fix")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
ARM2_CACHE_DIR = os.path.join(CACHE_DIR, "arm2_224")
os.makedirs(ARM2_CACHE_DIR, exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(PHASE6_DIR, "tests"))

from clinfusion.data.pipelines import XRayPreprocessingPipeline, letterbox_pad_to_square
from clinfusion.data.dataset import load_xray_image
from test_phash import compute_phash_array, pairwise_phash_hamming

SEED = 42
np.random.seed(SEED)


def gpu_min_phash_and_max_cos(q_ph, q_sw, q_dn, r_ph, r_sw, r_dn, device, chunk_size=1000):
    """
    Exact int32 pHash Hamming distance via binary dot-product identity:
      sum(a != b) = sum(a) + sum(b) - 2 * (a @ b.T)  for a,b in {0,1}^64
    Verified exact against pairwise_phash_hamming on random subset.
    """
    r_ph_t = torch.from_numpy(r_ph.astype(np.float32)).to(device)
    r_sum = r_ph_t.sum(dim=1, keepdim=True).T  # [1, M]
    r_sw_t = torch.from_numpy(r_sw).to(device)
    r_dn_t = torch.from_numpy(r_dn).to(device)

    n = len(q_ph)
    min_ph = np.empty(n, dtype=np.int32)
    max_sw = np.empty(n, dtype=np.float32)
    max_dn = np.empty(n, dtype=np.float32)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        qp = torch.from_numpy(q_ph[s:e].astype(np.float32)).to(device)
        q_sum = qp.sum(dim=1, keepdim=True)
        hmat = torch.round(q_sum + r_sum - 2.0 * (qp @ r_ph_t.T)).to(torch.int32)
        min_ph[s:e] = hmat.min(dim=1).values.cpu().numpy()

        qs = torch.from_numpy(q_sw[s:e]).to(device)
        max_sw[s:e] = (qs @ r_sw_t.T).max(dim=1).values.cpu().numpy()

        qd = torch.from_numpy(q_dn[s:e]).to(device)
        max_dn[s:e] = (qd @ r_dn_t.T).max(dim=1).values.cpu().numpy()

    return min_ph, max_sw, max_dn


def extract_features_for_paths(paths, swin_m, dn_m, device, mask_paths=None, collect_u8=False):
    pipe = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)

    def _proc(idx):
        p = paths[idx]
        with open(p, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest() if not p.lower().endswith(".dcm") else ""
        img = load_xray_image(p)
        w, h = img.size
        if sha == "":
            sha = hashlib.sha256(img.tobytes()).hexdigest()
        ph = compute_phash_array(np.asarray(img.resize((32, 32), Image.Resampling.BICUBIC), dtype=np.uint8))
        tens = pipe(img)

        img_u8 = None
        msk_u8 = None
        if collect_u8:
            padded, _ = letterbox_pad_to_square(img, fill_color=0)
            img_u8 = np.asarray(padded.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
            mp = mask_paths[idx]
            with Image.open(mp) as mraw:
                mgray = mraw.convert("L")
                mpad, _ = letterbox_pad_to_square(mgray, fill_color=0)
                mres = mpad.resize((224, 224), Image.Resampling.NEAREST)
                msk_u8 = (np.asarray(mres, dtype=np.uint8) > 127).astype(np.uint8)
        return sha, w, h, ph, tens, img_u8, msk_u8

    n = len(paths)
    shas, widths, heights, phashes, sw_embs, dn_embs = [], [], [], [], [], []
    imgs_u8_all = np.empty((n, 224, 224), dtype=np.uint8) if collect_u8 else None
    msks_u8_all = np.empty((n, 224, 224), dtype=np.uint8) if collect_u8 else None

    bs = 64
    with ThreadPoolExecutor(max_workers=8) as ex, torch.no_grad(), torch.amp.autocast("cuda"):
        for start in range(0, n, bs):
            end = min(start + bs, n)
            res = list(ex.map(_proc, range(start, end)))
            for j, r in enumerate(res):
                shas.append(r[0])
                widths.append(r[1])
                heights.append(r[2])
                phashes.append(r[3])
                if collect_u8:
                    imgs_u8_all[start + j] = r[5]
                    msks_u8_all[start + j] = r[6]

            batch_t = torch.stack([r[4] for r in res]).to(device, non_blocking=True)
            fs = swin_m.forward_features(batch_t)
            es = swin_m.forward_head(fs, pre_logits=True)
            es = es / (torch.norm(es, p=2, dim=1, keepdim=True) + 1e-10)
            sw_embs.append(es.float().cpu().numpy())

            fd = dn_m.forward_features(batch_t)
            ed = dn_m.forward_head(fd, pre_logits=True)
            ed = ed / (torch.norm(ed, p=2, dim=1, keepdim=True) + 1e-10)
            dn_embs.append(ed.float().cpu().numpy())

            if (start // bs) % 100 == 0:
                print(f"    Processed {end}/{n}...")

    return (
        np.array(shas), np.array(widths), np.array(heights),
        np.vstack(phashes).astype(np.int32),
        np.vstack(sw_embs).astype(np.float32),
        np.vstack(dn_embs).astype(np.float32),
        imgs_u8_all, msks_u8_all
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 1.2-1.4: COVID-QU-Ex Dedup, Manifest & Cache on {device} ===")

    swin_ckpt = os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth")
    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")

    swin_m = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=3)
    c1 = torch.load(swin_ckpt, map_location="cpu", weights_only=False)
    swin_m.load_state_dict(c1["model_state_dict"] if "model_state_dict" in c1 else c1)
    swin_m.to(device).eval()

    dn_m = timm.create_model("densenet121", pretrained=False, num_classes=3)
    c2 = torch.load(dn_ckpt, map_location="cpu", weights_only=False)
    dn_m.load_state_dict(c2["model_state_dict"] if "model_state_dict" in c2 else c2)
    dn_m.to(device).eval()

    # 1. Load or extract reference features (val, test, legacy_ext_842, adult_ext_135)
    tr_orig_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    tr_cache = np.load(os.path.join(PHASE6_DIR, "cache", "train_orig_features.npz"))
    tr_ph, tr_sw, tr_dn = tr_cache["phashes"], tr_cache["swin_embs"], tr_cache["dn_embs"]
    tr_sha_set = set(tr_orig_df["pixel_sha256"].dropna().tolist())

    ref_cache_path = os.path.join(CACHE_DIR, "existing_non_train_ref_features.npz")
    val_df = pd.read_csv(os.path.join(MANIFEST_DIR, "val_manifest.csv"))
    test_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test_manifest.csv"))
    leg_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))
    adult_df = pd.read_csv(os.path.join(PHASE5_DIR, "manifests", "adult_external_manifest.csv"))

    if os.path.exists(ref_cache_path):
        print("Loading cached non-train reference features...")
        rc = np.load(ref_cache_path, allow_pickle=True)
        ref_feats = {k: (rc[f"{k}_sha"], rc[f"{k}_ph"], rc[f"{k}_sw"], rc[f"{k}_dn"]) for k in ["val", "test", "legacy", "adult"]}
    else:
        print("Extracting reference features for val, test, legacy_842, adult_135...")
        ref_feats = {}
        save_dict = {}
        for k, rdf, pcol in [("val", val_df, "file_path"), ("test", test_df, "file_path"), ("legacy", leg_df, "file_path"), ("adult", adult_df, "path")]:
            print(f"  Ref {k} ({len(rdf)})...")
            shas, _, _, ph, sw, dn, _, _ = extract_features_for_paths(rdf[pcol].tolist(), swin_m, dn_m, device, collect_u8=False)
            # Combine manifest pixel_sha256 if present
            if "pixel_sha256" in rdf.columns:
                shas = np.where(rdf["pixel_sha256"].notna(), rdf["pixel_sha256"].astype(str), shas)
            ref_feats[k] = (shas, ph, sw, dn)
            save_dict[f"{k}_sha"] = shas
            save_dict[f"{k}_ph"] = ph
            save_dict[f"{k}_sw"] = sw
            save_dict[f"{k}_dn"] = dn
        np.savez(ref_cache_path, **save_dict)

    # 2. Extract or load COVID-QU-Ex features & 224x224 arrays
    cqx_df = pd.read_csv(os.path.join(OUT_DIR, "manifests", "covidquex_raw_index.csv"))
    cqx_feat_path = os.path.join(CACHE_DIR, "cqx_all_features.npz")
    cqx_imgs_path = os.path.join(CACHE_DIR, "cqx_all_imgs_224.npy")
    cqx_msks_path = os.path.join(CACHE_DIR, "cqx_all_masks_224.npy")

    if os.path.exists(cqx_feat_path) and os.path.exists(cqx_imgs_path) and os.path.exists(cqx_msks_path):
        print("Loading cached COVID-QU-Ex features & 224x224 arrays...")
        cf = np.load(cqx_feat_path, allow_pickle=True)
        cqx_shas, cqx_w, cqx_h = cf["shas"], cf["widths"], cf["heights"]
        cqx_ph, cqx_sw, cqx_dn = cf["phashes"], cf["swin_embs"], cf["dn_embs"]
        cqx_imgs = np.load(cqx_imgs_path, mmap_mode="r")
        cqx_msks = np.load(cqx_msks_path, mmap_mode="r")
    else:
        print(f"Extracting features & caching 224x224 arrays for {len(cqx_df)} COVID-QU-Ex images...")
        cqx_shas, cqx_w, cqx_h, cqx_ph, cqx_sw, cqx_dn, cqx_imgs, cqx_msks = extract_features_for_paths(
            cqx_df["path"].tolist(), swin_m, dn_m, device,
            mask_paths=cqx_df["mask_path"].tolist(), collect_u8=True
        )
        np.savez(cqx_feat_path, shas=cqx_shas, widths=cqx_w, heights=cqx_h, phashes=cqx_ph, swin_embs=cqx_sw, dn_embs=cqx_dn)
        np.save(cqx_imgs_path, cqx_imgs)
        np.save(cqx_msks_path, cqx_msks)

    # Unit check: verify gpu_min_phash_and_max_cos matches exact pairwise_phash_hamming on 50 samples
    exact_50 = pairwise_phash_hamming(cqx_ph[:50], tr_ph).min(axis=1)
    gpu_50, _, _ = gpu_min_phash_and_max_cos(cqx_ph[:50], cqx_sw[:50], cqx_dn[:50], tr_ph, tr_sw, tr_dn, device)
    assert np.array_equal(exact_50, gpu_50), "GPU Hamming identity mismatch!"
    print("Verified GPU Hamming identity matches exact int32 pairwise_phash_hamming (50/50 exact).")

    # 3. Dedup against existing sets
    print("Running deduplication against existing datasets...")
    min_ph_tr, max_sw_tr, max_dn_tr = gpu_min_phash_and_max_cos(cqx_ph, cqx_sw, cqx_dn, tr_ph, tr_sw, tr_dn, device)
    dup_tr = np.isin(cqx_shas, list(tr_sha_set)) | (min_ph_tr <= 8) | (max_sw_tr > 0.98) | (max_dn_tr > 0.98)

    dup_refs = {}
    for k in ["val", "test", "legacy", "adult"]:
        r_shas, r_ph, r_sw, r_dn = ref_feats[k]
        mph, msw, mdn = gpu_min_phash_and_max_cos(cqx_ph, cqx_sw, cqx_dn, r_ph, r_sw, r_dn, device)
        dup_refs[k] = np.isin(cqx_shas, r_shas) | (mph <= 8) | (msw > 0.98) | (mdn > 0.98)

    # Also check aspect ratio heuristic for non-256x256 pediatric-looking images
    ar = cqx_w / np.maximum(1, cqx_h)
    ped_ar = (ar > 1.25)

    dup_ext_any = dup_tr | dup_refs["val"] | dup_refs["test"] | dup_refs["legacy"] | dup_refs["adult"] | ped_ar
    print(f"  Overlaps with existing sets: Train={dup_tr.sum()}, Val={dup_refs['val'].sum()}, "
          f"Test={dup_refs['test'].sum()}, Legacy_842(incl.Kermany)={dup_refs['legacy'].sum()}, "
          f"Adult_135={dup_refs['adult'].sum()}, PedAR={ped_ar.sum()}, Union={dup_ext_any.sum()}")

    # 4. Cross-split dedup within remaining COVID-QU-Ex (priority: Test > Val > Train)
    keep = ~dup_ext_any
    is_test = (cqx_df["original_split"].values == "Test") & keep
    is_val = (cqx_df["original_split"].values == "Val") & keep
    is_train = (cqx_df["original_split"].values == "Train") & keep

    # Remove Val & Train near-duplicates of Test
    idx_te = np.where(is_test)[0]
    idx_va = np.where(is_val)[0]
    idx_tr = np.where(is_train)[0]

    cross_val_vs_test = np.zeros(len(cqx_df), dtype=bool)
    if len(idx_te) and len(idx_va):
        mph, msw, mdn = gpu_min_phash_and_max_cos(cqx_ph[idx_va], cqx_sw[idx_va], cqx_dn[idx_va], cqx_ph[idx_te], cqx_sw[idx_te], cqx_dn[idx_te], device)
        m = np.isin(cqx_shas[idx_va], cqx_shas[idx_te]) | (mph <= 8) | (msw > 0.98) | (mdn > 0.98)
        cross_val_vs_test[idx_va[m]] = True

    is_val_clean = is_val & (~cross_val_vs_test)
    idx_va_clean = np.where(is_val_clean)[0]
    idx_eval_all = np.concatenate([idx_te, idx_va_clean])

    cross_train_vs_vt = np.zeros(len(cqx_df), dtype=bool)
    if len(idx_eval_all) and len(idx_tr):
        mph, msw, mdn = gpu_min_phash_and_max_cos(cqx_ph[idx_tr], cqx_sw[idx_tr], cqx_dn[idx_tr], cqx_ph[idx_eval_all], cqx_sw[idx_eval_all], cqx_dn[idx_eval_all], device)
        m = np.isin(cqx_shas[idx_tr], cqx_shas[idx_eval_all]) | (mph <= 8) | (msw > 0.98) | (mdn > 0.98)
        cross_train_vs_vt[idx_tr[m]] = True

    cross_dup = cross_val_vs_test | cross_train_vs_vt
    final_keep = keep & (~cross_dup)
    print(f"  Cross-split dedup removed: Val_vs_Test={cross_val_vs_test.sum()}, Train_vs_ValTest={cross_train_vs_vt.sum()}, Final kept={final_keep.sum()}/{len(cqx_df)}")

    # Build dedup_status column
    status = np.full(len(cqx_df), "kept", dtype=object)
    status[cross_dup] = "removed_cross_split"
    status[dup_refs["adult"]] = "removed_adult_ext"
    status[dup_refs["legacy"]] = "removed_kermany_legacy"
    status[dup_refs["test"]] = "removed_internal_test"
    status[dup_refs["val"]] = "removed_internal_val"
    status[dup_tr] = "removed_train"
    # Note: an image could match multiple; priority label above reflects earliest conflict

    cqx_df["width"] = cqx_w
    cqx_df["height"] = cqx_h
    cqx_df["pixel_sha256"] = cqx_shas
    cqx_df["dedup_status"] = status
    cqx_df["matched_train"] = dup_tr
    cqx_df["matched_val_test"] = dup_refs["val"] | dup_refs["test"]
    cqx_df["matched_legacy_842"] = dup_refs["legacy"]
    cqx_df["matched_adult_135"] = dup_refs["adult"]
    cqx_df["matched_cross_split"] = cross_dup

    full_manifest_path = os.path.join(OUT_DIR, "manifests", "covidquex_full_manifest.csv")
    dedup_manifest_path = os.path.join(OUT_DIR, "manifests", "covidquex_dedup_manifest.csv")
    cqx_df.to_csv(full_manifest_path, index=False)
    dedup_df = cqx_df[cqx_df["dedup_status"] == "kept"].reset_index(drop=True)
    dedup_df.to_csv(dedup_manifest_path, index=False)

    # 5. Summary tables: split x class & class x source
    sc_rows = []
    for sp in ["Train", "Val", "Test"]:
        for cname in ["Normal", "Non-COVID Pneumonia", "COVID-19"]:
            sub = cqx_df[(cqx_df["original_split"] == sp) & (cqx_df["label_name"] == cname)]
            n_b = len(sub)
            n_a = int((sub["dedup_status"] == "kept").sum())
            sc_rows.append({
                "split": sp, "class": cname, "n_before": n_b,
                "removed_train": int(sub["matched_train"].sum()),
                "removed_val_test": int(sub["matched_val_test"].sum()),
                "removed_legacy_842": int(sub["matched_legacy_842"].sum()),
                "removed_adult_135": int(sub["matched_adult_135"].sum()),
                "removed_cross_split": int(sub["matched_cross_split"].sum()),
                "n_removed_total": n_b - n_a,
                "n_after": n_a,
            })
    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(os.path.join(OUT_DIR, "metrics", "phase1_2_dedup_split_x_class.csv"), index=False)
    print("\n--- Split x Class Dedup Table ---")
    print(sc_df.to_string(index=False))

    ct_cs = pd.crosstab(dedup_df["label_name"], dedup_df["source"])
    ct_cs.to_csv(os.path.join(OUT_DIR, "metrics", "phase1_4_class_x_source_dedup.csv"))
    print("\n--- Class x Source (Deduplicated COVID-QU-Ex) ---")
    print(ct_cs)
    for cname, r in ct_cs.iterrows():
        nonzero_srcs = [s for s in ct_cs.columns if r[s] > 0]
        if len(nonzero_srcs) == 1:
            print(f"  [WARNING] Class '{cname}' comes from a SINGLE inferred source label: {nonzero_srcs[0]} ({r[nonzero_srcs[0]]} images)!")

    # 6. Save per-split cached 224x224 Arm 2 arrays for deduplicated Train/Val/Test
    for sp in ["Train", "Val", "Test"]:
        mask_sp = (cqx_df["original_split"].values == sp) & (cqx_df["dedup_status"].values == "kept")
        idx_sp = np.where(mask_sp)[0]
        arr_x = np.array(cqx_imgs[idx_sp], dtype=np.uint8)
        arr_m = np.array(cqx_msks[idx_sp], dtype=np.uint8)
        arr_y = cqx_df.loc[idx_sp, "label"].values.astype(np.int64)
        sp_low = sp.lower()
        np.save(os.path.join(ARM2_CACHE_DIR, f"cqx_{sp_low}_imgs.npy"), arr_x)
        np.save(os.path.join(ARM2_CACHE_DIR, f"cqx_{sp_low}_masks.npy"), arr_m)
        np.save(os.path.join(ARM2_CACHE_DIR, f"cqx_{sp_low}_labels.npy"), arr_y)
        print(f"  Cached cqx_{sp_low}: {arr_x.shape} ({arr_x.nbytes / 1e6:.1f} MB)")

    print("Phase 1 complete!")


if __name__ == "__main__":
    main()
