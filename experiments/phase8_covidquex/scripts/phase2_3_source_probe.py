"""
Phase 2.3: Source Probes (Frozen Embeddings & Border Strips Only)
1) Internal Clean Train -> Internal Test: predict source_dataset (RSNA, COVID-19 Radiography, Cohen, Hawking32)
   from frozen Phase 1 DenseNet121 embeddings (1024-D) and from outer 16-px border strips.
2) COVID-QU-Ex Train -> COVID-QU-Ex Test: predict BIMCV_COVID19 vs unknown from embeddings & border strips,
   and test whether P(BIMCV | x) predicts COVID-19 class in COVID-QU-Ex Test.
Reports overall accuracy, per-class accuracy, and ROC-AUC.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
PHASE7_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
PHASE7_CACHE = os.path.join(PHASE7_DIR, "cache", "arm2_224")
PHASE7_CKPT = os.path.join(PHASE7_DIR, "checkpoints", "phase1_densenet121_arm2")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
ARM2_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, CLASS_NAMES

SEED = 42


@torch.no_grad()
def extract_dn_embeddings(model, imgs_u8: np.ndarray, device: torch.device, batch_size: int = 64):
    model.eval()
    embs = []
    n = len(imgs_u8)
    with torch.amp.autocast("cuda"):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(imgs_u8[s:e]).unsqueeze(1).to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            feat = model.forward_features(imgs)
            emb = model.forward_head(feat, pre_logits=True)
            emb = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            embs.append(emb.float().cpu().numpy())
    return np.vstack(embs).astype(np.float32)


def extract_border_features(imgs_u8: np.ndarray, border_px: int = 16) -> np.ndarray:
    """
    Extract outer border strips (top/bottom/left/right 16 px) downsampled 4x4 to ~200-D vector.
    Zero lung parenchyma pixels are included.
    """
    x = imgs_u8.astype(np.float32) / 255.0
    # Downsample 224x224 -> 28x28 (8x8 blocks) and keep only outer 2-ring border (28x28 minus center 24x24)
    n = len(x)
    blocks = x.reshape(n, 28, 8, 28, 8).mean(axis=(2, 4))  # [N, 28, 28]
    mask = np.ones((28, 28), dtype=bool)
    mask[2:-2, 2:-2] = False
    return blocks[:, mask]  # [N, 208]


def run_probe(X_tr, s_tr, X_te, s_te, y_te, probe_name: str):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(X_tr_s, s_tr)
    preds = clf.predict(X_te_s)
    overall_acc = float(accuracy_score(s_te, preds))

    rows = [{"probe": probe_name, "scope": "Overall", "n": len(s_te), "accuracy": overall_acc}]
    for c_id, cname in enumerate(CLASS_NAMES):
        m = (y_te == c_id)
        if np.any(m):
            acc_c = float(accuracy_score(s_te[m], preds[m]))
            rows.append({"probe": probe_name, "scope": cname, "n": int(m.sum()), "accuracy": acc_c})

    # If binary source (e.g. BIMCV vs unknown), also check how well P(BIMCV) predicts COVID-19 class!
    if set(np.unique(s_tr)) == {"BIMCV_COVID19", "unknown"}:
        bimcv_idx = list(clf.classes_).index("BIMCV_COVID19")
        p_bimcv = clf.predict_proba(X_te_s)[:, bimcv_idx]
        cov_auc = float(roc_auc_score((y_te == 2).astype(int), p_bimcv))
        rows.append({"probe": probe_name, "scope": "P(BIMCV)->COVID_ROC_AUC", "n": len(y_te), "accuracy": cov_auc})
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 2.3: Source Probes on {device} ===")

    # Use Seed 42 Phase 1 DenseNet121 (and average/report across 3 seeds for embeddings)
    tr_clean_df = pd.read_csv(os.path.join(PHASE5_DIR, "manifests", "train_manifest_clean.csv"))
    te_clean_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test_manifest.csv"))
    cqx_df = pd.read_csv(os.path.join(OUT_DIR, "manifests", "covidquex_dedup_frontal_manifest.csv"))
    cqx_tr_df = cqx_df[cqx_df["original_split"] == "Train"].reset_index(drop=True)
    cqx_te_df = cqx_df[cqx_df["original_split"] == "Test"].reset_index(drop=True)

    tr_imgs = np.load(os.path.join(PHASE7_CACHE, "train_clean_imgs.npy"))
    te_imgs = np.load(os.path.join(PHASE7_CACHE, "internal_test_imgs.npy"))
    te_y = np.load(os.path.join(PHASE7_CACHE, "internal_test_labels.npy"))

    cqx_tr_imgs = np.load(os.path.join(ARM2_CACHE, "cqx_train_imgs.npy"))
    cqx_te_imgs = np.load(os.path.join(ARM2_CACHE, "cqx_test_imgs.npy"))
    cqx_te_y = np.load(os.path.join(ARM2_CACHE, "cqx_test_labels.npy"))

    # 1. Border-strip probes (model-independent)
    all_rows = []
    b_tr = extract_border_features(tr_imgs)
    b_te = extract_border_features(te_imgs)
    all_rows.extend(run_probe(b_tr, tr_clean_df["source_dataset"].values, b_te, te_clean_df["source_dataset"].values, te_y, "Internal_BorderStrip_208D"))

    bc_tr = extract_border_features(cqx_tr_imgs)
    bc_te = extract_border_features(cqx_te_imgs)
    all_rows.extend(run_probe(bc_tr, cqx_tr_df["source"].values, bc_te, cqx_te_df["source"].values, cqx_te_y, "CQX_BIMCV_BorderStrip_208D"))

    # 2. Embedding probes (Seed 42 Phase 1 DenseNet121)
    ckpt_path = os.path.join(PHASE7_CKPT, "seed_42", "best_model.pt")
    model = timm.create_model("densenet121", pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    e_tr = extract_dn_embeddings(model, tr_imgs, device)
    e_te = extract_dn_embeddings(model, te_imgs, device)
    all_rows.extend(run_probe(e_tr, tr_clean_df["source_dataset"].values, e_te, te_clean_df["source_dataset"].values, te_y, "Internal_DN121_Emb_1024D"))

    ec_tr = extract_dn_embeddings(model, cqx_tr_imgs, device)
    ec_te = extract_dn_embeddings(model, cqx_te_imgs, device)
    all_rows.extend(run_probe(ec_tr, cqx_tr_df["source"].values, ec_te, cqx_te_df["source"].values, cqx_te_y, "CQX_BIMCV_DN121_Emb_1024D"))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(os.path.join(METRIC_DIR, "phase2_3_source_probe.csv"), index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
