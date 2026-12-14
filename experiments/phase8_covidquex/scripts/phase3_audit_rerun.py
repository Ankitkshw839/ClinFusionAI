"""
Audit Step 3 & 4:
1) Remove all suspected pediatric images (pHash<=12 or cos>0.95 vs Kermany 809 OR P(pediatric)>0.5)
   from COVID-QU-Ex frontal deduplicated manifest & cache into cache/arm2_224_audited/.
2) Rerun Arm B (no mask) and Arm C (p=1.0 mask) for 3 seeds (42, 123, 456) on train_clean + audited CQX.
3) Evaluate on Internal_Test_4828, BgOnly, Adult_Ext_Dedup_65, and Pediatric_Stress (708 & 809).
"""

import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.metrics import f1_score

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
PHASE7_CACHE = os.path.join(PHASE7_DIR, "cache", "arm2_224")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
CQX_CACHE = os.path.join(CACHE_DIR, "arm2_224")
AUDITED_CACHE = os.path.join(CACHE_DIR, "arm2_224_audited")
CKPT_BASE = os.path.join(OUT_DIR, "checkpoints")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
os.makedirs(AUDITED_CACHE, exist_ok=True)

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, evaluate_probs, paired_t_test

SEEDS = [42, 123, 456]
BOOT_SEED = 42
MAX_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 32
LR = 1e-4


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_audited_cqx_cache():
    audit_df = pd.read_csv(os.path.join(METRIC_DIR, "audit_pediatric_cqx_scores.csv"))
    clean_df = audit_df[~audit_df["is_suspected_pediatric"]].reset_index(drop=True)
    clean_df.to_csv(os.path.join(OUT_DIR, "manifests", "covidquex_audited_no_ped_manifest.csv"), index=False)

    cqx_full = pd.read_csv(os.path.join(OUT_DIR, "manifests", "covidquex_full_manifest.csv"))
    keep_paths = set(clean_df["path"].tolist())
    all_imgs = np.load(os.path.join(CACHE_DIR, "cqx_all_imgs_224.npy"), mmap_mode="r")
    all_msks = np.load(os.path.join(CACHE_DIR, "cqx_all_masks_224.npy"), mmap_mode="r")

    print("=== Audited Pediatric-Free COVID-QU-Ex Counts ===")
    for sp in ["Train", "Val", "Test"]:
        m = (cqx_full["original_split"].values == sp) & (cqx_full["path"].isin(keep_paths).values)
        idx = np.where(m)[0]
        sp_low = sp.lower()
        np.save(os.path.join(AUDITED_CACHE, f"cqx_{sp_low}_imgs.npy"), np.array(all_imgs[idx], dtype=np.uint8))
        np.save(os.path.join(AUDITED_CACHE, f"cqx_{sp_low}_masks.npy"), np.array(all_msks[idx], dtype=np.uint8))
        lbls = cqx_full.loc[idx, "label"].values.astype(np.int64)
        np.save(os.path.join(AUDITED_CACHE, f"cqx_{sp_low}_labels.npy"), lbls)
        vc = cqx_full.loc[idx, "label_name"].value_counts().to_dict()
        print(f"  {sp}: N={len(idx)} -> {vc}")


def load_split(split_name: str, is_cqx: bool = False):
    if is_cqx:
        imgs = np.load(os.path.join(AUDITED_CACHE, f"{split_name}_imgs.npy"))
        msks = np.load(os.path.join(AUDITED_CACHE, f"{split_name}_masks.npy"))
        lbls = np.load(os.path.join(AUDITED_CACHE, f"{split_name}_labels.npy"))
    else:
        imgs = np.load(os.path.join(PHASE7_CACHE, f"{split_name}_imgs.npy"))
        msks = np.load(os.path.join(CQX_CACHE, f"{split_name}_xrv_masks.npy"))
        lbls = np.load(os.path.join(PHASE7_CACHE, f"{split_name}_labels.npy"))
    return torch.from_numpy(imgs).unsqueeze(1), torch.from_numpy(msks).unsqueeze(1), torch.from_numpy(lbls).long()


def compute_class_weights(labels: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
    vals, cnts = torch.unique(labels, return_counts=True)
    counts = {int(v): int(c) for v, c in zip(vals, cnts)}
    total = len(labels)
    return torch.tensor([total / (num_classes * counts.get(c, 1)) for c in range(num_classes)], dtype=torch.float32)


@torch.no_grad()
def predict_mode(model, x_u8, m_u8, y_t, mode: str, device, batch_size: int = 64):
    model.eval()
    probs = []
    with torch.amp.autocast("cuda"):
        for s in range(0, len(x_u8), batch_size):
            xb = x_u8[s:s + batch_size].to(device, non_blocking=True)
            if mode == "lungs_only":
                xb = xb * m_u8[s:s + batch_size].to(device, non_blocking=True)
            elif mode == "background_only":
                xb = xb * (1 - m_u8[s:s + batch_size].to(device, non_blocking=True))
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            probs.append(F.softmax(model(imgs).float(), dim=1).cpu().numpy())
    return y_t.numpy(), np.vstack(probs)


def train_seed(arm_name: str, mask_prob: float, eval_masked: bool, seed: int, device, tr_x, tr_m, tr_y, va_x, va_m, va_y):
    seed_dir = os.path.join(CKPT_BASE, f"phase3_audited_{arm_name}", f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_path = os.path.join(seed_dir, "best_model.pt")
    hist_path = os.path.join(seed_dir, "history.json")
    if os.path.exists(hist_path) and os.path.exists(best_path):
        print(f"=== {arm_name} Seed {seed} already completed ===")
        return best_path

    print(f"\n=== Training {arm_name} (Seed {seed}, mask_prob={mask_prob}) ===")
    set_seed(seed)
    model = timm.create_model("densenet121", pretrained=True, num_classes=3, drop_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(tr_y).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    best_f1, best_ep, no_imp = -1.0, 0, 0
    history = []
    n_train = len(tr_x)
    g = torch.Generator().manual_seed(seed)
    val_mode = "lungs_only" if eval_masked else "original"

    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=g)
        loss_sum = 0.0
        for s in range(0, n_train, BATCH_SIZE):
            idx = perm[s:s + BATCH_SIZE]
            xb = tr_x[idx].to(device, non_blocking=True)
            yb = tr_y[idx].to(device, non_blocking=True)
            if mask_prob >= 1.0:
                xb = xb * tr_m[idx].to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=True, norm_mode="imagenet")
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = criterion(model(imgs), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(yb)
        scheduler.step()

        vy, vprob = predict_mode(model, va_x, va_m, va_y, val_mode, device)
        vf1 = float(f1_score(vy, np.argmax(vprob, axis=1), average="macro", zero_division=0))
        dt = time.time() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        print(f"  Epoch {ep:02d}/{MAX_EPOCHS} | Loss={loss_sum/n_train:.4f} | ValMacroF1={vf1:.4f} | PeakVRAM={peak_mb:.0f} MB | {dt:.1f}s")
        torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": vf1, "seed": seed},
                   os.path.join(seed_dir, f"epoch_{ep:02d}.pt"))
        history.append({"epoch": ep, "train_loss": loss_sum / n_train, "val_macro_f1": vf1, "peak_vram_mb": peak_mb})
        if vf1 > best_f1:
            best_f1, best_ep, no_imp = vf1, ep, 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": vf1, "seed": seed}, best_path)
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print(f"  Early stopping at epoch {ep} (best {best_ep}, ValMacroF1={best_f1:.4f})")
                break

    with open(hist_path, "w") as f:
        json.dump({"arm": arm_name, "seed": seed, "best_epoch": best_ep, "best_val_macro_f1": best_f1, "history": history}, f, indent=2)
    return best_path


def evaluate_all(device):
    eval_data = {
        "internal_test": load_split("internal_test", False),
        "adult_ext_dedup": load_split("adult_ext_dedup", False),
        "adult_ext_full": load_split("adult_ext_full", False),
        "legacy_ext_dedup_clean": load_split("legacy_ext_dedup_clean", False),
        "legacy_ext_full": load_split("legacy_ext_full", False),
    }

    all_rows = []
    for arm_name, eval_masked in [("arm_b", False), ("arm_c_p10", True)]:
        dmode = "lungs_only" if eval_masked else "original"
        specs = [
            ("Internal_Test_4828", "internal_test", dmode, None),
            ("Internal_Test_BgOnly_4828", "internal_test", "background_only", None),
            ("Adult_Ext_Dedup_65", "adult_ext_dedup", dmode, None),
            ("Adult_Ext_Full_135", "adult_ext_full", dmode, None),
            ("Pediatric_Stress_Dedup_708", "legacy_ext_dedup_clean", dmode, lambda y: y != 2),
            ("Pediatric_Stress_Full_809", "legacy_ext_full", dmode, lambda y: y != 2),
        ]
        for seed in SEEDS:
            ckpt_path = os.path.join(CKPT_BASE, f"phase3_audited_{arm_name}", f"seed_{seed}", "best_model.pt")
            model = timm.create_model("densenet121", pretrained=False, num_classes=3)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"])
            model.to(device).eval()

            for dname, sp_key, mode, mask_fn in specs:
                x, m, y = eval_data[sp_key]
                yt, yp = predict_mode(model, x, m, y, mode, device)
                if mask_fn is not None:
                    mk = mask_fn(yt)
                    yt, yp = yt[mk], yp[mk]
                res = evaluate_probs(yt, yp, n_boot=2000, seed=BOOT_SEED)
                all_rows.append({
                    "arm": f"audited_{arm_name}", "seed": seed, "dataset": dname, "eval_mode": mode, "n": res["n"],
                    "macro_f1": res["macro_f1"][0], "ece": res["ece"][0],
                    "covid_vs_normal_auc": res["covid_vs_normal_auc"][0],
                    "covid_ovr_auc": res["per_class"]["COVID-19"]["auc"],
                    "false_covid_rate": res["false_covid_rate"][0],
                })

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(METRIC_DIR, "phase3_audited_per_seed.csv"), index=False)

    agg = df.groupby(["arm", "dataset"], sort=False).agg(
        n=("n", "first"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        cn_auc_mean=("covid_vs_normal_auc", "mean"), cn_auc_sd=("covid_vs_normal_auc", "std"),
        cov_ovr_auc_mean=("covid_ovr_auc", "mean"), cov_ovr_auc_sd=("covid_ovr_auc", "std"),
        ece_mean=("ece", "mean"), ece_sd=("ece", "std"),
        false_covid_mean=("false_covid_rate", "mean"), false_covid_sd=("false_covid_rate", "std"),
    ).reset_index()
    agg.to_csv(os.path.join(METRIC_DIR, "phase3_audited_summary.csv"), index=False)
    print("\n=== Audited Pediatric-Free Results (Mean +/- SD) ===")
    print(agg.to_string(index=False))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_audited_cqx_cache()

    tr_c_x, tr_c_m, tr_c_y = load_split("train_clean", False)
    va_c_x, va_c_m, va_c_y = load_split("val_clean", False)
    cq_tr_x, cq_tr_m, cq_tr_y = load_split("cqx_train", True)
    cq_va_x, cq_va_m, cq_va_y = load_split("cqx_val", True)

    tr_x = torch.cat([tr_c_x, cq_tr_x], dim=0)
    tr_m = torch.cat([tr_c_m, cq_tr_m], dim=0)
    tr_y = torch.cat([tr_c_y, cq_tr_y], dim=0)
    va_x = torch.cat([va_c_x, cq_va_x], dim=0)
    va_m = torch.cat([va_c_m, cq_va_m], dim=0)
    va_y = torch.cat([va_c_y, cq_va_y], dim=0)

    for arm_name, mp, em in [("arm_b", 0.0, False), ("arm_c_p10", 1.0, True)]:
        for seed in SEEDS:
            train_seed(arm_name, mp, em, seed, device, tr_x, tr_m, tr_y, va_x, va_m, va_y)

    evaluate_all(device)


if __name__ == "__main__":
    main()
