"""
Phase 3: Train & Evaluate DenseNet121 Arms (3 Seeds: 42, 123, 456)
Arms:
  - arm_c_p10: clean train + CQX train, lungs-only mask prob 1.0 (train & eval) [Primary Arm]
  - arm_c_p05: clean train + CQX train, lungs-only mask prob 0.5 (train), eval unmasked & masked
  - arm_c_no_cqx: clean train ONLY (no CQX), lungs-only mask prob 1.0 (train & eval) [No-BIMCV/No-Data control]
  - arm_b_confounded: clean train + CQX train, mask prob 0.0 [Confounded comparison only]
Evaluates every arm on:
  - Internal_Test_4828 (arm default, plus lungs_only and background_only for Criterion 1)
  - CQX_Test_1242 (in-distribution CQX gain)
  - Adult_Ext_Dedup_65 (COVID-vs-Normal AUC, Criterion 2) & Adult_Ext_Full_135
  - Pediatric_Stress_Dedup_708 & Pediatric_Stress_Full_809 (false-COVID rate, Criterion 3)
"""

import os
import sys
import json
import time
import random
import argparse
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
CQX_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
CKPT_BASE = os.path.join(OUT_DIR, "checkpoints")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
os.makedirs(CKPT_BASE, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, evaluate_probs, paired_t_test

SEEDS = [42, 123, 456]
BOOT_SEED = 42
MAX_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 32
LR = 1e-4

ARM_CONFIGS = {
    "arm_c_p10": {"use_cqx": True, "mask_prob": 1.0, "eval_masked": True},
    "arm_c_p05": {"use_cqx": True, "mask_prob": 0.5, "eval_masked": False},
    "arm_c_no_cqx": {"use_cqx": False, "mask_prob": 1.0, "eval_masked": True},
    "arm_b_confounded": {"use_cqx": True, "mask_prob": 0.0, "eval_masked": False},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_with_masks(split_name: str, is_cqx: bool = False):
    if is_cqx:
        imgs = np.load(os.path.join(CQX_CACHE, f"{split_name}_imgs.npy"))
        msks = np.load(os.path.join(CQX_CACHE, f"{split_name}_masks.npy"))
        lbls = np.load(os.path.join(CQX_CACHE, f"{split_name}_labels.npy"))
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
def predict_with_mask_mode(model, x_u8: torch.Tensor, m_u8: torch.Tensor, y_t: torch.Tensor, mask_mode: str, device: torch.device, batch_size: int = 64):
    model.eval()
    probs_list = []
    with torch.amp.autocast("cuda"):
        for s in range(0, len(x_u8), batch_size):
            xb = x_u8[s:s + batch_size].to(device, non_blocking=True)
            if mask_mode == "lungs_only":
                mb = m_u8[s:s + batch_size].to(device, non_blocking=True)
                xb = xb * mb
            elif mask_mode == "background_only":
                mb = m_u8[s:s + batch_size].to(device, non_blocking=True)
                xb = xb * (1 - mb)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            logits = model(imgs).float()
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
    return y_t.numpy(), np.vstack(probs_list)


def train_arm_seed(arm_name: str, cfg: dict, seed: int, device: torch.device, tr_x, tr_m, tr_y, va_x, va_m, va_y):
    seed_dir = os.path.join(CKPT_BASE, f"phase3_{arm_name}", f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_path = os.path.join(seed_dir, "best_model.pt")
    hist_path = os.path.join(seed_dir, "history.json")

    if os.path.exists(hist_path) and os.path.exists(best_path):
        with open(hist_path) as f:
            h = json.load(f)
        print(f"\n=== {arm_name} Seed {seed} already completed (best_ep={h['best_epoch']}, ValMacroF1={h['best_val_macro_f1']:.4f}) ===")
        return best_path

    print(f"\n=== Training {arm_name} (Seed {seed}, mask_prob={cfg['mask_prob']}, eval_masked={cfg['eval_masked']}) ===")
    set_seed(seed)
    model = timm.create_model("densenet121", pretrained=True, num_classes=3, drop_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(tr_y).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_ep = 0
    no_imp = 0
    history = []
    start_ep = 1
    n_train = len(tr_x)
    g = torch.Generator().manual_seed(seed)
    val_mode = "lungs_only" if cfg["eval_masked"] else "original"

    # Mid-seed epoch-level resume if paused/interrupted
    existing_eps = sorted([f for f in os.listdir(seed_dir) if f.startswith("epoch_") and f.endswith(".pt")])
    if existing_eps:
        last_ep = int(existing_eps[-1].replace("epoch_", "").replace(".pt", ""))
        last_ckpt = torch.load(os.path.join(seed_dir, existing_eps[-1]), map_location="cpu", weights_only=False)
        model.load_state_dict(last_ckpt["model_state_dict"])
        for ep_file in existing_eps:
            ep_num = int(ep_file.replace("epoch_", "").replace(".pt", ""))
            ep_ckpt = torch.load(os.path.join(seed_dir, ep_file), map_location="cpu", weights_only=False)
            vf1 = float(ep_ckpt.get("val_macro_f1", 0.0))
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_ep = ep_num
                no_imp = 0
            else:
                no_imp += 1
            scheduler.step()
            _ = torch.randperm(n_train, generator=g)
        start_ep = last_ep + 1
        print(f"  [Resuming from Epoch {start_ep}/{MAX_EPOCHS} | best_ep={best_ep}, best_ValMacroF1={best_val_f1:.4f}]")

    for ep in range(start_ep, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=g)
        loss_sum = 0.0
        for s in range(0, n_train, BATCH_SIZE):
            idx = perm[s:s + BATCH_SIZE]
            xb = tr_x[idx].to(device, non_blocking=True)
            yb = tr_y[idx].to(device, non_blocking=True)
            if cfg["mask_prob"] >= 1.0:
                mb = tr_m[idx].to(device, non_blocking=True)
                xb = xb * mb
            elif cfg["mask_prob"] > 0.0:
                mb = tr_m[idx].to(device, non_blocking=True)
                apply_m = (torch.rand(len(xb), device=device) < cfg["mask_prob"]).view(-1, 1, 1, 1)
                xb = torch.where(apply_m, xb * mb, xb)

            imgs = apply_gpu_batch_transform(xb, is_training=True, norm_mode="imagenet")
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(yb)
        scheduler.step()

        vy, vprob = predict_with_mask_mode(model, va_x, va_m, va_y, val_mode, device)
        val_f1 = float(f1_score(vy, np.argmax(vprob, axis=1), average="macro", zero_division=0))
        dt = time.time() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        print(f"  Epoch {ep:02d}/{MAX_EPOCHS} | Loss={loss_sum/n_train:.4f} | ValMacroF1={val_f1:.4f} | PeakVRAM={peak_mb:.0f} MB | {dt:.1f}s")

        torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": val_f1, "seed": seed},
                   os.path.join(seed_dir, f"epoch_{ep:02d}.pt"))
        history.append({"epoch": ep, "train_loss": loss_sum / n_train, "val_macro_f1": val_f1, "peak_vram_mb": peak_mb, "time_s": dt})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_ep = ep
            no_imp = 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": val_f1, "seed": seed}, best_path)
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                print(f"  Early stopping at epoch {ep} (best epoch {best_ep}, ValMacroF1={best_val_f1:.4f})")
                break

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    with open(hist_path, "w") as f:
        json.dump({"arm": arm_name, "seed": seed, "best_epoch": best_ep, "best_val_macro_f1": best_val_f1, "peak_vram_mb": peak_vram_mb, "history": history}, f, indent=2)
    return best_path


def evaluate_arm(arm_name: str, cfg: dict, device: torch.device):
    default_mode = "lungs_only" if cfg["eval_masked"] else "original"
    eval_data = {
        "internal_test": load_split_with_masks("internal_test", False),
        "cqx_test": load_split_with_masks("cqx_test", True),
        "adult_ext_dedup": load_split_with_masks("adult_ext_dedup", False),
        "adult_ext_full": load_split_with_masks("adult_ext_full", False),
        "legacy_ext_dedup_clean": load_split_with_masks("legacy_ext_dedup_clean", False),
        "legacy_ext_full": load_split_with_masks("legacy_ext_full", False),
    }

    eval_specs = [
        ("Internal_Test_4828", "internal_test", default_mode, None),
        ("Internal_Test_LungsOnly_4828", "internal_test", "lungs_only", None),
        ("Internal_Test_BgOnly_4828", "internal_test", "background_only", None),
        ("CQX_Test_1242", "cqx_test", default_mode, None),
        ("Adult_Ext_Dedup_65", "adult_ext_dedup", default_mode, None),
        ("Adult_Ext_Full_135", "adult_ext_full", default_mode, None),
        ("Pediatric_Stress_Dedup_708", "legacy_ext_dedup_clean", default_mode, lambda y: y != 2),
        ("Pediatric_Stress_Full_809", "legacy_ext_full", default_mode, lambda y: y != 2),
    ]

    seed_rows, pc_rows = [], []
    for seed in SEEDS:
        ckpt_path = os.path.join(CKPT_BASE, f"phase3_{arm_name}", f"seed_{seed}", "best_model.pt")
        model = timm.create_model("densenet121", pretrained=False, num_classes=3)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        for dname, sp_key, mode, mask_fn in eval_specs:
            x_u8, m_u8, y_t = eval_data[sp_key]
            yt, yprob = predict_with_mask_mode(model, x_u8, m_u8, y_t, mode, device)
            if mask_fn is not None:
                m = mask_fn(yt)
                yt_e, yp_e = yt[m], yprob[m]
            else:
                yt_e, yp_e = yt, yprob

            res = evaluate_probs(yt_e, yp_e, n_boot=2000, seed=BOOT_SEED)
            mf1, mf1_lo, mf1_hi = res["macro_f1"]
            ece, ece_lo, ece_hi = res["ece"]
            cn_auc, cn_lo, cn_hi = res["covid_vs_normal_auc"]
            cov_auc = res["per_class"]["COVID-19"]["auc"]
            fcov, fcov_lo, fcov_hi, k_fcov, n_ncov = res["false_covid_rate"]

            seed_rows.append({
                "arm": arm_name, "seed": seed, "dataset": dname, "eval_mode": mode, "n": res["n"],
                "macro_f1": mf1, "macro_f1_ci95_lo": mf1_lo, "macro_f1_ci95_hi": mf1_hi,
                "ece": ece, "ece_ci95_lo": ece_lo, "ece_ci95_hi": ece_hi,
                "covid_vs_normal_auc": cn_auc, "cn_auc_ci95_lo": cn_lo, "cn_auc_ci95_hi": cn_hi,
                "covid_ovr_auc": cov_auc,
                "false_covid_rate": fcov, "fcov_wilson_lo": fcov_lo, "fcov_wilson_hi": fcov_hi,
                "false_covid_k": k_fcov, "non_covid_n": n_ncov,
            })
            for cname, cdict in res["per_class"].items():
                pc_rows.append({"arm": arm_name, "seed": seed, "dataset": dname, "class": cname, **cdict})

    seed_df = pd.DataFrame(seed_rows)
    pc_df = pd.DataFrame(pc_rows)
    seed_df.to_csv(os.path.join(METRIC_DIR, f"phase3_{arm_name}_per_seed.csv"), index=False)
    pc_df.to_csv(os.path.join(METRIC_DIR, f"phase3_{arm_name}_per_class.csv"), index=False)

    print(f"\n--- Summary for {arm_name} ---")
    for dname, grp in seed_df.groupby("dataset", sort=False):
        print(f"  [{dname}] Macro-F1={grp['macro_f1'].mean():.4f}±{grp['macro_f1'].std(ddof=1):.4f} | "
              f"CN-AUC={grp['covid_vs_normal_auc'].mean():.4f}±{grp['covid_vs_normal_auc'].std(ddof=1):.4f} | "
              f"COV-OvR-AUC={grp['covid_ovr_auc'].mean():.4f}±{grp['covid_ovr_auc'].std(ddof=1):.4f} | "
              f"FalseCOVID={100*grp['false_covid_rate'].mean():.2f}±{100*grp['false_covid_rate'].std(ddof=1):.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["arm_c_p10", "arm_c_no_cqx", "arm_c_p05", "arm_b_confounded"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 3 Training & Eval on {device} | Arms: {args.arms} ===")

    tr_c_x, tr_c_m, tr_c_y = load_split_with_masks("train_clean", False)
    va_c_x, va_c_m, va_c_y = load_split_with_masks("val_clean", False)
    cq_tr_x, cq_tr_m, cq_tr_y = load_split_with_masks("cqx_train", True)
    cq_va_x, cq_va_m, cq_va_y = load_split_with_masks("cqx_val", True)

    for arm_name in args.arms:
        cfg = ARM_CONFIGS[arm_name]
        if cfg["use_cqx"]:
            tr_x = torch.cat([tr_c_x, cq_tr_x], dim=0)
            tr_m = torch.cat([tr_c_m, cq_tr_m], dim=0)
            tr_y = torch.cat([tr_c_y, cq_tr_y], dim=0)
            va_x = torch.cat([va_c_x, cq_va_x], dim=0)
            va_m = torch.cat([va_c_m, cq_va_m], dim=0)
            va_y = torch.cat([va_c_y, cq_va_y], dim=0)
        else:
            tr_x, tr_m, tr_y = tr_c_x, tr_c_m, tr_c_y
            va_x, va_m, va_y = va_c_x, va_c_m, va_c_y

        for seed in SEEDS:
            train_arm_seed(arm_name, cfg, seed, device, tr_x, tr_m, tr_y, va_x, va_m, va_y)
        evaluate_arm(arm_name, cfg, device)


if __name__ == "__main__":
    main()
