"""
Step 2 (Pre-Phase B Single-Change Experiment):
Retrain DenseNet121 (seed=456, ImageNet init) with:
- Aspect-preserving center-crop + bicubic resize (no black letterboxing) at inference
- Random-aspect & random-padding augmentation during training
- Cleaned train/val manifests (without the 29+1 Kermany-pattern images)
Evaluates on Internal Test (4,828), External (842), Pediatric False-COVID (809), and Grad-CAM outside-lung rate.
"""

import os
import sys
import json
import time
import random
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.metrics import f1_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE3_DIR = os.path.join(BASE_DIR, "experiments", "phase3_explainability")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
CLEAN_MANIFEST_DIR = os.path.join(OUT_DIR, "manifests")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints", "densenet121_centercrop_seed456")
os.makedirs(CKPT_DIR, exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(PHASE2_3_DIR, "scripts"))
sys.path.insert(0, PHASE3_DIR)

from clinfusion.data.dataset import ClinFusionDataset, load_xray_image
from models import ModelRegistry4
from phase3_core.explainability.gradcam import BaseGradCAM

SEED = 456
BOOT_SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CenterCropAugPipeline:
    """
    Replaces black letterboxing with aspect-preserving center-crop + bicubic resize.
    In training mode, adds random-aspect (RandomResizedCrop) and random-padding augmentation.
    """
    def __init__(self, target_size: int = 224, is_training: bool = False):
        self.target_size = target_size
        self.is_training = is_training
        self.rrc = T.RandomResizedCrop(
            target_size, scale=(0.75, 1.0), ratio=(0.75, 1.35),
            interpolation=TF.InterpolationMode.BICUBIC
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "L":
            img = img.convert("L")

        if self.is_training:
            # Random padding augmentation (p=0.4) to break border-padding shortcuts
            if random.random() < 0.4:
                w, h = img.size
                pad_v = int(h * random.uniform(0.05, 0.25)) if random.random() < 0.5 else 0
                pad_h = int(w * random.uniform(0.05, 0.25)) if pad_v == 0 else 0
                fill_val = random.randint(0, 25)
                img = TF.pad(img, (pad_h, pad_v, pad_h, pad_v), fill=fill_val)

            # Random aspect-ratio crop + resize
            img_out = self.rrc(img)

            # Match existing Arm 2 geometric augs: hflip + mild rotation
            if random.random() < 0.5:
                img_out = TF.hflip(img_out)
            angle = random.uniform(-5.0, 5.0)
            img_out = TF.rotate(img_out, angle, interpolation=TF.InterpolationMode.BILINEAR)
        else:
            # Aspect-preserving center-crop to square, then bicubic resize
            w, h = img.size
            min_dim = min(w, h)
            img_sq = TF.center_crop(img, (min_dim, min_dim))
            img_out = img_sq.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)

        tensor = TF.to_tensor(img_out).repeat(3, 1, 1)
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return tensor


def compute_class_weights(df: pd.DataFrame, num_classes: int = 3) -> torch.Tensor:
    counts = df["harmonized_class_id"].value_counts().to_dict()
    total = len(df)
    weights = [total / (num_classes * counts.get(c, 1)) for c in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def predict_all(model, loader, device):
    model.eval()
    yt, yp, yprob = [], [], []
    with torch.no_grad():
        for imgs, lbls, _ in loader:
            logits = model(imgs.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            yt.extend(lbls.numpy())
            yp.extend(preds)
            yprob.extend(probs)
    return np.array(yt), np.array(yp), np.array(yprob)


def bootstrap_macro_f1(yt, yp, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    pt = float(f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0))
    boots = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        boots.append(f1_score(yt[idx], yp[idx], labels=[0, 1, 2], average="macro", zero_division=0))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Step 2: Training DenseNet121 (seed={SEED}, CenterCrop+Augs) on {device}")

    train_df = pd.read_csv(os.path.join(CLEAN_MANIFEST_DIR, "train_manifest_clean.csv"))
    val_df = pd.read_csv(os.path.join(CLEAN_MANIFEST_DIR, "val_manifest_clean.csv"))
    test_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))

    # Match Phase 2.3 stratified subset sizes (1500/class train, 400/class val)
    sub_train = train_df.groupby("harmonized_class_id", group_keys=False).apply(
        lambda x: x.sample(min(len(x), 1500), random_state=42)
    ).reset_index(drop=True)
    sub_val = val_df.groupby("harmonized_class_id", group_keys=False).apply(
        lambda x: x.sample(min(len(x), 400), random_state=42)
    ).reset_index(drop=True)

    train_pipe = CenterCropAugPipeline(target_size=224, is_training=True)
    eval_pipe = CenterCropAugPipeline(target_size=224, is_training=False)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(ClinFusionDataset(sub_train, pipeline=train_pipe), batch_size=32, shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(ClinFusionDataset(sub_val, pipeline=eval_pipe), batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(ClinFusionDataset(test_df, pipeline=eval_pipe), batch_size=32, shuffle=False, num_workers=0)
    ext_loader = DataLoader(ClinFusionDataset(ext_df, pipeline=eval_pipe), batch_size=32, shuffle=False, num_workers=0)

    model = ModelRegistry4.create_model("densenet121", num_classes=3, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(sub_train).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    best_val_f1 = -1.0
    best_ckpt = os.path.join(CKPT_DIR, "best_model.pt")

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for imgs, lbls, _ in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = criterion(logits, lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(lbls)
        scheduler.step()

        vy, vp, _ = predict_all(model, val_loader, device)
        val_f1 = f1_score(vy, vp, average="macro", zero_division=0)
        print(f"  Epoch {ep}/{epochs} | TrainLoss={loss_sum/len(sub_train):.4f} | ValMacroF1={val_f1:.4f} | {time.time()-t0:.1f}s")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_macro_f1": val_f1, "seed": SEED}, best_ckpt)

    # Load best checkpoint and evaluate
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    ty, tp, _ = predict_all(model, test_loader, device)
    int_f1, int_lo, int_hi = bootstrap_macro_f1(ty, tp, seed=BOOT_SEED)

    ey, ep_pred, _ = predict_all(model, ext_loader, device)
    ext_f1, ext_lo, ext_hi = bootstrap_macro_f1(ey, ep_pred, seed=BOOT_SEED)

    ped_mask = (ey != 2)
    ped_false_covid = float(np.mean(ep_pred[ped_mask] == 2))
    ped_false_covid_cnt = int(np.sum(ep_pred[ped_mask] == 2))
    cov_mask = (ey == 2)
    cov_sens = float(np.mean(ep_pred[cov_mask] == 2))
    cov_tp = int(np.sum(ep_pred[cov_mask] == 2))

    print(f"\nResults (DenseNet121 CenterCrop+Augs):")
    print(f"  Internal Test Macro-F1: {int_f1:.4f} [{int_lo:.4f}, {int_hi:.4f}]")
    print(f"  External Macro-F1 (N=842): {ext_f1:.4f} [{ext_lo:.4f}, {ext_hi:.4f}]")
    print(f"  Pediatric False-COVID: {ped_false_covid_cnt}/{int(ped_mask.sum())} ({100*ped_false_covid:.2f}%)")
    print(f"  Adult COVID Sensitivity: {cov_tp}/{int(cov_mask.sum())} ({100*cov_sens:.2f}%)")

    # Grad-CAM on up to 30 random pediatric false-COVID cases
    ext_df_eval = ext_df.copy()
    ext_df_eval["pred"] = ep_pred
    false_cov_df = ext_df_eval[(ext_df_eval["harmonized_class_id"] != 2) & (ext_df_eval["pred"] == 2)]
    sample_gc = false_cov_df.sample(n=min(30, len(false_cov_df)), random_state=BOOT_SEED).reset_index(drop=True)

    cam_engine = BaseGradCAM(model, model.features.denseblock4, is_swin=False)
    margin = int(0.10 * 224)
    lx0, lx1 = 0.18 * 224, 0.82 * 224
    ly0, ly1 = 0.18 * 224, 0.82 * 224

    outside_cnt = 0
    border_cnt = 0
    fig, axes = plt.subplots(5, 6, figsize=(18, 15))
    axes = axes.flatten()

    for i, row in sample_gc.iterrows():
        pil_img = load_xray_image(row["file_path"])
        tensor = eval_pipe(pil_img).unsqueeze(0).to(device)
        hm, _, conf, _ = cam_engine.generate_heatmap(tensor, target_class=2, target_size=(224, 224))
        py, px = np.unravel_index(np.argmax(hm), hm.shape)
        in_border = (px < margin) or (px >= 224 - margin) or (py < margin) or (py >= 224 - margin)
        in_lung = (lx0 <= px <= lx1) and (ly0 <= py <= ly1)
        outside = not in_lung
        if outside:
            outside_cnt += 1
        if in_border:
            border_cnt += 1

        w, h = pil_img.size
        m = min(w, h)
        bg = np.array(TF.center_crop(pil_img, (m, m)).resize((224, 224)), dtype=np.uint8)
        bg_rgb = cv2.cvtColor(bg, cv2.COLOR_GRAY2RGB)
        hm_color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(bg_rgb, 0.55, hm_color, 0.45, 0)
        axes[i].imshow(overlay)
        axes[i].plot(px, py, marker="*", color="white", markersize=9, markeredgecolor="black")
        axes[i].set_title(f"{row['image_identifier'][:14]}\np:{conf:.2f} [{'OUT' if outside else 'LUNG'}]", fontsize=8)
        axes[i].axis("off")

    for j in range(len(sample_gc), 30):
        axes[j].axis("off")
    cam_engine.remove_hooks()
    plt.suptitle("DenseNet121 (CenterCrop+Augs) — Grad-CAM on Pediatric False-COVID Cases", fontsize=14, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figures", "step2_gradcam_densenet121_centercrop.png"), dpi=180)
    plt.close()

    out_rate = outside_cnt / max(1, len(sample_gc))
    print(f"  Grad-CAM Outside-Lung Rate: {outside_cnt}/{len(sample_gc)} ({100*out_rate:.1f}%), Outer-Border: {border_cnt}/{len(sample_gc)}")

    res = {
        "model": "DenseNet121_CenterCrop_Augs",
        "seed": SEED,
        "best_val_macro_f1": float(best_val_f1),
        "internal_test_macro_f1": int_f1,
        "internal_test_ci95": [int_lo, int_hi],
        "external_macro_f1": ext_f1,
        "external_ci95": [ext_lo, ext_hi],
        "pediatric_false_covid_count": ped_false_covid_cnt,
        "pediatric_false_covid_rate": ped_false_covid,
        "adult_covid_tp": cov_tp,
        "adult_covid_sensitivity": cov_sens,
        "gradcam_n": len(sample_gc),
        "gradcam_outside_lung_count": outside_cnt,
        "gradcam_outside_lung_rate": float(out_rate),
        "gradcam_outer_border_count": border_cnt,
    }
    with open(os.path.join(OUT_DIR, "metrics", "step2_densenet_centercrop_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
