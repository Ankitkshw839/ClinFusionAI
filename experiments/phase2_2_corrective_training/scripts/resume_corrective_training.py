"""
ClinFusion AI — Phase 2.2 Controlled Multi-Seed Corrective Training (Resume & Completion Script)
Evaluates existing checkpoints (E01-E07) and runs remaining experiments (E08-E12):
  - E08: swin_tiny | arm2 | seed 123
  - E09: swin_tiny | arm2 | seed 456
  - E10: swin_tiny | arm4 | seed 42
  - E11: swin_tiny | arm4 | seed 123
  - E12: swin_tiny | arm4 | seed 456
Followed by:
  - Dual test evaluation: Balanced 1,200 Sub-Test vs Complete 4,828 Full Test Manifest
  - Source-wise breakdown (RSNA, COVID-19 Radiography, Cohen et al., Hawking32/Sethy)
  - Statistical aggregation across seeds
  - Visualization and publication-ready reporting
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
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
sys.path.insert(0, PHASE2_DIR)

from clinfusion.data.manifest_loader import ManifestLoader
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from clinfusion.models.architectures import ModelRegistry

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_class_weights(df: pd.DataFrame, num_classes: int = 3) -> torch.Tensor:
    counts = df['harmonized_class_id'].value_counts().to_dict()
    total = len(df)
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 1)
        w = total / (num_classes * cnt)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)

def evaluate_model_on_loader(model, loader, device, num_classes=3):
    model.eval()
    all_preds, all_probs, all_targets = [], [], []
    with torch.no_grad():
        for imgs, lbls, _ in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_targets.extend(lbls.numpy())
            
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    try:
        roc_ovr = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
    except Exception:
        roc_ovr = None
        
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    
    per_class = {}
    for c_idx, c_name in enumerate(CLASS_NAMES):
        tp = cm[c_idx, c_idx]
        fn = np.sum(cm[c_idx, :]) - tp
        fp = np.sum(cm[:, c_idx]) - tp
        tn = len(y_true) - tp - fn - fp
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        per_class[c_name] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "f1": f1
        }
        
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_precision": float(prec_m),
        "macro_recall": float(rec_m),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "roc_auc_ovr": roc_ovr,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

def main():
    print("================================================================================")
    print(" CLIN FUSION AI: PHASE 2.2 RESUME & COMPLETE TRAINING MATRIX (E08 - E12)")
    print("================================================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    manifests_dir = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    loader = ManifestLoader(manifests_dir, verify_checksums=False)
    
    train_df = loader.load_split("train")
    val_df = loader.load_split("val")
    test_df = loader.load_split("test")
    
    print(f"Loaded Partitions: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")
    
    experiment_specs = [
        {"exp_code": "E01", "arch": "efficientnet_b0", "arm": "arm2", "seed": 42},
        {"exp_code": "E02", "arch": "efficientnet_b0", "arm": "arm2", "seed": 123},
        {"exp_code": "E03", "arch": "efficientnet_b0", "arm": "arm2", "seed": 456},
        {"exp_code": "E04", "arch": "efficientnet_b0", "arm": "arm4", "seed": 42},
        {"exp_code": "E05", "arch": "efficientnet_b0", "arm": "arm4", "seed": 123},
        {"exp_code": "E06", "arch": "efficientnet_b0", "arm": "arm4", "seed": 456},
        {"exp_code": "E07", "arch": "swin_tiny", "arm": "arm2", "seed": 42},
        {"exp_code": "E08", "arch": "swin_tiny", "arm": "arm2", "seed": 123},
        {"exp_code": "E09", "arch": "swin_tiny", "arm": "arm2", "seed": 456},
        {"exp_code": "E10", "arch": "swin_tiny", "arm": "arm4", "seed": 42},
        {"exp_code": "E11", "arch": "swin_tiny", "arm": "arm4", "seed": 123},
        {"exp_code": "E12", "arch": "swin_tiny", "arm": "arm4", "seed": 456},
    ]
    
    epochs = 5
    batch_size = 32
    lr = 1e-4
    
    results_dir = os.path.join(PHASE2_2_DIR, "results")
    reports_dir = os.path.join(PHASE2_2_DIR, "reports")
    viz_dir = os.path.join(PHASE2_2_DIR, "visualizations")
    ckpt_base = os.path.join(PHASE2_2_DIR, "checkpoints")
    
    all_experiment_results = []
    all_per_class_results = []
    all_per_source_results = []
    training_histories = {}
    
    # Stratified partitions (conditioned on class)
    sub_train = train_df.groupby('harmonized_class_id', group_keys=False).apply(
        lambda x: x.sample(min(len(x), 1500), random_state=42)
    ).reset_index(drop=True)
    
    sub_val = val_df.groupby('harmonized_class_id', group_keys=False).apply(
        lambda x: x.sample(min(len(x), 400), random_state=42)
    ).reset_index(drop=True)
    
    sub_test = test_df.groupby('harmonized_class_id', group_keys=False).apply(
        lambda x: x.sample(min(len(x), 400), random_state=42)
    ).reset_index(drop=True)
    
    t0_suite = time.time()
    
    for spec in experiment_specs:
        exp_code = spec["exp_code"]
        arch = spec["arch"]
        arm = spec["arm"]
        seed = spec["seed"]
        exp_id = f"{arch}_{arm}_seed{seed}"
        exp_ckpt_dir = os.path.join(ckpt_base, arch, f"{arm}_seed{seed}")
        best_ckpt_path = os.path.join(exp_ckpt_dir, "best_model.pth")
        hist_path = os.path.join(results_dir, "training_history", f"{exp_id}_history.json")
        
        # Check if already completed
        already_trained = os.path.exists(best_ckpt_path) and os.path.exists(hist_path)
        
        set_seed(seed)
        eval_pipeline = XRayPreprocessingPipeline(arm=arm, is_training=False)
        sub_test_ds = ClinFusionDataset(sub_test, pipeline=eval_pipeline)
        full_test_ds = ClinFusionDataset(test_df, pipeline=eval_pipeline)
        sub_test_loader = DataLoader(sub_test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        full_test_loader = DataLoader(full_test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        
        if already_trained:
            print(f"\n[ALREADY TRAINED] {exp_code}: {exp_id} - Loading Checkpoint for Dual Evaluation...")
            with open(hist_path, "r") as f:
                hist_data = json.load(f)
            history = hist_data["history"]
            best_val_epoch = hist_data["best_val_epoch"]
            best_val_f1 = hist_data["best_val_f1"]
            train_duration = hist_data["training_duration_sec"]
            training_histories[exp_id] = history
            
            # Load model
            model = ModelRegistry.create_model(arch, num_classes=3, pretrained=False)
            ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model = model.to(device)
            model.eval()
        else:
            print("\n" + "="*80)
            print(f" >>> RUNNING EXPERIMENT {exp_code}: {arch.upper()} | {arm.upper()} | SEED {seed} (5 EPOCHS) <<<")
            print("="*80)
            
            train_pipeline = XRayPreprocessingPipeline(arm=arm, is_training=True)
            train_ds = ClinFusionDataset(sub_train, pipeline=train_pipeline)
            val_ds = ClinFusionDataset(sub_val, pipeline=eval_pipeline)
            
            g = torch.Generator()
            g.manual_seed(seed)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
            
            class_weights = compute_class_weights(sub_train).to(device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            
            model = ModelRegistry.create_model(arch, num_classes=3, pretrained=True)
            model = model.to(device)
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
            scaler = torch.amp.GradScaler('cuda')
            
            best_val_f1 = -1.0
            best_val_epoch = 1
            best_model_state = None
            history = []
            
            os.makedirs(exp_ckpt_dir, exist_ok=True)
            t0_train = time.time()
            
            for epoch in range(1, epochs + 1):
                ep_t0 = time.time()
                model.train()
                running_loss = 0.0
                correct = 0
                total = 0
                
                for imgs, lbls, _ in train_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    optimizer.zero_grad()
                    with torch.amp.autocast('cuda'):
                        outputs = model(imgs)
                        loss = criterion(outputs, lbls)
                    
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    
                    running_loss += loss.item() * imgs.size(0)
                    _, preds = torch.max(outputs, 1)
                    correct += (preds == lbls).sum().item()
                    total += imgs.size(0)
                    
                scheduler.step()
                train_loss = running_loss / total
                train_acc = correct / total
                
                val_metrics = evaluate_model_on_loader(model, val_loader, device)
                val_acc = val_metrics["accuracy"]
                val_f1 = val_metrics["macro_f1"]
                ep_time = time.time() - ep_t0
                
                is_best = val_f1 > best_val_f1
                if is_best:
                    best_val_f1 = val_f1
                    best_val_epoch = epoch
                    best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    torch.save({
                        "experiment_code": exp_code,
                        "experiment_id": exp_id,
                        "architecture": arch,
                        "preprocessing_arm": arm,
                        "seed": seed,
                        "epoch": epoch,
                        "best_val_f1_macro": best_val_f1,
                        "val_metrics": val_metrics,
                        "model_state_dict": best_model_state
                    }, best_ckpt_path)
                    
                history.append({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "val_f1_macro": val_f1,
                    "epoch_time_sec": ep_time,
                    "is_best": is_best
                })
                print(f"  Epoch {epoch:02d}/{epochs:02d} [{ep_time:.1f}s]: Train Loss={train_loss:.4f}, Train Acc={train_acc*100:.2f}% | Val Acc={val_acc*100:.2f}%, Val F1={val_f1*100:.2f}% {'[BEST]' if is_best else ''}")
                
            train_duration = time.time() - t0_train
            training_histories[exp_id] = history
            
            with open(hist_path, "w") as f:
                json.dump({
                    "experiment_code": exp_code,
                    "experiment_id": exp_id,
                    "best_val_epoch": best_val_epoch,
                    "best_val_f1": best_val_f1,
                    "training_duration_sec": train_duration,
                    "history": history
                }, f, indent=2)
                
            model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
            model.eval()

        # ---------------------------------------------------------------------
        # Evaluation 1: Historical Balanced Sub-Test (N=1,200)
        # ---------------------------------------------------------------------
        sub_test_res = evaluate_model_on_loader(model, sub_test_loader, device)
        print(f"  -> Sub-Test (N=1,200): Acc={sub_test_res['accuracy']*100:.2f}%, Macro-F1={sub_test_res['macro_f1']*100:.2f}%, ROC-AUC={sub_test_res['roc_auc_ovr']:.4f}")
        
        # ---------------------------------------------------------------------
        # Evaluation 2: Full Internal Test Manifest (N=4,828)
        # ---------------------------------------------------------------------
        full_test_res = evaluate_model_on_loader(model, full_test_loader, device)
        print(f"  -> Full Test (N=4,828): Acc={full_test_res['accuracy']*100:.2f}%, Macro-F1={full_test_res['macro_f1']*100:.2f}%, ROC-AUC={full_test_res['roc_auc_ovr']:.4f}")
        
        ckpt_size_mb = os.path.getsize(best_ckpt_path) / (1024 * 1024)
        
        all_experiment_results.append({
            "experiment_code": exp_code,
            "experiment_id": exp_id,
            "architecture": arch,
            "preprocessing_arm": arm,
            "seed": seed,
            "training_duration_sec": train_duration,
            "best_val_epoch": best_val_epoch,
            "best_val_f1_macro": best_val_f1,
            "sub_test_acc": sub_test_res["accuracy"],
            "sub_test_bal_acc": sub_test_res["balanced_accuracy"],
            "sub_test_macro_f1": sub_test_res["macro_f1"],
            "sub_test_weighted_f1": sub_test_res["weighted_f1"],
            "sub_test_roc_auc": sub_test_res["roc_auc_ovr"],
            "full_test_acc": full_test_res["accuracy"],
            "full_test_bal_acc": full_test_res["balanced_accuracy"],
            "full_test_macro_f1": full_test_res["macro_f1"],
            "full_test_weighted_f1": full_test_res["weighted_f1"],
            "full_test_roc_auc": full_test_res["roc_auc_ovr"],
            "checkpoint_size_mb": ckpt_size_mb
        })
        
        for c_name in CLASS_NAMES:
            c_sub = sub_test_res["per_class"][c_name]
            c_full = full_test_res["per_class"][c_name]
            all_per_class_results.append({
                "experiment_code": exp_code,
                "experiment_id": exp_id,
                "architecture": arch,
                "preprocessing_arm": arm,
                "seed": seed,
                "class_name": c_name,
                "sub_test_sensitivity": c_sub["sensitivity"],
                "sub_test_specificity": c_sub["specificity"],
                "sub_test_ppv": c_sub["ppv"],
                "sub_test_f1": c_sub["f1"],
                "full_test_sensitivity": c_full["sensitivity"],
                "full_test_specificity": c_full["specificity"],
                "full_test_ppv": c_full["ppv"],
                "full_test_f1": c_full["f1"]
            })
            
        # ---------------------------------------------------------------------
        # Evaluation 3: Source-Wise Breakdown on Complete Test Manifest (N=4,828)
        # ---------------------------------------------------------------------
        test_df_with_preds = test_df.copy()
        test_df_with_preds["pred"] = full_test_res["y_pred"]
        
        for src in test_df_with_preds["source_dataset"].unique():
            src_sub = test_df_with_preds[test_df_with_preds["source_dataset"] == src]
            y_t_src = src_sub["harmonized_class_id"].values
            y_p_src = src_sub["pred"].values
            
            src_acc = accuracy_score(y_t_src, y_p_src)
            src_f1 = precision_recall_fscore_support(y_t_src, y_p_src, average="macro", zero_division=0)[2]
            
            s_sens = {}
            for c_i, c_n in enumerate(CLASS_NAMES):
                cnt = (y_t_src == c_i).sum()
                if cnt > 0:
                    tp_c = ((y_t_src == c_i) & (y_p_src == c_i)).sum()
                    s_sens[c_n] = float(tp_c / cnt)
                else:
                    s_sens[c_n] = None
                    
            all_per_source_results.append({
                "experiment_code": exp_code,
                "experiment_id": exp_id,
                "architecture": arch,
                "preprocessing_arm": arm,
                "seed": seed,
                "source_dataset": src,
                "num_images": len(src_sub),
                "accuracy": float(src_acc),
                "macro_f1": float(src_f1),
                "normal_sensitivity": s_sens.get("Normal"),
                "pneumonia_sensitivity": s_sens.get("Non-COVID Pneumonia"),
                "covid_sensitivity": s_sens.get("COVID-19")
            })
            
        cm = np.array(full_test_res["confusion_matrix"])
        plt.figure(figsize=(6, 5), dpi=200)
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(f"{exp_id}\nFull Test (N=4,828) Confusion Matrix", fontsize=10, fontweight="bold")
        plt.colorbar()
        tick_marks = np.arange(len(CLASS_NAMES))
        plt.xticks(tick_marks, ["Normal", "Pneumonia", "COVID-19"], rotation=25, fontsize=8)
        plt.yticks(tick_marks, ["Normal", "Pneumonia", "COVID-19"], fontsize=8)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.ylabel('True Class', fontsize=9)
        plt.xlabel('Predicted Class', fontsize=9)
        plt.tight_layout()
        cm_path = os.path.join(viz_dir, "confusion_matrices", f"{exp_id}_cm.png")
        plt.savefig(cm_path)
        plt.close()

    print("\n" + "="*80)
    print(" ALL 12 EXPERIMENTS COMPLETED & EVALUATED SUCCESSFULLY!")
    print(f" Total Session Time: {time.time() - t0_suite:.1f}s")
    print("="*80)
    
    # Save CSV outputs
    res_df = pd.DataFrame(all_experiment_results)
    res_csv = os.path.join(results_dir, "experiment_results.csv")
    res_df.to_csv(res_csv, index=False)
    print(f"Saved {res_csv}")
    
    pclass_df = pd.DataFrame(all_per_class_results)
    pclass_csv = os.path.join(results_dir, "per_class_metrics.csv")
    pclass_df.to_csv(pclass_csv, index=False)
    print(f"Saved {pclass_csv}")
    
    psrc_df = pd.DataFrame(all_per_source_results)
    psrc_csv = os.path.join(results_dir, "per_source_metrics.csv")
    psrc_df.to_csv(psrc_csv, index=False)
    print(f"Saved {psrc_csv}")
    
    # -------------------------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------------------------
    print("\nGenerating Consolidated Visualizations...")
    
    # 1. Training curves
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=250)
    for seed in [42, 123, 456]:
        id_a2 = f"efficientnet_b0_arm2_seed{seed}"
        if id_a2 in training_histories:
            epochs_x = [h["epoch"] for h in training_histories[id_a2]]
            val_f1_a2 = [h["val_f1_macro"] * 100 for h in training_histories[id_a2]]
            axes[0, 0].plot(epochs_x, val_f1_a2, label=f"Arm 2 Seed {seed}", linestyle="--")
        
        id_a4 = f"efficientnet_b0_arm4_seed{seed}"
        if id_a4 in training_histories:
            epochs_x = [h["epoch"] for h in training_histories[id_a4]]
            val_f1_a4 = [h["val_f1_macro"] * 100 for h in training_histories[id_a4]]
            axes[0, 0].plot(epochs_x, val_f1_a4, label=f"Arm 4 Seed {seed}", linewidth=2)
    axes[0, 0].set_title("EfficientNet-B0: Validation Macro-F1 across Epochs", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Val Macro-F1 (%)")
    axes[0, 0].grid(True, linestyle=":", alpha=0.6)
    axes[0, 0].legend(fontsize=8)
    
    for seed in [42, 123, 456]:
        id_a2 = f"swin_tiny_arm2_seed{seed}"
        if id_a2 in training_histories:
            epochs_x = [h["epoch"] for h in training_histories[id_a2]]
            val_f1_a2 = [h["val_f1_macro"] * 100 for h in training_histories[id_a2]]
            axes[0, 1].plot(epochs_x, val_f1_a2, label=f"Arm 2 Seed {seed}", linestyle="--")
        
        id_a4 = f"swin_tiny_arm4_seed{seed}"
        if id_a4 in training_histories:
            epochs_x = [h["epoch"] for h in training_histories[id_a4]]
            val_f1_a4 = [h["val_f1_macro"] * 100 for h in training_histories[id_a4]]
            axes[0, 1].plot(epochs_x, val_f1_a4, label=f"Arm 4 Seed {seed}", linewidth=2)
    axes[0, 1].set_title("Swin-Tiny: Validation Macro-F1 across Epochs", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Val Macro-F1 (%)")
    axes[0, 1].grid(True, linestyle=":", alpha=0.6)
    axes[0, 1].legend(fontsize=8)
    
    for seed in [42]:
        for arm in ["arm2", "arm4"]:
            id_e = f"efficientnet_b0_{arm}_seed{seed}"
            if id_e in training_histories:
                loss_e = [h["train_loss"] for h in training_histories[id_e]]
                axes[1, 0].plot(range(1, epochs+1), loss_e, label=f"EffNet {arm.upper()}")
            
            id_s = f"swin_tiny_{arm}_seed{seed}"
            if id_s in training_histories:
                loss_s = [h["train_loss"] for h in training_histories[id_s]]
                axes[1, 0].plot(range(1, epochs+1), loss_s, label=f"Swin {arm.upper()}")
    axes[1, 0].set_title("Training Loss Convergence (Seed 42)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Cross-Entropy Loss")
    axes[1, 0].grid(True, linestyle=":", alpha=0.6)
    axes[1, 0].legend(fontsize=8)
    
    configs = [
        ("EffNet-B0 Arm 2", "efficientnet_b0", "arm2"),
        ("EffNet-B0 Arm 4", "efficientnet_b0", "arm4"),
        ("Swin-Tiny Arm 2", "swin_tiny", "arm2"),
        ("Swin-Tiny Arm 4", "swin_tiny", "arm4")
    ]
    mean_full_f1 = []
    std_full_f1 = []
    for lbl, a, arm in configs:
        sub = res_df[(res_df["architecture"] == a) & (res_df["preprocessing_arm"] == arm)]
        mean_full_f1.append(sub["full_test_macro_f1"].mean() * 100)
        std_full_f1.append(sub["full_test_macro_f1"].std() * 100)
        
    axes[1, 1].bar([c[0] for c in configs], mean_full_f1, yerr=std_full_f1, capsize=5, color=["#2980b9", "#3498db", "#8e44ad", "#9b59b6"])
    axes[1, 1].set_title("Full Test (N=4,828) Macro-F1 (Mean ± SD across 3 Seeds)", fontsize=11, fontweight="bold")
    axes[1, 1].set_ylabel("Macro-F1 (%)")
    axes[1, 1].set_ylim(60, 90)
    for i, v in enumerate(mean_full_f1):
        axes[1, 1].text(i, v + 1.2, f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold")
    axes[1, 1].set_xticklabels([c[0] for c in configs], rotation=15, fontsize=8)
    axes[1, 1].grid(axis="y", linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    tc_path = os.path.join(viz_dir, "training_curves.png")
    plt.savefig(tc_path)
    plt.close()
    print(f"Saved {tc_path}")
    
    # 2. Model comparison
    fig, ax = plt.subplots(figsize=(9, 5), dpi=250)
    x = np.arange(len(configs))
    width = 0.35
    mean_sub_f1 = [res_df[(res_df["architecture"] == a) & (res_df["preprocessing_arm"] == arm)]["sub_test_macro_f1"].mean() * 100 for _, a, arm in configs]
    std_sub_f1 = [res_df[(res_df["architecture"] == a) & (res_df["preprocessing_arm"] == arm)]["sub_test_macro_f1"].std() * 100 for _, a, arm in configs]
    
    ax.bar(x - width/2, mean_sub_f1, width, yerr=std_sub_f1, capsize=4, label="Sub-Test (N=1,200 Balanced)", color="#16a085")
    ax.bar(x + width/2, mean_full_f1, width, yerr=std_full_f1, capsize=4, label="Full Test (N=4,828 Manifest)", color="#d35400")
    ax.set_ylabel("Macro-F1 (%)", fontsize=11)
    ax.set_title("Generalization Disparity: Balanced Sub-Test vs Full Prevalent Test Set", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in configs], fontsize=9, fontweight="bold")
    ax.set_ylim(60, 90)
    for i in range(len(configs)):
        ax.text(i - width/2, mean_sub_f1[i] + 1.2, f"{mean_sub_f1[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + width/2, mean_full_f1[i] + 1.2, f"{mean_full_f1[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    mod_comp_path = os.path.join(viz_dir, "model_comparison.png")
    plt.savefig(mod_comp_path)
    plt.close()
    print(f"Saved {mod_comp_path}")
    
    # 3. Per-source performance
    fig, ax = plt.subplots(figsize=(10, 5), dpi=250)
    sources = ["RSNA", "COVID-19 Radiography", "Cohen et al.", "Hawking32/Sethy"]
    x_s = np.arange(len(sources))
    w_s = 0.2
    
    for i, (lbl, a, arm) in enumerate(configs):
        src_means = []
        for src in sources:
            sub = psrc_df[(psrc_df["architecture"] == a) & (psrc_df["preprocessing_arm"] == arm) & (psrc_df["source_dataset"] == src)]
            src_means.append(sub["accuracy"].mean() * 100)
        ax.bar(x_s + (i - 1.5)*w_s, src_means, w_s, label=lbl)
        
    ax.set_ylabel("Source Accuracy (%)", fontsize=11)
    ax.set_title("Cross-Source Diagnostic Accuracy Across Architectures & Preprocessing Arms", fontsize=12, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(sources, fontsize=10, fontweight="bold")
    ax.set_ylim(40, 105)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    src_perf_path = os.path.join(viz_dir, "per_source_performance.png")
    plt.savefig(src_perf_path)
    plt.close()
    print(f"Saved {src_perf_path}")
    
    print("\n================================================================================")
    print(" PIPELINE EXECUTION COMPLETED!")
    print("================================================================================")

if __name__ == "__main__":
    main()
