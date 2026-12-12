"""
ClinFusion AI — Phase 2.3 Baseline Training Orchestrator
Executes the 6-experiment baseline matrix under Arm 2:
  - ResNet50: Seeds 42, 123, 456 (R50_A2_S42, R50_A2_S123, R50_A2_S456)
  - DenseNet121: Seeds 42, 123, 456 (DN121_A2_S42, DN121_A2_S123, DN121_A2_S456)
Maintains strict parity with Phase 2.2 hyperparameters, partitions, and validation-governed checkpointing.
Saves comprehensive predictions for paired statistical testing (McNemar, bootstrap CIs).
"""

import os
import sys
import json
import time
import random
import hashlib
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
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
sys.path.insert(0, PHASE2_DIR)
sys.path.insert(0, os.path.join(PHASE2_3_DIR, "scripts"))

from clinfusion.data.manifest_loader import ManifestLoader
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from models import ModelRegistry4

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_sha256(filepath: str) -> str:
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            sha.update(chunk)
    return sha.hexdigest()

def compute_class_weights(df: pd.DataFrame, num_classes: int = 3) -> torch.Tensor:
    counts = df['harmonized_class_id'].value_counts().to_dict()
    total = len(df)
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 1)
        w = total / (num_classes * cnt)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)

def evaluate_model(model, loader, device, num_classes=3):
    model.eval()
    all_preds, all_probs, all_targets, all_img_ids = [], [], [], []
    with torch.no_grad():
        for imgs, lbls, meta in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_targets.extend(lbls.numpy())
            if isinstance(meta, dict) and "image_id" in meta:
                all_img_ids.extend(meta["image_id"])
            elif isinstance(meta, list):
                all_img_ids.extend(meta)
            else:
                all_img_ids.extend([None] * len(lbls))
                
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
        "y_prob": y_prob,
        "image_ids": all_img_ids
    }

def plot_cm(cm_list, title, out_path):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=["Normal", "Pneumonia", "COVID-19"],
           yticklabels=["Normal", "Pneumonia", "COVID-19"],
           title=title,
           ylabel='True Label',
           xlabel='Predicted Label')
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    print("================================================================================")
    print(" CLIN FUSION AI: PHASE 2.3 RESNET50 & DENSENET121 BASELINE TRAINING MATRIX")
    print("================================================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    manifests_dir = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    loader = ManifestLoader(manifests_dir, verify_checksums=False)
    
    train_df = loader.load_split("train")
    val_df = loader.load_split("val")
    test_df = loader.load_split("test") # 4,828 full internal test
    
    print(f"Loaded Partitions: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")
    
    # 6-Experiment Matrix
    experiment_specs = [
        {"exp_code": "R50_S42", "arch": "resnet50", "arm": "arm2", "seed": 42},
        {"exp_code": "R50_S123", "arch": "resnet50", "arm": "arm2", "seed": 123},
        {"exp_code": "R50_S456", "arch": "resnet50", "arm": "arm2", "seed": 456},
        {"exp_code": "DN121_S42", "arch": "densenet121", "arm": "arm2", "seed": 42},
        {"exp_code": "DN121_S123", "arch": "densenet121", "arm": "arm2", "seed": 123},
        {"exp_code": "DN121_S456", "arch": "densenet121", "arm": "arm2", "seed": 456},
    ]
    
    epochs = 5
    batch_size = 32
    lr = 1e-4
    arm = "arm2"
    
    results_dir = os.path.join(PHASE2_3_DIR, "results")
    hist_dir = os.path.join(results_dir, "training_history")
    pred_dir = os.path.join(results_dir, "predictions")
    viz_dir = os.path.join(PHASE2_3_DIR, "visualizations", "confusion_matrices")
    ckpt_base = os.path.join(PHASE2_3_DIR, "checkpoints")
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(hist_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    all_experiment_results = []
    all_per_class_results = []
    all_per_source_results = []
    
    t0_suite = time.time()
    
    for spec in experiment_specs:
        exp_code = spec["exp_code"]
        arch = spec["arch"]
        seed = spec["seed"]
        exp_id = f"{arch}_{arm}_seed{seed}"
        
        print("\n" + "="*80)
        print(f" >>> RUNNING EXPERIMENT {exp_code}: {arch.upper()} | {arm.upper()} | SEED {seed} (5 EPOCHS) <<<")
        print("="*80)
        
        set_seed(seed)
        
        # Pipelines (Arm 2: Letterbox + CLAHE + ImageNet norm)
        train_pipeline = XRayPreprocessingPipeline(arm=arm, is_training=True)
        eval_pipeline = XRayPreprocessingPipeline(arm=arm, is_training=False)
        
        # Stratified subsets for controlled benchmarking (parity with Phase 2.2)
        sub_train = train_df.groupby('harmonized_class_id', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 1500), random_state=42)
        ).reset_index(drop=True)
        
        sub_val = val_df.groupby('harmonized_class_id', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 400), random_state=42)
        ).reset_index(drop=True)
        
        # Sub-test population (1200 balanced)
        sub_test = test_df.groupby('harmonized_class_id', group_keys=False).apply(
            lambda x: x.sample(min(len(x), 400), random_state=42)
        ).reset_index(drop=True)
        
        train_ds = ClinFusionDataset(sub_train, pipeline=train_pipeline)
        val_ds = ClinFusionDataset(sub_val, pipeline=eval_pipeline)
        sub_test_ds = ClinFusionDataset(sub_test, pipeline=eval_pipeline)
        full_test_ds = ClinFusionDataset(test_df, pipeline=eval_pipeline)
        
        g = torch.Generator()
        g.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        sub_test_loader = DataLoader(sub_test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        full_test_loader = DataLoader(full_test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Class weights
        class_weights = compute_class_weights(sub_train).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        # Initialize model
        model = ModelRegistry4.create_model(arch, num_classes=3, pretrained=True)
        model = model.to(device)
        
        exp_ckpt_dir = os.path.join(ckpt_base, arch, f"{arm}_seed{seed}")
        os.makedirs(exp_ckpt_dir, exist_ok=True)
        best_pt_path = os.path.join(exp_ckpt_dir, "best_model.pt")
        hist_file_path = os.path.join(hist_dir, f"{exp_id}_history.json")
        
        # Check if already trained to support seamless resumption
        if os.path.exists(best_pt_path) and os.path.exists(hist_file_path):
            print(f"Found existing trained checkpoint at {best_pt_path}, loading history and skipping training...")
            with open(hist_file_path, "r") as hf:
                hdata = json.load(hf)
                best_val_epoch = hdata.get("best_val_epoch", 1)
                best_val_f1 = hdata.get("best_val_f1", 0.0)
                train_duration = hdata.get("training_duration_sec", 0.0)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
            scaler = torch.amp.GradScaler('cuda')
            
            best_val_f1 = -1.0
            best_val_epoch = 1
            best_model_state = None
            history = []
            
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
                    correct += torch.sum(preds == lbls.data).item()
                    total += imgs.size(0)
                    
                scheduler.step()
                train_loss = running_loss / total
                train_acc = correct / total
                
                # Validation
                val_eval = evaluate_model(model, val_loader, device)
                val_f1 = val_eval["macro_f1"]
                val_acc = val_eval["accuracy"]
                ep_dur = time.time() - ep_t0
                
                is_best = val_f1 > best_val_f1
                if is_best:
                    best_val_f1 = val_f1
                    best_val_epoch = epoch
                    best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    torch.save(best_model_state, os.path.join(exp_ckpt_dir, "best_model.pt"))
                    
                print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f} | Time: {ep_dur:.1f}s {'[BEST]' if is_best else ''}", flush=True)
                
                history.append({
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                    "val_acc": float(val_acc),
                    "val_f1_macro": float(val_f1),
                    "epoch_time_sec": float(ep_dur),
                    "is_best": bool(is_best)
                })
                
            train_duration = time.time() - t0_train
            
            # Save final model
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(exp_ckpt_dir, "final_model.pt"))
            
            # Save history json
            hist_payload = {
                "experiment_code": exp_code,
                "experiment_id": exp_id,
                "architecture": arch,
                "seed": seed,
                "best_val_epoch": best_val_epoch,
                "best_val_f1": float(best_val_f1),
                "training_duration_sec": float(train_duration),
                "history": history
            }
            with open(os.path.join(hist_dir, f"{exp_id}_history.json"), "w") as f:
                json.dump(hist_payload, f, indent=2)
            
        # Checkpoint size & hash
        best_pt_path = os.path.join(exp_ckpt_dir, "best_model.pt")
        ckpt_size_mb = os.path.getsize(best_pt_path) / (1024 * 1024)
        ckpt_hash = compute_sha256(best_pt_path)
        
        # Load best model for rigorous testing
        model.load_state_dict(torch.load(best_pt_path, map_location=device, weights_only=True))
        model.to(device)
        
        print("\n--> Evaluating best checkpoint on Sub-Test (1,200 images)...", flush=True)
        sub_test_res = evaluate_model(model, sub_test_loader, device)
        print(f"Sub-Test Acc: {sub_test_res['accuracy']:.4f} | Sub-Test Bal-Acc: {sub_test_res['balanced_accuracy']:.4f} | Sub-Test Macro-F1: {sub_test_res['macro_f1']:.4f}", flush=True)
        
        print("--> Evaluating best checkpoint on Full Test Manifest (4,828 images)...", flush=True)
        full_test_res = evaluate_model(model, full_test_loader, device)
        print(f"Full-Test Acc: {full_test_res['accuracy']:.4f} | Full-Test Bal-Acc: {full_test_res['balanced_accuracy']:.4f} | Full-Test Macro-F1: {full_test_res['macro_f1']:.4f}", flush=True)
        
        # Save confusion matrix plots
        plot_cm(sub_test_res["confusion_matrix"], f"{exp_id.upper()} Sub-Test (1,200)", os.path.join(viz_dir, f"{exp_id}_sub_test_cm.png"))
        plot_cm(full_test_res["confusion_matrix"], f"{exp_id.upper()} Full-Test (4,828)", os.path.join(viz_dir, f"{exp_id}_full_test_cm.png"))
        
        # Save per-image predictions CSV for full test (enables McNemar & Bootstrap testing)
        full_pred_df = pd.DataFrame({
            "image_identifier": test_df["image_identifier"].values,
            "source_dataset": test_df["source_dataset"].values,
            "y_true": full_test_res["y_true"],
            "y_pred": full_test_res["y_pred"],
            "prob_normal": full_test_res["y_prob"][:, 0],
            "prob_pneumonia": full_test_res["y_prob"][:, 1],
            "prob_covid": full_test_res["y_prob"][:, 2]
        })
        full_pred_df.to_csv(os.path.join(pred_dir, f"{exp_id}_full_test_predictions.csv"), index=False)
        
        # Per-class metrics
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
            
        # Per-source metrics on full-test
        for source_name, src_df in full_pred_df.groupby("source_dataset"):
            src_true = src_df["y_true"].values
            src_pred = src_df["y_pred"].values
            src_acc = accuracy_score(src_true, src_pred)
            _, _, src_f1_m, _ = precision_recall_fscore_support(src_true, src_pred, average='macro', zero_division=0)
            
            # sensitivities
            sens_by_class = {}
            for c_idx, c_name in enumerate(["normal", "pneumonia", "covid"]):
                mask = (src_true == c_idx)
                if np.sum(mask) > 0:
                    sens_by_class[f"{c_name}_sensitivity"] = float(np.sum((src_true == c_idx) & (src_pred == c_idx)) / np.sum(mask))
                else:
                    sens_by_class[f"{c_name}_sensitivity"] = None
                    
            all_per_source_results.append({
                "experiment_code": exp_code,
                "experiment_id": exp_id,
                "architecture": arch,
                "preprocessing_arm": arm,
                "seed": seed,
                "source_dataset": source_name,
                "num_images": len(src_df),
                "accuracy": float(src_acc),
                "macro_f1": float(src_f1_m),
                **sens_by_class
            })
            
        # Summary row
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
            "checkpoint_size_mb": ckpt_size_mb,
            "checkpoint_sha256": ckpt_hash
        })
        
        # Save intermediate CSVs after each run
        pd.DataFrame(all_experiment_results).to_csv(os.path.join(results_dir, "resnet_densenet_experiment_results.csv"), index=False)
        pd.DataFrame(all_per_class_results).to_csv(os.path.join(results_dir, "resnet_densenet_per_class_metrics.csv"), index=False)
        pd.DataFrame(all_per_source_results).to_csv(os.path.join(results_dir, "resnet_densenet_per_source_metrics.csv"), index=False)
        print(f"[PROGRESS] Completed {exp_code} ({arch} seed {seed}) in {train_duration:.1f}s")
        
    print(f"\nAll 6 experiments completed in {(time.time() - t0_suite)/60:.2f} minutes!")

if __name__ == "__main__":
    main()
