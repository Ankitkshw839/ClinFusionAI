"""
ClinFusion AI — Phase 2.2 Arm 2 Prediction Generator
Loads the saved Phase 2.2 Arm 2 best checkpoints for:
- EfficientNet-B0 (Seeds 42, 123, 456 -> E01, E02, E03)
- Swin-Tiny (Seeds 42, 123, 456 -> E07, E08, E09)
Evaluates each on the full test manifest (4,828 images) and saves per-image prediction CSVs.
This enables exact paired statistical significance testing (McNemar test, paired bootstrap CIs)
across all four architectures.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")

sys.path.insert(0, PHASE2_DIR)
sys.path.insert(0, os.path.join(PHASE2_3_DIR, "scripts"))

from clinfusion.data.manifest_loader import ManifestLoader
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from models import ModelRegistry4

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    manifests_dir = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    loader = ManifestLoader(manifests_dir, verify_checksums=False)
    test_df = loader.load_split("test")
    
    eval_pipeline = XRayPreprocessingPipeline(arm="arm2", is_training=False)
    full_test_ds = ClinFusionDataset(test_df, pipeline=eval_pipeline)
    full_test_loader = DataLoader(full_test_ds, batch_size=32, shuffle=False, num_workers=0)
    
    pred_dir = os.path.join(PHASE2_3_DIR, "results", "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    
    runs = [
        {"exp_id": "efficientnet_b0_arm2_seed42", "arch": "efficientnet_b0", "seed": 42},
        {"exp_id": "efficientnet_b0_arm2_seed123", "arch": "efficientnet_b0", "seed": 123},
        {"exp_id": "efficientnet_b0_arm2_seed456", "arch": "efficientnet_b0", "seed": 456},
        {"exp_id": "swin_tiny_arm2_seed42", "arch": "swin_tiny", "seed": 42},
        {"exp_id": "swin_tiny_arm2_seed123", "arch": "swin_tiny", "seed": 123},
        {"exp_id": "swin_tiny_arm2_seed456", "arch": "swin_tiny", "seed": 456},
    ]
    
    ckpt_base = os.path.join(PHASE2_2_DIR, "checkpoints")
    
    for r in runs:
        exp_id = r["exp_id"]
        arch = r["arch"]
        seed = r["seed"]
        out_csv = os.path.join(pred_dir, f"{exp_id}_full_test_predictions.csv")
        if os.path.exists(out_csv):
            print(f"Predictions already exist for {exp_id}, skipping.")
            continue
            
        ckpt_path = os.path.join(ckpt_base, arch, f"arm2_seed{seed}", "best_model.pth")
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(ckpt_base, arch, f"arm2_seed{seed}", "best_model.pt")
        print(f"Loading {ckpt_path}...")
        
        model = ModelRegistry4.create_model(arch, num_classes=3, pretrained=False)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        all_preds, all_probs, all_targets = [], [], []
        with torch.no_grad():
            for imgs, lbls, _ in full_test_loader:
                imgs = imgs.to(device)
                out = model(imgs)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                all_preds.extend(preds)
                all_probs.extend(probs)
                all_targets.extend(lbls.numpy())
                
        all_probs = np.array(all_probs)
        pred_df = pd.DataFrame({
            "image_identifier": test_df["image_identifier"].values,
            "source_dataset": test_df["source_dataset"].values,
            "y_true": all_targets,
            "y_pred": all_preds,
            "prob_normal": all_probs[:, 0],
            "prob_pneumonia": all_probs[:, 1],
            "prob_covid": all_probs[:, 2]
        })
        pred_df.to_csv(out_csv, index=False)
        print(f"Saved predictions for {exp_id} to {out_csv}")

if __name__ == "__main__":
    main()
