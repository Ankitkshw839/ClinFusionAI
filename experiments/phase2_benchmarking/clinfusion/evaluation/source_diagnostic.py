import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from clinfusion.models.architectures import ModelRegistry
from clinfusion.evaluation.metrics import plot_and_save_confusion_matrix

def run_source_diagnostic_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
    preprocessing_arm: str = "arm2",
    output_dir: str = "experiments/phase2_benchmarking/results/source_diagnostics"
) -> dict:
    """
    Source-Classification Diagnostic Pipeline.
    Evaluates how effectively an adversarial observer can distinguish dataset source
    (RSNA vs COVID-19 Radiography vs Cohen et al. vs Hawking32) after applying a given preprocessing arm.
    Lower source accuracy indicates superior domain invariant standardization!
    """
    os.makedirs(output_dir, exist_ok=True)
    sources = sorted(train_df['source_dataset'].unique())
    source_to_id = {s: i for i, s in enumerate(sources)}
    
    # 1. Image-based deep source classification (ResNet-18 diagnostic probe)
    pipeline = XRayPreprocessingPipeline(arm=preprocessing_arm, target_size=224, is_training=False)
    
    # Balanced stratified subsample for fast diagnostic probe
    sub_train = train_df.groupby('source_dataset', group_keys=False).apply(lambda x: x.sample(min(len(x), 800), random_state=42)).reset_index(drop=True)
    sub_test = test_df.groupby('source_dataset', group_keys=False).apply(lambda x: x.sample(min(len(x), 300), random_state=42)).reset_index(drop=True)
    
    train_ds = ClinFusionDataset(sub_train, pipeline=pipeline, task="source", source_to_id=source_to_id)
    test_ds = ClinFusionDataset(sub_test, pipeline=pipeline, task="source", source_to_id=source_to_id)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    
    diagnostic_model = ModelRegistry.create_model("efficientnet_b0", num_classes=len(sources), pretrained=True)
    diagnostic_model = diagnostic_model.to(device)
    
    optimizer = torch.optim.AdamW(diagnostic_model.parameters(), lr=1e-4)
    criterion = torch.nn.CrossEntropyLoss()
    
    print(f"Training Diagnostic Source Classifier on [{preprocessing_arm}] for 2 epochs...")
    diagnostic_model.train()
    for ep in range(2):
        for imgs, src_lbls, _ in train_loader:
            imgs, src_lbls = imgs.to(device), src_lbls.to(device)
            optimizer.zero_grad()
            out = diagnostic_model(imgs)
            loss = criterion(out, src_lbls)
            loss.backward()
            optimizer.step()
            
    # Evaluate
    diagnostic_model.eval()
    all_preds, all_targs = [], []
    with torch.no_grad():
        for imgs, src_lbls, _ in test_loader:
            imgs = imgs.to(device)
            out = diagnostic_model(imgs)
            preds = torch.argmax(out, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targs.extend(src_lbls.numpy())
            
    y_true = np.array(all_targs)
    y_pred = np.array(all_preds)
    
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(sources))))
    
    cm_path = os.path.join(output_dir, f"source_cm_{preprocessing_arm}.png")
    plot_and_save_confusion_matrix(
        cm,
        class_names=sources,
        output_path=cm_path,
        title=f"Source Classification Diagnostic [{preprocessing_arm.upper()}] (Acc={acc*100:.1f}%)"
    )
    
    report = {
        "preprocessing_arm": preprocessing_arm,
        "source_accuracy": acc,
        "sources": sources,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_path": cm_path
    }
    
    json_path = os.path.join(output_dir, f"source_diagnostic_{preprocessing_arm}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"Source Diagnostic [{preprocessing_arm}]: Accuracy = {acc*100:.2f}% (Saved to {json_path})")
    return report
