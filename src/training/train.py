import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import argparse

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.data.dataset import get_dataloaders
from src.training.trainer import Trainer
import pandas as pd
import numpy as np

def calculate_class_weights(train_df):
    class_counts = train_df['label'].value_counts()
    
    # We mapped Normal=0, Pneumonia=1, COVID-19=2
    c0 = class_counts.get('Normal', 1)
    c1 = class_counts.get('Pneumonia', 1)
    c2 = class_counts.get('COVID-19', class_counts.get('COVID', class_counts.get('TB', 1)))
    
    total = c0 + c1 + c2
    
    # Inverse frequency weights
    w0 = total / (3.0 * c0)
    w1 = total / (3.0 * c1)
    w2 = total / (3.0 * c2)
    
    weights = torch.tensor([w0, w1, w2], dtype=torch.float32)
    print("\n--- Actual Class Weights Calculated from Train Split ---")
    print(f"Normal (0): {w0:.4f} (Count: {c0})")
    print(f"Pneumonia (1): {w1:.4f} (Count: {c1})")
    print(f"COVID-19 (2): {w2:.4f} (Count: {c2})")
    print("------------------------------------------------------\n")
    return weights

def main():
    parser = argparse.ArgumentParser(description="ClinFusion AI Training")
    parser.add_argument(
        '--model',
        type=str,
        default='swin_tiny_patch4_window7_224',
        choices=[
            'swin_tiny_patch4_window7_224', 'swin_tiny', 'swin',
            'densenet121', 'densenet',
            'resnet50', 'resnet',
            'efficientnet_b0', 'efficientnet', 'effnet'
        ],
        help="Classification backbone architecture to train."
    )
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--sanity_run', action='store_true', help='Run as a sanity check')
    
    args = parser.parse_args()
    
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    checkpoints_dir = r"D:\ClinFusionAI\checkpoints"
    log_dir = r"D:\ClinFusionAI\logs"
    
    # 1. Data
    print(f"Loading data from {metadata_csv}...")
    train_loader, val_loader, _, train_df = get_dataloaders(
        metadata_csv, 
        batch_size=args.batch_size, 
        num_workers=0
    )
    
    # 2. Weights
    class_weights = calculate_class_weights(train_df)
    
    # 3. Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = ClinFusionModel(model_name=args.model, num_classes=3, pretrained=True)
    
    # 4. Training components
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    
    # 5. Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        checkpoints_dir=checkpoints_dir,
        log_dir=log_dir
    )
    
    # 6. Fit
    trainer.fit(num_epochs=args.epochs, is_sanity_run=args.sanity_run)

if __name__ == "__main__":
    main()
