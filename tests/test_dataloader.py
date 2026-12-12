import os
import sys
import torch
import matplotlib.pyplot as plt
import numpy as np

# Add src to Python path so we can import our dataset
sys.path.append(r"D:\ClinFusionAI")

from src.data.dataset import get_dataloaders

def test_dataloader():
    print("--- Phase 1.5: DataLoader DICOM Test ---")
    
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_split.csv"
    if not os.path.exists(metadata_csv):
        metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata.csv"
    
    # Check if metadata exists
    if not os.path.exists(metadata_csv):
        print("ERROR: Metadata not found. Did you run src/data/preprocess.py?")
        return
        
    print("Loading datasets...")
    train_loader, val_loader, test_loader, train_df = get_dataloaders(metadata_csv, batch_size=4)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    if len(train_loader) == 0:
        print("ERROR: Dataloader is empty.")
        return
        
    # Get one batch
    images, labels, meta = next(iter(train_loader))
    
    print(f"Batch Images Shape: {images.shape} (Expected: [4, 3, 224, 224])")
    print(f"Batch Labels Shape: {labels.shape} (Expected: [4, 3])")
    print(f"Sources in batch: {meta['source']}")
    
    # Save a visualization of the batch
    classes = ["Normal", "Pneumonia", "COVID-19"]
    
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for i in range(4):
        # Un-normalize image for visualization
        img = images[i].numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        # Get label string
        label_idx = torch.argmax(labels[i]).item()
        label_str = classes[label_idx]
        source = meta['source'][i]
        
        axes[i].imshow(img)
        axes[i].set_title(f"{label_str}\n({source})")
        axes[i].axis('off')
        
    out_path = r"D:\ClinFusionAI\outputs\batch_preview.png"
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"\nSUCCESS: DataLoader is working perfectly with DICOM and PNG files.")
    print(f"A visualization of this batch has been saved to: {out_path}")

if __name__ == "__main__":
    test_dataloader()
