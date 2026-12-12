import os
import sys
import time
import torch
import numpy as np
import pandas as pd
from torchvision import transforms
from torch.utils.data import DataLoader

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.data.dataset import ClinFusionDataset
from src.retrieval.faiss_index import ImageRetrievalIndex

def get_memory_usage_mb():
    import psutil
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def main():
    print("=" * 70)
    print("PHASE 5: GENERATING CHEST X-RAY RETRIEVAL EMBEDDINGS (TRAIN ONLY)")
    print("=" * 70)
    
    # 1. Paths & Directories
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    checkpoint_path = r"D:\ClinFusionAI\checkpoints\best_model.pth"
    vector_db_dir = r"D:\ClinFusionAI\vector_db"
    
    index_path = os.path.join(vector_db_dir, "cxr_faiss.index")
    meta_path = os.path.join(vector_db_dir, "cxr_metadata.json")
    
    # 2. Filter dataset strictly for TRAIN split
    print(f"Loading metadata from {metadata_csv}...")
    df = pd.read_csv(metadata_csv)
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    print(f"Total training images to index: {len(train_df)}")
    
    # 3. Model setup (Frozen, no gradients)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    print("Loading Swin-Tiny checkpoint...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if (isinstance(ckpt, dict) and 'model_state_dict' in ckpt) else ckpt
    
    model = ClinFusionModel(model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # 4. Dataloader setup
    # We use validation transform for the knowledge base because we want clean, non-augmented embeddings
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ClinFusionDataset(train_df, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # 5. Initialize FAISS index
    index = ImageRetrievalIndex(dimension=768, index_path=index_path, meta_path=meta_path)
    
    class_names = {0: "Normal", 1: "Pneumonia", 2: "COVID-19"}
    
    # 6. Extraction Loop
    start_time = time.perf_counter()
    
    print("Starting embedding extraction and indexing...")
    with torch.no_grad():
        for batch_idx, (images, labels, metas) in enumerate(loader):
            images = images.to(device)
            
            # Swin-Tiny feature extraction
            # 1. Get raw token features (B, L, C)
            features = model.backbone.forward_features(images)
            # 2. Pool into single 768-D vector (B, C)
            embeddings = model.backbone.forward_head(features, pre_logits=True)
            
            emb_np = embeddings.cpu().numpy()
            
            # Reconstruct metadata for each image in batch
            batch_meta = []
            for i in range(len(emb_np)):
                # Extract scalar values from the batched dictionary
                p_id = metas['patient_id'][i]
                label_name = class_names[labels[i].item()]
                src = metas['source'][i]
                
                # We need the original image path from the dataframe
                # batch_idx * 32 + i
                global_idx = batch_idx * 32 + i
                img_path = train_df.iloc[global_idx]['image_path']
                
                batch_meta.append({
                    'image_id': f"img_{global_idx}",
                    'patient_id': p_id,
                    'label': label_name,
                    'source_dataset': src,
                    'image_path': img_path
                })
                
            index.add_batch(emb_np, batch_meta)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(loader)} batches... ({index.index.ntotal} images indexed)")
                
    elapsed = time.perf_counter() - start_time
    
    print("\nSaving FAISS index to disk...")
    index.save()
    
    print("=" * 70)
    print("INDEXING COMPLETE")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Total images indexed: {len(index)}")
    print(f"Final RAM Usage: {get_memory_usage_mb():.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    main()
