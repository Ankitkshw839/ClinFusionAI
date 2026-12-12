import os
import sys
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import pydicom
from torchvision import transforms

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.retrieval.faiss_index import ImageRetrievalIndex

def load_raw_image(image_path):
    if image_path.lower().endswith('.dcm'):
        dcm = pydicom.dcmread(image_path)
        px = dcm.pixel_array
        if px.max() > 0:
            px = (px / px.max() * 255.0).astype(np.uint8)
        else:
            px = px.astype(np.uint8)
        return Image.fromarray(px).convert('RGB')
    else:
        return Image.open(image_path).convert('RGB')

def create_retrieval_composite(query_meta, top_k_results, output_path):
    # Dimensions
    img_size = 224
    header_h = 40
    padding = 10
    
    # K matches + 1 query
    k = len(top_k_results)
    total_w = (k + 1) * img_size + (k + 2) * padding
    total_h = img_size + header_h + padding * 2
    
    composite = Image.new('RGB', (total_w, total_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(composite)
    
    # 1. Draw Query Image
    q_img = load_raw_image(query_meta['image_path']).resize((img_size, img_size))
    x_offset = padding
    y_offset = header_h + padding
    
    composite.paste(q_img, (x_offset, y_offset))
    draw.text((x_offset, padding), "QUERY IMAGE", fill=(0, 0, 0))
    draw.text((x_offset, padding + 15), f"Label: {query_meta['label']}", fill=(0, 0, 0))
    draw.rectangle([x_offset, y_offset, x_offset+img_size, y_offset+img_size], outline='blue', width=3)
    
    x_offset += img_size + padding
    
    # 2. Draw Retrieved Matches
    for i, res in enumerate(top_k_results):
        r_meta = res['meta']
        score = res['score']
        
        r_img = load_raw_image(r_meta['image_path']).resize((img_size, img_size))
        composite.paste(r_img, (x_offset, y_offset))
        
        draw.text((x_offset, padding), f"Rank {i+1}", fill=(0, 0, 0))
        draw.text((x_offset, padding + 15), f"Sim: {score:.3f}", fill=(0, 0, 0))
        
        color = 'green' if r_meta['label'] == query_meta['label'] else 'red'
        draw.text((x_offset, padding + 30), f"L: {r_meta['label']}", fill=color)
        
        draw.rectangle([x_offset, y_offset, x_offset+img_size, y_offset+img_size], outline=color, width=3)
        
        x_offset += img_size + padding
        
    composite.save(output_path)

def main():
    print("=" * 70)
    print("PHASE 5: TESTING CHEST X-RAY RETRIEVAL")
    print("=" * 70)
    
    output_dir = r"D:\ClinFusionAI\outputs\retrieval"
    os.makedirs(output_dir, exist_ok=True)
    
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    checkpoint_path = r"D:\ClinFusionAI\checkpoints\best_model.pth"
    vector_db_dir = r"D:\ClinFusionAI\vector_db"
    
    index_path = os.path.join(vector_db_dir, "cxr_faiss.index")
    meta_path = os.path.join(vector_db_dir, "cxr_metadata.json")
    
    # Load metadata and pick a few test images
    df = pd.read_csv(metadata_csv)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    # Sample 5 query images: 2 Normal, 2 Pneumonia, 1 COVID-19
    sample_queries = pd.concat([
        test_df[test_df['label'] == 'Normal'].sample(2, random_state=42),
        test_df[test_df['label'] == 'Pneumonia'].sample(2, random_state=42),
        test_df[test_df['label'].isin(['COVID-19', 'COVID', 'TB'])].sample(1, random_state=42)
    ]).reset_index(drop=True)
    
    print(f"Loaded {len(sample_queries)} query images from test split.")
    
    # Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Loading Swin-Tiny checkpoint...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if (isinstance(ckpt, dict) and 'model_state_dict' in ckpt) else ckpt
    
    model = ClinFusionModel(model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load FAISS Index
    print("Loading FAISS Index...")
    index = ImageRetrievalIndex(dimension=768, index_path=index_path, meta_path=meta_path)
    print(f"Index loaded with {len(index)} total images.")
    
    # Evaluation
    latency_records = []
    
    for idx, row in sample_queries.iterrows():
        print(f"\nQuery {idx+1}/{len(sample_queries)}: {row['label']} (Patient: {row['patient_id']})")
        
        # 1. Preprocess
        raw_img = load_raw_image(row['image_path'])
        input_tensor = eval_transform(raw_img).unsqueeze(0).to(device)
        
        # 2. Extract Embedding
        start_time = time.perf_counter()
        
        with torch.no_grad():
            features = model.backbone.forward_features(input_tensor)
            query_emb = model.backbone.forward_head(features, pre_logits=True).cpu().numpy()
            
        # 3. Query FAISS
        exclude_id = row['patient_id']
        top_k_results = index.query(query_emb, top_k=5, exclude_patient_id=exclude_id)
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        latency_records.append(latency_ms)
        
        print(f"  Retrieval completed in {latency_ms:.2f} ms")
        
        for r_idx, res in enumerate(top_k_results):
            rmeta = res['meta']
            print(f"    Rank {r_idx+1}: Sim={res['score']:.4f} | Label={rmeta['label']} | Source={rmeta['source_dataset']} | Patient={rmeta['patient_id']}")
            
        # 4. Generate visual composite
        query_meta = {'label': row['label'], 'image_path': row['image_path'], 'patient_id': row['patient_id']}
        out_path = os.path.join(output_dir, f"retrieval_query_{idx+1}_{row['label']}.png")
        create_retrieval_composite(query_meta, top_k_results, out_path)
        print(f"  Saved composite to: {out_path}")
        
    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION COMPLETE")
    print(f"Average Retrieval Latency (Model + FAISS): {np.mean(latency_records):.2f} ms")
    print(f"FAISS RAM Memory/Storage Size: ~ {os.path.getsize(index_path) / (1024*1024):.2f} MB")
    print("=" * 70)

if __name__ == "__main__":
    main()
