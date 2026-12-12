import os
import sys
import time
import math
import hashlib
import json
import gc
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
import timm
import faiss

# Ensure local path
sys.path.insert(0, r"D:\ClinFusionAI")

class LetterboxTransform:
    def __init__(self, size=(224, 224)):
        self.size = size

    def __call__(self, img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        w, h = img.size
        target_w, target_h = self.size
        scale = min(target_w / w, target_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img_resized = img.resize((nw, nh), Image.BICUBIC)
        
        # Letterbox with black padding
        canvas = Image.new('RGB', (target_w, target_h), (0, 0, 0))
        pad_x = (target_w - nw) // 2
        pad_y = (target_h - nh) // 2
        canvas.paste(img_resized, (pad_x, pad_y))
        
        # ImageNet normalization
        tensor = T.functional.to_tensor(canvas)
        tensor = T.functional.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return tensor

class ManifestDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform or LetterboxTransform()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row['file_path']
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224), (0, 0, 0))
        t = self.transform(img)
        return t, row['harmonized_class_name'], row['source_dataset'], str(row.get('patient_id', 'Unknown'))

def extract_spatial_descriptor(tensor_batch):
    # tensor_batch: (B, 3, 224, 224)
    B = tensor_batch.shape[0]
    gray = tensor_batch[:, 0, :, :] # (B, 224, 224)
    
    down = torch.nn.functional.adaptive_avg_pool2d(gray.unsqueeze(1), (8, 8)).squeeze(1).reshape(B, 64)
    
    half = 112
    q1 = gray[:, :half, :half]
    q2 = gray[:, :half, half:]
    q3 = gray[:, half:, :half]
    q4 = gray[:, half:, half:]
    
    hist_list = []
    for q in [q1, q2, q3, q4]:
        q_flat = q.reshape(B, -1)
        q_clamped = torch.clamp((q_flat + 2.5) / 5.0, 0.0, 0.999)
        bins = (q_clamped * 16).long()
        hists = torch.zeros(B, 16, device=tensor_batch.device)
        for b in range(16):
            hists[:, b] = (bins == b).float().mean(dim=1)
        hist_list.append(hists)
    hists_all = torch.cat(hist_list, dim=1) # (B, 64)
    
    down_std = torch.nn.functional.adaptive_avg_pool2d((gray.unsqueeze(1))**2, (8, 8)).squeeze(1).reshape(B, 64) - down**2
    extra = torch.cat([down, hists_all, down_std, torch.abs(down)], dim=1)[:, :256]
    
    norms = torch.norm(extra, p=2, dim=1, keepdim=True)
    norms[norms == 0] = 1e-10
    return (extra / norms).cpu().numpy()

def run_visual_retrieval_benchmark():
    print("=" * 70)
    print("TASK B: VISUAL IMAGE RETRIEVAL EVALUATION")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute Device: {device}")
    
    train_manifest = r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\train_manifest.csv"
    test_manifest = r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests\test_manifest.csv"
    
    train_df = pd.read_csv(train_manifest)
    test_df = pd.read_csv(test_manifest)
    
    # Stratified gallery of 6,000 clean training images (2,000 Normal, 2,000 Pneumonia, 2,000 COVID)
    # to maintain strict class balance and zero VRAM exhaustion
    rng = np.random.RandomState(42)
    balanced_gallery = []
    for c in ['Normal', 'Non-COVID Pneumonia', 'COVID-19']:
        c_sub = train_df[train_df['harmonized_class_name'] == c]
        n_sel = min(len(c_sub), 2000)
        balanced_gallery.append(c_sub.sample(n=n_sel, random_state=42))
    gallery_df = pd.concat(balanced_gallery).reset_index(drop=True)
    
    # Stratified evaluation query set of 600 internal test images (200 Normal, 200 Pneumonia, 200 COVID)
    eval_queries = []
    for c in ['Normal', 'Non-COVID Pneumonia', 'COVID-19']:
        c_sub = test_df[test_df['harmonized_class_name'] == c]
        n_sel = min(len(c_sub), 200)
        eval_queries.append(c_sub.sample(n=n_sel, random_state=42))
    query_df = pd.concat(eval_queries).reset_index(drop=True)
    
    print(f"Gallery Size: {len(gallery_df)} clean training radiographs")
    print(f"Gallery Class Distribution: {gallery_df['harmonized_class_name'].value_counts().to_dict()}")
    print(f"Evaluation Query Set Size: {len(query_df)} internal test radiographs")
    print(f"Query Class Distribution: {query_df['harmonized_class_name'].value_counts().to_dict()}")
    
    gallery_loader = DataLoader(ManifestDataset(gallery_df), batch_size=64, shuffle=False, num_workers=0)
    query_loader = DataLoader(ManifestDataset(query_df), batch_size=64, shuffle=False, num_workers=0)
    
    # Extract metadata
    gallery_labels = gallery_df['harmonized_class_name'].values
    gallery_sources = gallery_df['source_dataset'].values
    gallery_patients = gallery_df['patient_id'].astype(str).values
    
    query_labels = query_df['harmonized_class_name'].values
    query_sources = query_df['source_dataset'].values
    query_patients = query_df['patient_id'].astype(str).values
    
    # --- 1. Swin-Tiny Extraction ---
    print("\n--- Model 1: Frozen Swin-Tiny (Audited, 768-D) ---")
    swin_ckpt_path = r"D:\ClinFusionAI\experiments\phase2_2_corrective_training\checkpoints\swin_tiny\arm2_seed123\best_model.pth"
    swin_model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=3)
    ckpt = torch.load(swin_ckpt_path, map_location='cpu')
    sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    swin_model.load_state_dict(sd)
    swin_model.to(device).eval()
    
    g_swin_list, q_swin_list = [], []
    with torch.no_grad():
        for imgs, _, _, _ in gallery_loader:
            imgs = imgs.to(device)
            feat = swin_model.forward_features(imgs)
            emb = swin_model.forward_head(feat, pre_logits=True)
            norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            g_swin_list.append(norm.cpu().numpy())
            
        for imgs, _, _, _ in query_loader:
            imgs = imgs.to(device)
            feat = swin_model.forward_features(imgs)
            emb = swin_model.forward_head(feat, pre_logits=True)
            norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            q_swin_list.append(norm.cpu().numpy())
            
    gallery_swin = np.vstack(g_swin_list).astype(np.float32)
    query_swin = np.vstack(q_swin_list).astype(np.float32)
    print("Swin-Tiny embeddings extracted successfully!")
    
    del swin_model, ckpt, sd
    torch.cuda.empty_cache()
    gc.collect()
    
    # --- 2. DenseNet121 Extraction ---
    print("\n--- Model 2: Frozen DenseNet121 (Audited, 1024-D) ---")
    dn_ckpt_path = r"D:\ClinFusionAI\experiments\phase2_3_four_model_baselines\checkpoints\densenet121\arm2_seed456\best_model.pt"
    dn_model = models.densenet121(weights=None)
    dn_model.classifier = nn.Linear(1024, 3)
    ckpt_dn = torch.load(dn_ckpt_path, map_location='cpu')
    sd_dn = ckpt_dn['model_state_dict'] if 'model_state_dict' in ckpt_dn else ckpt_dn
    dn_model.load_state_dict(sd_dn)
    dn_model.classifier = nn.Identity()
    dn_model.to(device).eval()
    
    g_dn_list, q_dn_list = [], []
    with torch.no_grad():
        for imgs, _, _, _ in gallery_loader:
            imgs = imgs.to(device)
            emb = dn_model(imgs)
            norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            g_dn_list.append(norm.cpu().numpy())
            
        for imgs, _, _, _ in query_loader:
            imgs = imgs.to(device)
            emb = dn_model(imgs)
            norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            q_dn_list.append(norm.cpu().numpy())
            
    gallery_dn = np.vstack(g_dn_list).astype(np.float32)
    query_dn = np.vstack(q_dn_list).astype(np.float32)
    print("DenseNet121 embeddings extracted successfully!")
    
    del dn_model, ckpt_dn, sd_dn
    torch.cuda.empty_cache()
    gc.collect()
    
    # --- 3. Spatial Intensity Baseline ---
    print("\n--- Model 3: Spatial Intensity Descriptor Baseline (256-D) ---")
    g_desc_list, q_desc_list = [], []
    with torch.no_grad():
        for imgs, _, _, _ in gallery_loader:
            imgs = imgs.to(device)
            g_desc_list.append(extract_spatial_descriptor(imgs))
            
        for imgs, _, _, _ in query_loader:
            imgs = imgs.to(device)
            q_desc_list.append(extract_spatial_descriptor(imgs))
            
    gallery_desc = np.vstack(g_desc_list).astype(np.float32)
    query_desc = np.vstack(q_desc_list).astype(np.float32)
    print("Spatial descriptor baseline extracted successfully!")
    
    # Save indices to disk
    idx_dir = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\indices"
    os.makedirs(idx_dir, exist_ok=True)
    
    index_swin = faiss.IndexFlatIP(768)
    index_swin.add(gallery_swin)
    faiss.write_index(index_swin, os.path.join(idx_dir, "swin_gallery.index"))
    
    index_dn = faiss.IndexFlatIP(1024)
    index_dn.add(gallery_dn)
    faiss.write_index(index_dn, os.path.join(idx_dir, "dn_gallery.index"))
    
    index_desc = faiss.IndexFlatIP(256)
    index_desc.add(gallery_desc)
    faiss.write_index(index_desc, os.path.join(idx_dir, "desc_gallery.index"))
    
    # Benchmark Evaluation
    approaches = {
        'Frozen Swin-Tiny (Audited, 768-D)': (index_swin, query_swin),
        'Frozen DenseNet121 (Audited, 1024-D)': (index_dn, query_dn),
        'Spatial Intensity Descriptor Baseline (256-D)': (index_desc, query_desc)
    }
    
    metrics_summary = []
    sample_retrieval_records = []
    
    for app_name, (faiss_idx, q_embs) in approaches.items():
        print(f"\nComputing retrieval metrics for: {app_name}...")
        t0 = time.perf_counter()
        distances, indices = faiss_idx.search(q_embs, 10)
        t_search = (time.perf_counter() - t0) * 1000.0 / len(q_embs)
        
        prec_1, prec_3, prec_5, prec_10 = [], [], [], []
        mrrs, maps, ndcgs_5, ndcgs_10 = [], [], [], []
        source_same_prec1, source_same_prec5 = [], []
        patient_leakage_matches = 0
        
        for q_idx in range(len(q_embs)):
            q_label = query_labels[q_idx]
            q_src = query_sources[q_idx]
            q_pat = query_patients[q_idx]
            
            ret_indices = indices[q_idx]
            ret_labels = gallery_labels[ret_indices]
            ret_sources = gallery_sources[ret_indices]
            ret_patients = gallery_patients[ret_indices]
            
            if q_pat != 'Unknown' and q_pat != '':
                patient_hits = sum(1 for p in ret_patients if p == q_pat)
                patient_leakage_matches += patient_hits
                
            rel_binary = (ret_labels == q_label).astype(float)
            
            prec_1.append(rel_binary[0])
            prec_3.append(np.mean(rel_binary[:3]))
            prec_5.append(np.mean(rel_binary[:5]))
            prec_10.append(np.mean(rel_binary[:10]))
            
            first_hit = np.where(rel_binary == 1.0)[0]
            mrrs.append(1.0 / (first_hit[0] + 1) if len(first_hit) > 0 else 0.0)
            
            hits = 0
            prec_sum = 0.0
            for r_idx, is_rel in enumerate(rel_binary):
                if is_rel == 1.0:
                    hits += 1
                    prec_sum += hits / (r_idx + 1)
            maps.append(prec_sum / max(1, hits))
            
            dcg5 = np.sum([rel_binary[r] / math.log2(r + 2) for r in range(5)])
            idcg5 = np.sum([1.0 / math.log2(r + 2) for r in range(5)])
            ndcgs_5.append(dcg5 / idcg5)
            
            dcg10 = np.sum([rel_binary[r] / math.log2(r + 2) for r in range(10)])
            idcg10 = np.sum([1.0 / math.log2(r + 2) for r in range(10)])
            ndcgs_10.append(dcg10 / idcg10)
            
            source_same_prec1.append(1.0 if ret_sources[0] == q_src else 0.0)
            source_same_prec5.append(np.mean(ret_sources[:5] == q_src))
            
            if q_idx < 20 and 'Swin' in app_name:
                sample_retrieval_records.append({
                    'query_idx': q_idx,
                    'query_class': q_label,
                    'query_source': q_src,
                    'top1_retrieved_class': ret_labels[0],
                    'top1_retrieved_source': ret_sources[0],
                    'top1_similarity': float(distances[q_idx, 0]),
                    'top5_retrieved_classes': "; ".join(ret_labels[:5]),
                    'top5_class_precision': float(np.mean(rel_binary[:5])),
                    'top5_source_match_rate': float(np.mean(ret_sources[:5] == q_src))
                })
                
        metrics_summary.append({
            'approach': app_name,
            'embedding_dim': q_embs.shape[1],
            'gallery_size': len(gallery_labels),
            'query_count': len(q_embs),
            'search_latency_ms_per_query': t_search,
            'same_class_precision@1': np.mean(prec_1),
            'same_class_precision@3': np.mean(prec_3),
            'same_class_precision@5': np.mean(prec_5),
            'same_class_precision@10': np.mean(prec_10),
            'same_class_mrr': np.mean(mrrs),
            'same_class_map': np.mean(maps),
            'same_class_ndcg@5': np.mean(ndcgs_5),
            'same_class_ndcg@10': np.mean(ndcgs_10),
            'same_source_match_precision@1': np.mean(source_same_prec1),
            'same_source_match_precision@5': np.mean(source_same_prec5),
            'verified_patient_leakage_events': patient_leakage_matches
        })
        
    res_df = pd.DataFrame(metrics_summary)
    sample_df = pd.DataFrame(sample_retrieval_records)
    
    out_dir = r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\metrics"
    res_df.to_csv(f"{out_dir}\\visual_retrieval_metrics.csv", index=False)
    res_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval_metrics.csv", index=False)
    sample_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_retrieval_rag\visual_retrieval\examples\retrieval_qualitative_cases.csv", index=False)
    
    print("\n--- VISUAL RETRIEVAL BENCHMARK SUMMARY ---")
    print(res_df.to_string())

if __name__ == '__main__':
    run_visual_retrieval_benchmark()
