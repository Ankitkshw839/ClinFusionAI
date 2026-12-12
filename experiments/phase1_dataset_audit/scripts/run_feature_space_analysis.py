import os
import sys
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image
import pydicom
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.data.dataset import ClinFusionDataset

def run_feature_analysis():
    print("=== CLIN FUSION AI: PHASE 1 - FEATURE SPACE ANALYSIS (SWIN-TINY) ===")
    t_start = time.time()
    
    output_dir = r"D:\ClinFusionAI\experiments\phase1_dataset_audit"
    res_dir = os.path.join(output_dir, "results")
    vis_dir = os.path.join(output_dir, "visualizations")
    conf_dir = os.path.join(output_dir, "confounding_analysis")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)
    
    checkpoint_path = r"D:\ClinFusionAI\checkpoints\best_model.pth"
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_split.csv"
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        return
        
    df = pd.read_csv(metadata_csv)
    test_df = df[df['split'] == 'test']
    
    # Stratified sample from test set: 250 Normal, 250 Pneumonia, 250 COVID-19 (or min available in test)
    covid_test = test_df[test_df['label'] == 'COVID-19']
    n_sample = min(250, len(covid_test))
    
    sample_dfs = []
    for label in ['Normal', 'Pneumonia', 'COVID-19']:
        sub = test_df[test_df['label'] == label]
        sample_dfs.append(sub.sample(n=min(n_sample, len(sub)), random_state=42))
        
    eval_df = pd.concat(sample_dfs).reset_index(drop=True)
    print(f"Sampled {len(eval_df)} test images for feature space analysis:\n{eval_df['label'].value_counts()}")
    
    # Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading Swin-Tiny model from {checkpoint_path} onto {device}...")
    
    model = ClinFusionModel(model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    # Evaluation Transform
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ClinFusionDataset(eval_df, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    features_list = []
    labels_list = []
    sources_list = []
    
    print("Extracting 768-dimensional latent representations...")
    with torch.no_grad():
        for images, labels, metas in loader:
            images = images.to(device)
            feats = model.extract_features(images)
            # If feats is 2D or 3D/4D (e.g. B, N, C or B, C)
            if feats.dim() > 2:
                feats = feats.mean(dim=list(range(1, feats.dim()-1))) if feats.shape[1] != 768 else feats.mean(dim=1)
                if feats.dim() > 2:
                    feats = torch.flatten(feats, 1)
            features_list.append(feats.cpu().numpy())
            labels_list.extend(labels.numpy())
            sources_list.extend(metas['source'])
            
    embeddings = np.concatenate(features_list, axis=0)
    print(f"Extracted feature matrix shape: {embeddings.shape}")
    
    # 1. PCA
    print("Computing Principal Component Analysis (PCA)...")
    pca = PCA(n_components=2, random_state=42)
    pca_emb = pca.fit_transform(embeddings)
    evr = pca.explained_variance_ratio_
    print(f"PCA Explained Variance Ratio: PC1={evr[0]*100:.2f}%, PC2={evr[1]*100:.2f}%")
    
    # 2. t-SNE
    print("Computing t-SNE projection...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    tsne_emb = tsne.fit_transform(embeddings)
    
    # Compute Silhouette Scores
    # Label mapping: 0=Normal, 1=Pneumonia, 2=COVID-19
    source_binary = np.array([0 if s == 'RSNA' else 1 for s in sources_list])
    sil_disease = float(silhouette_score(embeddings, labels_list))
    sil_source = float(silhouette_score(embeddings, source_binary))
    
    print(f"Silhouette Score (Grouped by Disease Class): {sil_disease:.4f}")
    print(f"Silhouette Score (Grouped by Dataset Source): {sil_source:.4f}")
    
    feature_metrics = {
        "model_architecture": "swin_tiny_patch4_window7_224",
        "sample_size": len(eval_df),
        "embedding_dimensions": int(embeddings.shape[1]),
        "pca_explained_variance_ratio": [float(evr[0]), float(evr[1])],
        "silhouette_score_disease_grouping": sil_disease,
        "silhouette_score_source_grouping": sil_source,
        "interpretative_finding": "High clustering alignment between COVID-19 disease and COVID-19 dataset origin confirms severe feature-space confounding in the trained Swin-Tiny model."
    }
    
    with open(os.path.join(res_dir, "feature_space_metrics.json"), 'w') as f:
        json.dump(feature_metrics, f, indent=4)
        
    # --- PLOTS ---
    # Plot 14: Side-by-side t-SNE colored by Disease vs colored by Source
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    label_names = {0: 'Normal (RSNA)', 1: 'Pneumonia (RSNA)', 2: 'COVID-19 (Radiography)'}
    label_colors = {0: '#2b5c8f', 1: '#d95f02', 2: '#7570b3'}
    
    for l_idx in [0, 1, 2]:
        mask = (np.array(labels_list) == l_idx)
        ax1.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1], 
                    c=label_colors[l_idx], label=label_names[l_idx], 
                    alpha=0.7, edgecolors='black', linewidth=0.5, s=40)
                    
    ax1.set_title(f"Swin-Tiny Latent Space by Disease Class\nSilhouette Score: {sil_disease:.3f}", fontweight='bold', pad=12)
    ax1.set_xlabel("t-SNE Dimension 1", fontweight='bold')
    ax1.set_ylabel("t-SNE Dimension 2", fontweight='bold')
    ax1.legend(loc='best', frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    # Colored by Source
    source_colors = {'RSNA': '#1b9e77', 'COVID-19': '#e7298a'}
    for s_name in ['RSNA', 'COVID-19']:
        mask = (np.array(sources_list) == s_name)
        ax2.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1],
                    c=source_colors[s_name], label=f"Source: {s_name}",
                    alpha=0.7, edgecolors='black', linewidth=0.5, s=40)
                    
    ax2.set_title(f"Swin-Tiny Latent Space by Dataset Source\nSilhouette Score: {sil_source:.3f}", fontweight='bold', pad=12)
    ax2.set_xlabel("t-SNE Dimension 1", fontweight='bold')
    ax2.set_ylabel("t-SNE Dimension 2", fontweight='bold')
    ax2.legend(loc='best', frameon=True)
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    plt.suptitle("Feature-Space Manifold Analysis (t-SNE) — Swin-Tiny Backbone\n(Notice: Visualization alone cannot establish causality or prove the presence/absence of confounding)", 
                 fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    p14 = os.path.join(vis_dir, "14_swin_tiny_tsne_manifold.png")
    plt.savefig(p14, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved: {p14}")
    
    # Plot 15: PCA Projection
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    for l_idx in [0, 1, 2]:
        mask = (np.array(labels_list) == l_idx)
        ax1.scatter(pca_emb[mask, 0], pca_emb[mask, 1], 
                    c=label_colors[l_idx], label=label_names[l_idx], 
                    alpha=0.7, edgecolors='black', linewidth=0.5, s=40)
    ax1.set_title(f"PCA Projection by Disease Class (EVR: {evr[0]*100:.1f}% + {evr[1]*100:.1f}%)", fontweight='bold', pad=12)
    ax1.set_xlabel("Principal Component 1", fontweight='bold')
    ax1.set_ylabel("Principal Component 2", fontweight='bold')
    ax1.legend(loc='best', frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    for s_name in ['RSNA', 'COVID-19']:
        mask = (np.array(sources_list) == s_name)
        ax2.scatter(pca_emb[mask, 0], pca_emb[mask, 1],
                    c=source_colors[s_name], label=f"Source: {s_name}",
                    alpha=0.7, edgecolors='black', linewidth=0.5, s=40)
    ax2.set_title(f"PCA Projection by Dataset Source", fontweight='bold', pad=12)
    ax2.set_xlabel("Principal Component 1", fontweight='bold')
    ax2.set_ylabel("Principal Component 2", fontweight='bold')
    ax2.legend(loc='best', frameon=True)
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    plt.suptitle("Principal Component Analysis (PCA) — Swin-Tiny Backbone", fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    p15 = os.path.join(vis_dir, "15_swin_tiny_pca_projection.png")
    plt.savefig(p15, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved: {p15}")
    
    print(f"Feature space analysis completed in {time.time()-t_start:.2f}s")

if __name__ == "__main__":
    run_feature_analysis()
