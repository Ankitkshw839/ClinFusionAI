import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image

def run_preprocessing_risk_assessment():
    print("=== CLIN FUSION AI: PHASE 1.6 - PREPROCESSING RISK ASSESSMENT ===")
    
    base_dir = r"D:\ClinFusionAI"
    manifests_dir = os.path.join(base_dir, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    results_dir = os.path.join(base_dir, "experiments", "phase1_6_independent_verification", "results")
    viz_dir = os.path.join(base_dir, "experiments", "phase1_6_independent_verification", "visualizations")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    train_path = os.path.join(manifests_dir, "train_manifest.csv")
    df_train = pd.read_csv(train_path)
    
    # -------------------------------------------------------------------------
    # 1. Native Aspect Ratio and Dimension Diversity Audit
    # -------------------------------------------------------------------------
    print("\n[1/3] Auditing Native Image Aspect Ratios and Resolutions...")
    df_train['aspect_ratio'] = df_train['width'] / np.maximum(df_train['height'], 1)
    
    aspect_stats = df_train.groupby('source_dataset')['aspect_ratio'].agg(['count', 'min', 'mean', 'max', 'std'])
    print("Aspect Ratio Distribution by Source:")
    print(aspect_stats)
    
    dim_stats = df_train.groupby('source_dataset')[['width', 'height']].agg(['min', 'median', 'max'])
    print("\nNative Dimensions (Width / Height) by Source:")
    print(dim_stats)
    
    # -------------------------------------------------------------------------
    # 2. Risk Matrix Formulation
    # -------------------------------------------------------------------------
    print("\n[2/3] Constructing Preprocessing Risk Matrix...")
    risk_matrix = [
        {
            'technique': 'Direct Naive Resize (Squashing to 224x224)',
            'clinical_risk_level': 'HIGH',
            'mechanism_of_harm': 'Distorts cardiothoracic ratio and anatomical shape for non-square images (e.g. Cohen aspect ratio 0.61 - 1.56). Altered geometry degrades diagnostic feature extraction.',
            'mitigation_strategy': 'Aspect-ratio preserving letterbox padding (padding to square canvas before downsampling).'
        },
        {
            'technique': 'Bilinear vs Bicubic Downsampling',
            'clinical_risk_level': 'MODERATE',
            'mechanism_of_harm': 'Aggressive downsampling from 1024x1024 (RSNA) to 224x224 blurs subtle ground-glass opacities and fine reticular patterns characteristic of early COVID-19.',
            'mitigation_strategy': 'Use anti-aliased Bicubic downsampling. Evaluate higher input resolution (384x384 or 512x512) for Swin-Tiny in Phase 2.'
        },
        {
            'technique': 'Contrast Limited Adaptive Histogram Equalization (CLAHE)',
            'clinical_risk_level': 'MODERATE',
            'mechanism_of_harm': 'Aggressive clip limits (>3.0) amplify high-frequency background noise, enhance peripheral burn-in text markers, and can create artificial halo artifacts around ribs and diaphragms.',
            'mitigation_strategy': 'Constrain clip limit to 1.5 - 2.0 with an 8x8 tile grid. Apply CLAHE exclusively to luminance channel without saturating bone or air intensities.'
        },
        {
            'technique': 'Global Min-Max Normalization (0 to 1)',
            'clinical_risk_level': 'HIGH',
            'mechanism_of_harm': 'Sensitive to extreme outlier pixels (e.g. radiopaque anatomical markers, lead markers, pacemakers, burn-in labels). Compresses dynamic range of actual lung parenchyma.',
            'mitigation_strategy': 'Apply robust 1st - 99th percentile intensity clipping before normalization, or standardize using z-score normalization.'
        },
        {
            'technique': 'ImageNet Z-Score Normalization',
            'clinical_risk_level': 'LOW',
            'mechanism_of_harm': 'Mismatch with pretrained RGB domain mean/std; however, necessary for transfer learning convergence with pretrained backbones.',
            'mitigation_strategy': 'Standard practice for ImageNet pretrained Swin/EfficientNet weights; retain ImageNet mean/std after single-to-three channel grayscale replication.'
        }
    ]
    df_risk = pd.DataFrame(risk_matrix)
    risk_csv = os.path.join(results_dir, "preprocessing_risk_matrix.csv")
    df_risk.to_csv(risk_csv, index=False)
    
    # -------------------------------------------------------------------------
    # 3. Controlled Preprocessing Protocol for Phase 2
    # -------------------------------------------------------------------------
    print("\n[3/3] Defining Controlled Preprocessing Experimentation Protocol...")
    protocol_json = os.path.join(results_dir, "recommended_preprocessing_experiments.json")
    protocol = {
        'protocol_name': 'ClinFusion AI Controlled Preprocessing Benchmarking',
        'preservation_rule': 'Zero modification to raw image archives. All transformations applied on-the-fly via PyTorch Dataset / DataLoader pipelines.',
        'experiment_arms': [
            {
                'arm_id': 'ARM_1_BASELINE',
                'description': 'Direct resize (224x224) + ImageNet Z-Score Normalization (Reference baseline)',
                'resize_method': 'Bilinear direct resize',
                'canvas_padding': False,
                'clahe': False,
                'percentile_clipping': False
            },
            {
                'arm_id': 'ARM_2_ASPECT_PRESERVED',
                'description': 'Aspect-ratio preserving letterbox padding to square + Bicubic resize (224x224) + ImageNet Z-Score',
                'resize_method': 'Bicubic with black letterboxing',
                'canvas_padding': True,
                'clahe': False,
                'percentile_clipping': False
            },
            {
                'arm_id': 'ARM_3_CLAHE_ENHANCED',
                'description': 'Aspect-preserving letterboxing + Conservative CLAHE (clip=2.0, tile=8x8) + ImageNet Z-Score',
                'resize_method': 'Bicubic with black letterboxing',
                'canvas_padding': True,
                'clahe': True,
                'clahe_clip_limit': 2.0,
                'clahe_tile_grid': [8, 8],
                'percentile_clipping': False
            },
            {
                'arm_id': 'ARM_4_ROBUST_PERCENTILE_CLAHE',
                'description': '1st-99th Percentile clipping + Aspect-preserving letterbox + CLAHE (clip=2.0) + ImageNet Z-Score',
                'resize_method': 'Bicubic with black letterboxing',
                'canvas_padding': True,
                'clahe': True,
                'clahe_clip_limit': 2.0,
                'clahe_tile_grid': [8, 8],
                'percentile_clipping': True,
                'percentile_bounds': [1.0, 99.0]
            }
        ]
    }
    with open(protocol_json, 'w') as f:
        json.dump(protocol, f, indent=2)
        
    print(f"Saved Preprocessing Risk Matrix to: {risk_csv}")
    print(f"Saved Recommended Preprocessing Experiments to: {protocol_json}")

if __name__ == "__main__":
    run_preprocessing_risk_assessment()
