import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
import json

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.data.dataset import ClinFusionDataset
from src.xai.gradcam import ClinFusionGradCAM, create_xai_visualization
from torchvision import transforms

def main():
    print("--- Running ClinFusion AI XAI Evaluation ---")
    
    # 1. Output directory
    output_dir = r"D:\ClinFusionAI\outputs\xai"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. Metadata & Device
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    df = pd.read_csv(metadata_csv)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 3. Load trained model from checkpoint
    checkpoint_path = r"D:\ClinFusionAI\checkpoints\best_model.pth"
    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if (isinstance(ckpt, dict) and 'model_state_dict' in ckpt) else ckpt
    
    model = ClinFusionModel(model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # 4. Prepare dataset & transform
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ClinFusionDataset(test_df, transform=eval_transform)
    
    # 5. Initialize Grad-CAM for Swin-Tiny
    gradcam = ClinFusionGradCAM(model, target_layer_name='backbone.norm')
    
    # Class names mapping
    class_names = {0: "Normal", 1: "Pneumonia", 2: "COVID-19"}
    
    # 6. Scan test set to find required sample cases
    print("Scanning test set for target sample cases...")
    
    targets_to_find = [
        'correct_Normal',
        'correct_Pneumonia',
        'correct_COVID19',
        'incorrect_Pneumonia',
        'incorrect_Normal'
    ]
    
    found_samples = {}
    
    for idx in range(len(dataset)):
        img_tensor, true_label_idx, meta = dataset[idx]
        true_label = true_label_idx.item()
        
        with torch.no_grad():
            input_b = img_tensor.unsqueeze(0).to(device)
            logits = model(input_b)
            pred_idx = logits.argmax(dim=1).item()
            
        true_name = class_names[true_label]
        pred_name = class_names[pred_idx]
        is_correct = (true_label == pred_idx)
        
        case_key = None
        if is_correct:
            if true_label == 0 and 'correct_Normal' not in found_samples:
                case_key = 'correct_Normal'
            elif true_label == 1 and 'correct_Pneumonia' not in found_samples:
                case_key = 'correct_Pneumonia'
            elif true_label == 2 and 'correct_COVID19' not in found_samples:
                case_key = 'correct_COVID19'
        else:
            if true_label == 1 and 'incorrect_Pneumonia' not in found_samples:
                case_key = 'incorrect_Pneumonia'
            elif true_label == 0 and 'incorrect_Normal' not in found_samples:
                case_key = 'incorrect_Normal'
                
        if case_key and case_key not in found_samples:
            found_samples[case_key] = {
                'idx': idx,
                'img_tensor': img_tensor,
                'true_label': true_label,
                'pred_label': pred_idx,
                'meta': meta,
                'row': test_df.iloc[idx]
            }
            print(f"  Found {case_key}: True={true_name}, Pred={pred_name} (Patient ID: {meta['patient_id']})")
            
        if all(k in found_samples for k in targets_to_find):
            print("  All requested target sample cases found!")
            break
            
    print(f"\nTotal sample cases identified: {len(found_samples)} / {len(targets_to_find)}")
    
    # 7. Generate XAI outputs
    report_data = []
    
    for case_key, sample in found_samples.items():
        img_tensor = sample['img_tensor'].unsqueeze(0).to(device)
        true_label = sample['true_label']
        row = sample['row']
        meta = sample['meta']
        
        # Load raw PIL image for visual composite
        raw_path = row['image_path']
        try:
            if raw_path.lower().endswith('.dcm'):
                import pydicom
                dcm = pydicom.dcmread(raw_path)
                px = dcm.pixel_array
                if px.max() > 0:
                    px = (px / px.max() * 255.0).astype(np.uint8)
                else:
                    px = px.astype(np.uint8)
                orig_pil = Image.fromarray(px).convert('RGB')
            else:
                orig_pil = Image.open(raw_path).convert('RGB')
        except Exception:
            orig_pil = Image.new('RGB', (224, 224))
            
        # Run Grad-CAM
        cam_result = gradcam.generate(img_tensor, target_class=None) # Explain predicted class
        
        pred_idx = cam_result['predicted_class']
        pred_name = class_names[pred_idx]
        proba = cam_result['probabilities'][pred_idx]
        
        # Create Composite Image
        composite_img, overlay_pil = create_xai_visualization(
            orig_pil,
            cam_result['heatmap'],
            pred_name,
            proba,
            bbox_json=meta.get('boxes', '[]')
        )
        
        # Save composite and overlay
        comp_filename = f"xai_{case_key}_{meta['patient_id']}_composite.png"
        comp_path = os.path.join(output_dir, comp_filename)
        composite_img.save(comp_path)
        
        report_data.append({
            'case_key': case_key,
            'patient_id': meta['patient_id'],
            'true_class': class_names[true_label],
            'pred_class': pred_name,
            'pred_probability': f"{proba * 100:.2f}%",
            'layer_name': cam_result['layer_name'],
            'shape_before': str(cam_result['shape_before']),
            'shape_after': str(cam_result['shape_after']),
            'elapsed_ms': f"{cam_result['elapsed_ms']:.2f} ms",
            'saved_file': comp_filename
        })
        
        print(f"Generated XAI for {case_key} -> Saved to {comp_path}")
        
    gradcam.release()
    
    # 8. Print Summary Report Table
    print("\n=== XAI EXECUTION SUMMARY REPORT ===")
    summary_df = pd.DataFrame(report_data)
    print(summary_df.to_string(index=False))
    
    # Save json summary
    json_path = os.path.join(output_dir, "xai_summary.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)
    print(f"\nSummary JSON saved to {json_path}")

if __name__ == "__main__":
    main()
