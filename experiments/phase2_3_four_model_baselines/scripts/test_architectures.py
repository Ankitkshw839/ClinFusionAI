import os
import sys
import json
import torch

BASE_DIR = r"D:\ClinFusionAI"
SCRIPT_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines", "scripts")
sys.path.insert(0, SCRIPT_DIR)

from models import ModelRegistry4

def main():
    print("=== Testing All 4 Baseline Architectures ===")
    results = {}
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    for arch in ["resnet50", "densenet121", "efficientnet_b0", "swin_tiny"]:
        print(f"\nTesting architecture: {arch}...")
        model = ModelRegistry4.create_model(arch, num_classes=3, pretrained=True)
        model = model.to(device)
        
        info = ModelRegistry4.inspect_architecture(model, (2, 3, 224, 224))
        cam_layer = ModelRegistry4.get_feature_layer_name(arch)
        info["cam_layer"] = cam_layer
        
        print(f"  Params: {info['total_params']:,} (Trainable: {info['trainable_params']:,})")
        print(f"  Input: {info['input_shape']} -> Output: {info['output_shape']}")
        print(f"  Feature Map Shape: {info['feature_map_shape']}")
        print(f"  Grad-CAM target layer: {cam_layer}")
        print(f"  Backward pass: {'PASSED' if info['backward_pass_passed'] else 'FAILED'}")
        
        results[arch] = info
        
    out_path = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines", "results", "architecture_verification.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nVerification saved to {out_path}")

if __name__ == "__main__":
    main()
