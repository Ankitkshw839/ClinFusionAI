import os
import sys

# Load the environment variables from .env to ensure cache paths are respected natively
env_file = r"D:\ClinFusionAI\.env"
if os.path.exists(env_file):
    with open(env_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                key, val = line.split('=', 1)
                os.environ[key] = val

import torch

def verify_environment():
    print("--- Phase 0 Verification ---")
    
    # 1. Check Python version
    print(f"Python version: {sys.version.split(' ')[0]}")
    
    # 2. Check PyTorch version and CUDA
    print(f"PyTorch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU Name: {gpu_name}")
        if "RTX 4060" not in gpu_name:
            print("WARNING: GPU is not RTX 4060 as expected.")
    else:
        print("ERROR: CUDA is not available. Check installation.")
        
    # 3. Check Cache Paths
    expected_drive = "D:\\"
    cache_vars = ["HF_HOME", "TRANSFORMERS_CACHE", "HF_DATASETS_CACHE", "TORCH_HOME", "PIP_CACHE_DIR"]
    
    print("\n--- Cache Configuration ---")
    all_caches_safe = True
    for var in cache_vars:
        val = os.environ.get(var)
        print(f"{var}: {val}")
        if not val or not val.upper().startswith(expected_drive):
            print(f"  -> WARNING: {var} is not configured to use D: drive (or is not set)!")
            all_caches_safe = False
            
    if all_caches_safe:
        print("SUCCESS: All cache paths are safely configured to use D: drive.")
    else:
        print("ERROR: Some cache paths are missing or pointing to the wrong drive (e.g., C:).")

if __name__ == "__main__":
    verify_environment()
