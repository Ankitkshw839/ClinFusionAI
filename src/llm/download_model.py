"""
Downloads the Qwen2.5-1.5B-Instruct model and tokenizer locally.
Target Directory: D:/ClinFusionAI/models/Qwen2.5-1.5B-Instruct
"""

import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def main():
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    save_directory = r"D:\ClinFusionAI\models\Qwen2.5-1.5B-Instruct"
    
    print("=" * 70)
    print(f"DOWNLOADING MODEL: {model_id}")
    print(f"TARGET DIR: {save_directory}")
    print("=" * 70)
    
    os.makedirs(save_directory, exist_ok=True)
    
    # 1. Download & Save Tokenizer
    print("\nDownloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.save_pretrained(save_directory)
    print("Tokenizer downloaded and saved.")
    
    # 2. Download & Save Model (Native FP16 precision)
    print("\nDownloading model (this may take a few minutes for ~3GB)...")
    # We specify torch_dtype=torch.float16 so it downloads and saves the fp16 version optimally.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    print("Saving model weights to local directory...")
    model.save_pretrained(save_directory)
    print("Model successfully downloaded and saved.")
    
    # Check directory size
    total_size = 0
    for dirpath, _, filenames in os.walk(save_directory):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
                
    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print(f"Total Local Model Size: {total_size / (1024*1024*1024):.2f} GB")
    print("=" * 70)

if __name__ == "__main__":
    main()
