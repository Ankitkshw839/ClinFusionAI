"""
Standalone pipeline runner to demonstrate the API output.
Bypasses the Uvicorn Windows OS Error 1455 (Paging file limit) by running in a single script.
"""

import sys
import json
import os
import time

sys.path.append(r"D:\ClinFusionAI")
from src.api.pipeline import ClinFusionBackendPipeline

def main():
    print("=" * 70)
    print("TESTING FULL UNIFIED PIPELINE (LOCAL RUNNER)")
    print("=" * 70)
    
    # 1. Initialize Pipeline (Loads all models once)
    pipeline = ClinFusionBackendPipeline()

    test_image_path = r"D:\ClinFusionAI\datasets\covid19\images\COVID-1812.png"
    if not os.path.exists(test_image_path):
        print(f"Error: Test image not found at {test_image_path}")
        sys.exit(1)

    print("\nProcessing Image...")
    start_time = time.time()
    
    static_dir = r"D:\ClinFusionAI\outputs\api_static"
    results = pipeline.process_image(test_image_path, save_dir=static_dir)
    
    process_time = time.time() - start_time
    results['processing_time_sec'] = round(process_time, 2)
    
    print("\n--- PIPELINE OUTPUT JSON ---")
    print(json.dumps(results, indent=2))
    print("=" * 70)

if __name__ == "__main__":
    main()
