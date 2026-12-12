"""
Test script to simulate a React frontend sending an image to the FastAPI backend.
"""

import requests
import json
import os
import sys

def main():
    print("=" * 70)
    print("TESTING FASTAPI /analyze ENDPOINT")
    print("=" * 70)

    url = "http://127.0.0.1:8000/analyze"
    
    # Select a test image
    test_image_path = r"D:\ClinFusionAI\datasets\covid19\images\COVID-1812.png"
    if not os.path.exists(test_image_path):
        print(f"Error: Could not find test image at {test_image_path}")
        sys.exit(1)

    print(f"Sending POST request to {url}")
    print(f"Uploading Image: {test_image_path}")
    
    try:
        with open(test_image_path, "rb") as f:
            files = {"file": (os.path.basename(test_image_path), f, "image/png")}
            response = requests.post(url, files=files)
            
        if response.status_code == 200:
            print("\nResponse Received Successfully!")
            json_response = response.json()
            
            print("\n--- JSON OUTPUT ---")
            print(json.dumps(json_response, indent=2))
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to FastAPI server.")
        print("Make sure you are running 'uvicorn src.api.app:app --reload' in a separate terminal.")

if __name__ == "__main__":
    main()
