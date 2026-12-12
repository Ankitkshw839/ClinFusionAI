import os
import pandas as pd
import numpy as np
from PIL import Image

def create_mock_data(base_dir=r"D:\ClinFusionAI\datasets"):
    print(f"Creating mock datasets in {base_dir}...")
    
    # RSNA Mock Data (Normal and Pneumonia)
    rsna_dir = os.path.join(base_dir, "rsna")
    rsna_img_dir = os.path.join(rsna_dir, "stage_2_train_images")
    os.makedirs(rsna_img_dir, exist_ok=True)
    
    rsna_records = []
    # Create 10 Normal and 10 Pneumonia mock images
    for i in range(20):
        patient_id = f"rsna_patient_{i:03d}"
        img_path = os.path.join(rsna_img_dir, f"{patient_id}.png")  # Note: RSNA uses DICOM normally, but we assume PNG converted for simplicity or we can use PNG
        
        # Generate random noise image
        img_array = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(img_path)
        
        # 0 = Normal, 1 = Pneumonia (Lung Opacity)
        target = 1 if i % 2 == 0 else 0
        target_class = "Lung Opacity" if target == 1 else "Normal"
        
        rsna_records.append({
            "patientId": patient_id,
            "Target": target,
            "class": target_class
        })
        
    rsna_df = pd.DataFrame(rsna_records)
    rsna_df.to_csv(os.path.join(rsna_dir, "stage_2_train_labels.csv"), index=False)
    print(f"Created RSNA mock data: {len(rsna_df)} images.")
    
    # COVID-19 Mock Data
    covid_dir = os.path.join(base_dir, "covid19")
    covid_img_dir = os.path.join(covid_dir, "images")
    os.makedirs(covid_img_dir, exist_ok=True)
    
    covid_records = []
    # Create 10 Normal and 10 COVID-19 mock images
    for i in range(20):
        filename = f"COVID-{i+1}.png"
        img_path = os.path.join(covid_img_dir, filename)
        
        # Generate random noise image
        img_array = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(img_path)
        
        finding = "COVID-19" if i % 2 == 0 else "normal"
        
        covid_records.append({
            "FILE NAME": f"COVID-{i+1}",
            "finding": finding
        })
        
    covid_df = pd.DataFrame(covid_records)
    covid_df.to_csv(os.path.join(covid_dir, "covid_metadata.csv"), index=False)
    print(f"Created COVID-19 mock data: {len(covid_df)} images.")
    
    print("Mock dataset generation complete!")

if __name__ == "__main__":
    create_mock_data()
