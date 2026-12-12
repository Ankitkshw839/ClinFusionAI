import os
import pandas as pd
import json
import math

def preprocess_datasets(base_dir=r"D:\ClinFusionAI\datasets"):
    print("--- Starting Data Preprocessing ---")
    
    rsna_csv = os.path.join(base_dir, "rsna", "stage_2_train_labels.csv")
    rsna_img_dir = os.path.join(base_dir, "rsna", "stage_2_train_images")
    
    covid_dir = os.path.join(base_dir, "covid19")
    covid_excel = os.path.join(covid_dir, "COVID.metadata.xlsx")
    covid_csv = os.path.join(covid_dir, "covid_metadata.csv")
    covid_img_dir = os.path.join(covid_dir, "images")
    
    unified_records = []
    
    # 1. Process RSNA
    if os.path.exists(rsna_csv):
        print("Processing RSNA dataset...")
        df_rsna = pd.read_csv(rsna_csv)
        
        # Group by patientId
        grouped = df_rsna.groupby('patientId')
        
        for patient_id, group in grouped:
            # All rows in the group have the same Target
            target = group.iloc[0]['Target']
            label = "Pneumonia" if target == 1 else "Normal"
            
            # Extract bounding boxes
            boxes = []
            for _, row in group.iterrows():
                if not math.isnan(row['x']):
                    boxes.append({
                        "x": row['x'],
                        "y": row['y'],
                        "width": row['width'],
                        "height": row['height']
                    })
            
            img_path_dcm = os.path.join(rsna_img_dir, f"{patient_id}.dcm")
            img_path_png = os.path.join(rsna_img_dir, f"{patient_id}.png")
            img_path_jpg = os.path.join(rsna_img_dir, f"{patient_id}.jpg")
            
            if os.path.exists(img_path_dcm):
                img_path = img_path_dcm
            elif os.path.exists(img_path_png):
                img_path = img_path_png
            elif os.path.exists(img_path_jpg):
                img_path = img_path_jpg
            else:
                img_path = img_path_dcm

            unified_records.append({
                "image_path": img_path,
                "label": label,
                "source": "RSNA",
                "boxes": json.dumps(boxes),
                "original_findings": "Pneumonia" if target == 1 else "Normal"
            })
            
        print(f"  Processed {len(grouped)} RSNA images.")
    else:
        print(f"Warning: RSNA CSV not found at {rsna_csv}")

    # 2. Process COVID-19
    if os.path.exists(covid_excel) or os.path.exists(covid_csv):
        print("Processing COVID-19 dataset...")
        if os.path.exists(covid_excel):
            df_covid = pd.read_excel(covid_excel)
        else:
            df_covid = pd.read_csv(covid_csv)
            
        for _, row in df_covid.iterrows():
            file_col = 'FILE NAME' if 'FILE NAME' in row else ('study_id' if 'study_id' in row else 'filename')
            finding_col = 'finding' if 'finding' in row else 'findings'
            
            raw_fn = str(row[file_col]).strip()
            if not raw_fn.lower().endswith('.png') and not raw_fn.lower().endswith('.jpg'):
                filename = f"{raw_fn}.png"
            else:
                filename = raw_fn
                
            finding = str(row.get(finding_col, 'COVID-19')).strip()
            if finding.lower() == "normal":
                label = "Normal"
            else:
                label = "COVID-19"
                
            img_path = os.path.join(covid_img_dir, filename)
            
            unified_records.append({
                "image_path": img_path,
                "label": label,
                "source": "COVID-19",
                "boxes": "[]",
                "original_findings": finding
            })
            
        print(f"  Processed {len(df_covid)} COVID-19 images.")
    else:
        print(f"Warning: COVID-19 metadata file not found at {covid_excel} or {covid_csv}")

    # Save Unified Metadata
    if unified_records:
        df_unified = pd.DataFrame(unified_records)
        output_csv = os.path.join(base_dir, "unified_metadata.csv")
        df_unified.to_csv(output_csv, index=False)
        print(f"\nSUCCESS: Unified metadata saved to {output_csv}")
        print(f"Total samples: {len(df_unified)}")
        print("\nLabel Distribution:")
        print(df_unified['label'].value_counts())
    else:
        print("\nERROR: No records found. Metadata not saved.")

if __name__ == "__main__":
    preprocess_datasets()
