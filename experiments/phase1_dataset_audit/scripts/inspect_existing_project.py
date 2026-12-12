import os
import pandas as pd
import pydicom
from PIL import Image

def inspect_project():
    print("=== INSPECTING PROJECT DATASETS AND METADATA ===")
    
    # 1. Physical directories
    rsna_dir = r"D:\ClinFusionAI\datasets\rsna\stage_2_train_images"
    covid_dir = r"D:\ClinFusionAI\datasets\covid19\images"
    
    rsna_files = os.listdir(rsna_dir) if os.path.exists(rsna_dir) else []
    covid_files = os.listdir(covid_dir) if os.path.exists(covid_dir) else []
    
    print(f"RSNA stage_2_train_images physical file count: {len(rsna_files)}")
    print(f"COVID-19 images physical file count: {len(covid_files)}")
    
    # 2. RSNA CSV
    rsna_csv = r"D:\ClinFusionAI\datasets\rsna\stage_2_train_labels.csv"
    if os.path.exists(rsna_csv):
        df_rsna = pd.read_csv(rsna_csv)
        print(f"\nRSNA CSV rows: {len(df_rsna)}")
        print(f"RSNA CSV unique patientIds: {df_rsna['patientId'].nunique()}")
        print(f"RSNA CSV columns: {list(df_rsna.columns)}")
        print(f"RSNA Target distribution (rows):\n{df_rsna['Target'].value_counts()}")
        # Check target per unique patient
        patient_target = df_rsna.groupby('patientId')['Target'].max()
        print(f"RSNA Target distribution (unique patients):\n{patient_target.value_counts()}")
    
    # 3. COVID Excel
    covid_excel = r"D:\ClinFusionAI\datasets\covid19\COVID.metadata.xlsx"
    if os.path.exists(covid_excel):
        excel_file = pd.ExcelFile(covid_excel)
        print(f"\nCOVID-19 Excel Sheet names: {excel_file.sheet_names}")
        df_covid_meta = pd.read_excel(covid_excel, sheet_name=0)
        print(f"COVID-19 Excel shape: {df_covid_meta.shape}")
        print(f"COVID-19 Excel columns: {list(df_covid_meta.columns)}")
        print("COVID-19 Excel head (first 3 rows):")
        print(df_covid_meta.head(3))
        
    # 4. Check DICOM header in RSNA
    if rsna_files:
        sample_dcm_path = os.path.join(rsna_dir, rsna_files[0])
        dcm = pydicom.dcmread(sample_dcm_path)
        print(f"\nSample RSNA DICOM Header ({rsna_files[0]}):")
        tags_to_check = ['PatientID', 'PatientAge', 'PatientSex', 'ViewPosition', 'Modality', 
                         'Rows', 'Columns', 'PixelSpacing', 'PhotometricInterpretation', 
                         'BodyPartExamined', 'StudyInstanceUID', 'SeriesInstanceUID', 'SOPInstanceUID']
        for tag in tags_to_check:
            val = getattr(dcm, tag, 'NOT FOUND')
            print(f"  {tag}: {val}")
            
    # 5. Check unified CSVs
    for name in ["unified_metadata.csv", "unified_metadata_split.csv", "unified_metadata_balanced.csv"]:
        csv_path = os.path.join(r"D:\ClinFusionAI\datasets", name)
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            print(f"\n--- {name} ---")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            if 'label' in df.columns:
                print("Label counts:\n", df['label'].value_counts())
            if 'source' in df.columns:
                print("Source counts:\n", df['source'].value_counts())
            if 'split' in df.columns:
                print("Split counts:\n", df['split'].value_counts())
                print("Split x Label:\n", pd.crosstab(df['split'], df['label']))
                print("Split x Source:\n", pd.crosstab(df['split'], df['source']))
            if 'patient_id' in df.columns:
                print(f"Unique patient_id: {df['patient_id'].nunique()}")

if __name__ == "__main__":
    inspect_project()
