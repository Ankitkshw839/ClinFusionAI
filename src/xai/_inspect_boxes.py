import pandas as pd

df = pd.read_csv(r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv")
test_pneu = df[(df['split']=='test') & (df['label']=='Pneumonia')]
print("Total test Pneumonia:", len(test_pneu))
print("Columns:", list(df.columns))
print()

# Check boxes column
has_boxes = test_pneu[test_pneu['boxes'].notna() & (test_pneu['boxes'] != '[]')]
print("Test Pneumonia with non-empty boxes:", len(has_boxes))
print()

# Show sample box values
for i, row in has_boxes.head(8).iterrows():
    print(f"  Patient: {row['patient_id']}")
    print(f"  Boxes:   {row['boxes'][:200]}")
    print(f"  Image:   {row['image_path']}")
    print()
