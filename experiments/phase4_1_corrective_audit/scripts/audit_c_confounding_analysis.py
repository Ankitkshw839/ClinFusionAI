import pandas as pd
import numpy as np
from PIL import Image
import os

def run_audit_c():
    prov_path = r"D:\ClinFusionAI\experiments\phase4_external_validation\provenance\image_level_provenance_table.csv"
    pred_path = r"D:\ClinFusionAI\experiments\phase4_external_validation\predictions\external_image_predictions.csv"
    
    prov_df = pd.read_csv(prov_path)
    pred_df = pd.read_csv(pred_path)
    
    # Merge
    merged = pd.merge(pred_df, prov_df[['image_identifier', 'source_institution', 'original_dataset', 'pixel_sha256']], on='image_identifier', how='left')
    print(f"Merged records: {len(merged)}")
    
    # Check image dimensions and formats
    img_formats = []
    img_widths = []
    img_heights = []
    aspect_ratios = []
    
    for idx, row in merged.iterrows():
        p = row['file_path']
        if os.path.exists(p):
            with Image.open(p) as img:
                img_formats.append(img.format)
                w, h = img.size
                img_widths.append(w)
                img_heights.append(h)
                aspect_ratios.append(w / h)
        else:
            img_formats.append('MISSING')
            img_widths.append(0)
            img_heights.append(0)
            aspect_ratios.append(0.0)
            
    merged['img_format'] = img_formats
    merged['img_width'] = img_widths
    merged['img_height'] = img_heights
    merged['aspect_ratio'] = aspect_ratios
    
    cross_tab_list = []
    
    # 1. Class x Source
    ct1 = pd.crosstab(merged['ground_truth_class_name'], merged['origin_subcohort'], margins=True)
    for c in ct1.index:
        for s in ct1.columns:
            cross_tab_list.append({
                'tabulation_type': 'Class x Source',
                'dimension_1': 'Class: ' + str(c),
                'dimension_2': 'Source: ' + str(s),
                'dimension_3': 'N/A',
                'model': 'All (Ground Truth)',
                'count': int(ct1.loc[c, s])
            })
            
    # 2. Class x Age Group
    ct2 = pd.crosstab(merged['ground_truth_class_name'], merged['age_group'], margins=True)
    for c in ct2.index:
        for a in ct2.columns:
            cross_tab_list.append({
                'tabulation_type': 'Class x Age Group',
                'dimension_1': 'Class: ' + str(c),
                'dimension_2': 'AgeGroup: ' + str(a),
                'dimension_3': 'N/A',
                'model': 'All (Ground Truth)',
                'count': int(ct2.loc[c, a])
            })
            
    # 3. Source x Age Group
    ct3 = pd.crosstab(merged['origin_subcohort'], merged['age_group'], margins=True)
    for s in ct3.index:
        for a in ct3.columns:
            cross_tab_list.append({
                'tabulation_type': 'Source x Age Group',
                'dimension_1': 'Source: ' + str(s),
                'dimension_2': 'AgeGroup: ' + str(a),
                'dimension_3': 'N/A',
                'model': 'All (Ground Truth)',
                'count': int(ct3.loc[s, a])
            })
            
    # 4. Class x Source x Age Group
    ct4 = merged.groupby(['ground_truth_class_name', 'origin_subcohort', 'age_group']).size().reset_index(name='count')
    for _, row in ct4.iterrows():
        cross_tab_list.append({
            'tabulation_type': 'Class x Source x Age Group',
            'dimension_1': 'Class: ' + str(row['ground_truth_class_name']),
            'dimension_2': 'Source: ' + str(row['origin_subcohort']),
            'dimension_3': 'AgeGroup: ' + str(row['age_group']),
            'model': 'All (Ground Truth)',
            'count': int(row['count'])
        })
        
    # 5. Ground-truth class x predicted class (Swin & DenseNet)
    for prefix, m_name in [('swin', 'Swin-Tiny'), ('densenet', 'DenseNet121')]:
        pred_col = f'{prefix}_predicted_class_name'
        ct5 = pd.crosstab(merged['ground_truth_class_name'], merged[pred_col], margins=True)
        for t in ct5.index:
            for p in ct5.columns:
                cross_tab_list.append({
                    'tabulation_type': 'Ground-truth Class x Predicted Class',
                    'dimension_1': 'TrueClass: ' + str(t),
                    'dimension_2': 'PredClass: ' + str(p),
                    'dimension_3': 'N/A',
                    'model': m_name,
                    'count': int(ct5.loc[t, p])
                })
                
    # 6. Source x predicted class (Swin & DenseNet)
    for prefix, m_name in [('swin', 'Swin-Tiny'), ('densenet', 'DenseNet121')]:
        pred_col = f'{prefix}_predicted_class_name'
        ct6 = pd.crosstab(merged['origin_subcohort'], merged[pred_col], margins=True)
        for s in ct6.index:
            for p in ct6.columns:
                cross_tab_list.append({
                    'tabulation_type': 'Source x Predicted Class',
                    'dimension_1': 'Source: ' + str(s),
                    'dimension_2': 'PredClass: ' + str(p),
                    'dimension_3': 'N/A',
                    'model': m_name,
                    'count': int(ct6.loc[s, p])
                })
                
    # 7. Age group x predicted class (Swin & DenseNet)
    for prefix, m_name in [('swin', 'Swin-Tiny'), ('densenet', 'DenseNet121')]:
        pred_col = f'{prefix}_predicted_class_name'
        ct7 = pd.crosstab(merged['age_group'], merged[pred_col], margins=True)
        for a in ct7.index:
            for p in ct7.columns:
                cross_tab_list.append({
                    'tabulation_type': 'Age Group x Predicted Class',
                    'dimension_1': 'AgeGroup: ' + str(a),
                    'dimension_2': 'PredClass: ' + str(p),
                    'dimension_3': 'N/A',
                    'model': m_name,
                    'count': int(ct7.loc[a, p])
                })
                
    res_df = pd.DataFrame(cross_tab_list)
    res_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\tables\external_cohort_cross_tabulations.csv", index=False)
    res_df.to_csv(r"D:\ClinFusionAI\experiments\phase4_1_corrective_audit\external_cohort_cross_tabulations.csv", index=False)
    
    print("Cross tabulations saved successfully!")
    
    # Image stats summary
    print("\n--- Image Format Distribution ---")
    print(merged['img_format'].value_counts())
    print("\n--- Image Dimensions Summary ---")
    print(merged[['img_width', 'img_height', 'aspect_ratio']].describe())
    
    # Check confounding
    print("\n--- Confounding Matrix: Class x Source x Age ---")
    print(ct4.to_string())

if __name__ == '__main__':
    run_audit_c()
