import os
import pandas as pd
import numpy as np

def balance_dataset(
    input_csv=r"D:\ClinFusionAI\datasets\unified_metadata_split.csv",
    output_csv=r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv",
    strategy="equal", # "equal" or "capped"
    max_normal=5000,
    seed=42
):
    print("--- Starting Dataset Balancing ---")
    if not os.path.exists(input_csv):
        print(f"Error: Input CSV not found at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    print("Original Split Counts:")
    print(df.groupby(['split', 'label']).size())
    
    np.random.seed(seed)
    
    balanced_dfs = []
    
    for split_name in ['train', 'val', 'test']:
        split_df = df[df['split'] == split_name]
        
        if split_name == 'train':
            # Count per label in train
            counts = split_df['label'].value_counts()
            print(f"\nTrain Class Counts before balancing: {dict(counts)}")
            
            if strategy == "equal":
                target_count = counts.min() # Minority class size (COVID-19)
                print(f"Equalizing train set to {target_count} samples per class...")
                
                subsets = []
                for label in counts.index:
                    label_df = split_df[split_df['label'] == label]
                    if len(label_df) > target_count:
                        sampled_df = label_df.sample(n=target_count, random_state=seed)
                    else:
                        sampled_df = label_df
                    subsets.append(sampled_df)
                train_balanced = pd.concat(subsets, ignore_index=True)
                
            elif strategy == "capped":
                print(f"Capping Normal class to max {max_normal} samples in train set...")
                subsets = []
                for label in counts.index:
                    label_df = split_df[split_df['label'] == label]
                    if label == 'Normal' and len(label_df) > max_normal:
                        sampled_df = label_df.sample(n=max_normal, random_state=seed)
                    else:
                        sampled_df = label_df
                    subsets.append(sampled_df)
                train_balanced = pd.concat(subsets, ignore_index=True)
                
            print(f"Train Class Counts after balancing ({strategy}):")
            print(train_balanced['label'].value_counts())
            balanced_dfs.append(train_balanced)
        else:
            # Keep val/test as-is to preserve true clinical validation distribution
            balanced_dfs.append(split_df)
            
    final_df = pd.concat(balanced_dfs, ignore_index=True)
    final_df.to_csv(output_csv, index=False)
    print(f"\nSUCCESS: Balanced metadata saved to {output_csv}")
    print(f"Total samples in balanced metadata: {len(final_df)}")
    return final_df

if __name__ == "__main__":
    balance_dataset()
