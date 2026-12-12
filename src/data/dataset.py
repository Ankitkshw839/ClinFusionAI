import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np

try:
    import pydicom
except ImportError:
    pydicom = None

class ClinFusionDataset(Dataset):
    """
    Unified PyTorch Dataset for the ClinFusion AI 3-class problem:
    Classes: 0: Normal, 1: Pneumonia, 2: COVID-19
    """
    def __init__(self, metadata_df, transform=None):
        self.df = metadata_df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label_str = row['label']
        
        # CrossEntropyLoss expects class indices
        if label_str == "Normal":
            label_idx = 0
        elif label_str == "Pneumonia":
            label_idx = 1
        elif label_str in ["COVID-19", "COVID", "COVID19", "TB"]:
            label_idx = 2
        else:
            label_idx = 0 # Default fallback
            
        # Metadata for XAI and Research Audits
        meta = {
            "source": row.get('source', 'unknown'),
            "boxes": row.get('boxes', '[]'),
            "original_findings": row.get('original_findings', ''),
            "patient_id": row.get('patient_id', 'unknown')
        }
        
        image = None
        try:
            if img_path.lower().endswith('.dcm'):
                if pydicom is None:
                    raise ImportError("pydicom is not installed.")
                dcm = pydicom.dcmread(img_path)
                pixels = dcm.pixel_array
                
                if pixels.max() > 0:
                    pixels = (pixels / pixels.max() * 255.0).astype(np.uint8)
                else:
                    pixels = pixels.astype(np.uint8)
                    
                image = Image.fromarray(pixels).convert('RGB')
            else:
                image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        # CrossEntropyLoss expects a long tensor
        return image, torch.tensor(label_idx, dtype=torch.long), meta

def get_dataloaders(metadata_csv, batch_size=4, num_workers=0):
    """
    Returns train, validation, and test dataloaders strictly using the patient-level splits.
    """
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
        
    df = pd.read_csv(metadata_csv)
    
    # Separate dataframes by split to guarantee no patient leakage
    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'val']
    test_df = df[df['split'] == 'test']
    
    # Common transform (We will add augmentation later, keeping it simple for baseline)
    # The user mentioned augmentation, let's add basic train augmentation.
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = ClinFusionDataset(train_df, transform=train_transform)
    val_dataset = ClinFusionDataset(val_df, transform=eval_transform)
    test_dataset = ClinFusionDataset(test_df, transform=eval_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader, train_df
