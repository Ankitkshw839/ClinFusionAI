import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pydicom
import numpy as np
from torchvision import transforms, models

class SourceDataset(Dataset):
    def __init__(self, metadata_df, transform=None):
        self.metadata = metadata_df
        self.transform = transform
        # RSNA = 0, COVID-19 = 1
        self.source_map = {'RSNA': 0, 'COVID-19': 1}
        
    def __len__(self):
        return len(self.metadata)
        
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        img_path = row['image_path']
        source_idx = self.source_map[row['source']]
        
        try:
            if img_path.lower().endswith('.dcm'):
                dcm = pydicom.dcmread(img_path)
                pixels = dcm.pixel_array
                if pixels.max() > 0:
                    pixels = (pixels / pixels.max() * 255.0).astype(np.uint8)
                else:
                    pixels = pixels.astype(np.uint8)
                image = Image.fromarray(pixels).convert('RGB')
            else:
                image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback for corrupted images
            image = Image.new('RGB', (224, 224))
            
        if self.transform:
            image = self.transform(image)
            
        return image, source_idx

def main():
    print("--- Training Source Classifier (RSNA vs COVID-19) ---")
    
    # We use the balanced metadata to avoid class imbalance bias in the source classification itself.
    # However, balanced metadata has 2838 COVID (all COVID source) and 2838 Normal (all RSNA) + 2838 Pneumonia (all RSNA).
    # So RSNA=5676, COVID=2838 in train.
    
    metadata_path = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    df = pd.read_csv(metadata_path)
    
    # To save time, we will only take a tiny subset: 500 per source for train, 100 per source for test.
    rsna_df = df[df['source'] == 'RSNA']
    covid_df = df[df['source'] == 'COVID-19']
    
    train_rsna = rsna_df[rsna_df['split'] == 'train'].sample(500, random_state=42)
    train_covid = covid_df[covid_df['split'] == 'train'].sample(500, random_state=42)
    test_rsna = rsna_df[rsna_df['split'] == 'test'].sample(100, random_state=42)
    test_covid = covid_df[covid_df['split'] == 'test'].sample(100, random_state=42)
    
    train_df = pd.concat([train_rsna, train_covid])
    test_df = pd.concat([test_rsna, test_covid])
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = SourceDataset(train_df, transform=transform)
    test_dataset = SourceDataset(test_df, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Very lightweight model
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2) # 2 classes: RSNA, COVID-19
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    print("Training for 1 Epoch to test for severe confounding...")
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}/{len(train_loader)} Loss: {loss.item():.4f}")
            
    print("Evaluating Source Classifier on Test Set...")
    model.eval()
    correct = 0
    total = 0
    confusion_matrix = np.zeros((2, 2), dtype=int)
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            for t, p in zip(target.view(-1), predicted.view(-1)):
                confusion_matrix[t.long(), p.long()] += 1
                
    accuracy = 100 * correct / total
    print(f"\nSource Classifier Accuracy: {accuracy:.2f}%")
    print(f"Confusion Matrix (Rows=True, Cols=Pred [RSNA, COVID-19]):\n{confusion_matrix}")
    
    if accuracy > 95:
        print("\nCRITICAL ALERT: The classifier can almost perfectly predict the dataset source!")
        print("This strongly implies the 99% COVID-19 clinical F1 score is actually just the model learning to detect the 'COVID-19' dataset artifacts (e.g. image format, resolution, intensity distribution), rather than actual lung pathology.")

if __name__ == "__main__":
    main()
