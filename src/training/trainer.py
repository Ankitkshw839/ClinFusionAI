import os
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm
import json
import time

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, checkpoints_dir, log_dir):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.checkpoints_dir = checkpoints_dir
        self.log_dir = log_dir
        self.scaler = GradScaler()
        
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.best_f1 = 0.0
        self.training_history = []

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        
        batch_times = []
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Training")
        for batch_idx, (images, labels, meta) in enumerate(pbar):
            # EXPLICIT VERIFICATION: Only the image tensor is passed to the model.
            # Metadata (boxes, labels text, source, patient ID) are completely discarded here.
            start_b = time.time()
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            running_loss += loss.item()
            batch_times.append(time.time() - start_b)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_loss = running_loss / len(self.train_loader)
        avg_batch_time = sum(batch_times) / len(batch_times)
        print(f"\nAverage training time per batch: {avg_batch_time:.3f} seconds")
        if torch.cuda.is_available():
            print(f"Peak GPU VRAM allocated: {torch.cuda.max_memory_allocated() / (1024**2):.2f} MB")
        return avg_loss

    def validate(self, epoch, loader, split_name="Validation"):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_sources = []
        
        pbar = tqdm(loader, desc=f"Epoch {epoch} {split_name}")
        with torch.no_grad():
            for images, labels, meta in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_sources.extend(meta['source'])
                
        avg_loss = running_loss / len(loader)
        
        # Calculate Metrics
        acc = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
        
        print(f"\n--- {split_name} Results (Epoch {epoch}) ---")
        print(f"Loss: {avg_loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}")
        
        # Per-class metrics
        p_class, r_class, f1_class, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, zero_division=0)
        classes = ['Normal (0)', 'Pneumonia (1)', 'COVID-19 (2)']
        print("\n--- Per-Class Metrics ---")
        for i, c in enumerate(classes):
            if i < len(p_class):
                print(f"{c}: Precision: {p_class[i]:.4f} | Recall: {r_class[i]:.4f} | F1: {f1_class[i]:.4f}")
                
        print("\n--- Confusion Matrix ---")
        cm = confusion_matrix(all_labels, all_preds)
        print(cm)
        
        # Disclaimer requested by user
        print("\n> [!WARNING]")
        print("> INTERNAL EVALUATION DISCLAIMER")
        print("> These results are potentially affected by dataset/domain confounding.")
        print("> High test performance does NOT currently demonstrate reliable COVID-19-vs-Pneumonia clinical discrimination.")
        
        # Source Distribution
        source_counts = pd.Series(all_sources).value_counts()
        print("\nSource Dataset Distribution in this split:")
        for k, v in source_counts.items():
            print(f"- {k}: {v}")
            
        return avg_loss, f1

    def fit(self, num_epochs, is_sanity_run=False):
        print(f"Starting {'SANITY' if is_sanity_run else 'FULL'} training for {num_epochs} epochs...")
        start_time = time.time()
        model_name = getattr(self.model, 'model_name', 'model')
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            train_loss = self.train_epoch(epoch)
            val_loss, val_f1 = self.validate(epoch, self.val_loader, "Validation")
            epoch_duration = time.time() - epoch_start
            
            # Log epoch metrics for learning curve documentation
            epoch_record = {
                'epoch': epoch,
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'val_f1_macro': float(val_f1),
                'epoch_time_sec': float(epoch_duration),
                'is_best': bool(val_f1 > self.best_f1)
            }
            self.training_history.append(epoch_record)
            
            # Save checkpoints
            checkpoint_path = os.path.join(self.checkpoints_dir, f"last_model.pth")
            torch.save({
                'epoch': epoch,
                'model_name': model_name,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_f1': val_f1
            }, checkpoint_path)
            
            if val_f1 > self.best_f1:
                self.best_f1 = val_f1
                best_path = os.path.join(self.checkpoints_dir, f"best_model.pth")
                arch_best_path = os.path.join(self.checkpoints_dir, f"best_{model_name}.pth")
                torch.save(self.model.state_dict(), best_path)
                torch.save(self.model.state_dict(), arch_best_path)
                print(f"Saved new best model ({model_name}) with F1: {val_f1:.4f}")
                
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/60:.2f} minutes.")
        print(f"Best Validation F1: {self.best_f1:.4f}")
        
        # Save training history JSON
        history_path = os.path.join(self.log_dir, f"training_history_{model_name}.json")
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump({
                'model_name': model_name,
                'total_epochs': num_epochs,
                'total_duration_sec': total_time,
                'best_f1': self.best_f1,
                'history': self.training_history
            }, f, indent=2)
        print(f"Saved training history to {history_path}")
        
import pandas as pd # Needed for value_counts above
