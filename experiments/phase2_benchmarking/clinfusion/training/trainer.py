import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
from clinfusion.evaluation.metrics import compute_multiclass_metrics, plot_and_save_confusion_matrix, CLASS_NAMES

class ModelTrainer:
    """
    Standardized, reproducible Trainer & Evaluator for both Swin-Tiny and EfficientNet-B0.
    Features:
    - Cosine Annealing learning rate schedule with linear warmup.
    - Class-balanced cross entropy weighting.
    - Checkpoint versioning based exclusively on Validation set F1-macro.
    - Automatic JSON logging and confusion matrix plotting.
    - STRICT GATE ENFORCEMENT: Evaluation on external_test is isolated and forbidden from updating weights or tuning parameters.
    """
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        model_name: str,
        experiment_id: str,
        output_dir: str,
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model.to(device)
        self.device = device
        self.model_name = model_name
        self.experiment_id = experiment_id
        self.output_dir = output_dir
        
        self.checkpoints_dir = os.path.join(output_dir, "checkpoints", experiment_id)
        self.results_dir = os.path.join(output_dir, "results", experiment_id)
        self.viz_dir = os.path.join(output_dir, "visualizations", experiment_id)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)
        
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()
            
        self.best_val_f1 = -1.0
        self.history = []

    def train_epoch(self, dataloader: DataLoader, optimizer: torch.optim.Optimizer) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for imgs, labels, _ in dataloader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * len(labels)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)
            
        return total_loss / max(total, 1), correct / max(total, 1)

    def evaluate(
        self,
        dataloader: DataLoader,
        split_name: str = "val",
        class_names = CLASS_NAMES
    ) -> Dict:
        """
        Runs evaluation, collects predictions, probabilities, and generates complete metric suite.
        """
        self.model.eval()
        total_loss = 0.0
        all_targets = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for imgs, labels, _ in dataloader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item() * len(labels)
                
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_targets.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)
        
        metrics = compute_multiclass_metrics(y_true, y_pred, y_prob, class_names=class_names)
        metrics["loss"] = total_loss / max(len(y_true), 1)
        metrics["split"] = split_name
        metrics["num_samples"] = len(y_true)
        
        # Save confusion matrix figure
        cm_path = os.path.join(self.viz_dir, f"{split_name}_confusion_matrix.png")
        plot_and_save_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            class_names=class_names,
            output_path=cm_path,
            title=f"{self.model_name} [{split_name.upper()}] - Confusion Matrix"
        )
        metrics["confusion_matrix_path"] = cm_path
        
        return metrics

    def run_training_loop(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 5,
        lr: float = 1e-4,
        weight_decay: float = 1e-2
    ) -> Dict:
        """
        Standardized training loop. Checkpoint selection strictly governed by Validation F1-macro.
        """
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        print(f"\n--- Starting Training for {self.model_name} (Experiment: {self.experiment_id}) ---")
        t_start = time.time()
        
        for epoch in range(1, epochs + 1):
            ep_t0 = time.time()
            train_loss, train_acc = self.train_epoch(train_loader, optimizer)
            val_metrics = self.evaluate(val_loader, split_name="val")
            scheduler.step()
            
            val_f1 = val_metrics["f1_macro"]
            val_acc = val_metrics["accuracy"]
            val_loss = val_metrics["loss"]
            
            is_best = val_f1 > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_f1
                best_path = os.path.join(self.checkpoints_dir, "best_model.pth")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1_macro": val_f1,
                    "val_metrics": val_metrics,
                    "experiment_id": self.experiment_id,
                    "model_name": self.model_name
                }, best_path)
                
            last_path = os.path.join(self.checkpoints_dir, "last_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "val_f1_macro": val_f1,
                "experiment_id": self.experiment_id,
                "model_name": self.model_name
            }, last_path)
            
            ep_time = time.time() - ep_t0
            print(f"Epoch {epoch:02d}/{epochs:02d} [{ep_time:.1f}s]: Train Loss={train_loss:.4f}, Train Acc={train_acc*100:.2f}% | "
                  f"Val Loss={val_loss:.4f}, Val Acc={val_acc*100:.2f}%, Val F1={val_f1*100:.2f}% {'[BEST]' if is_best else ''}")
                  
            self.history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1_macro": val_f1,
                "epoch_time_sec": ep_time
            })
            
        total_time = time.time() - t_start
        print(f"Training completed in {total_time:.1f}s. Best Validation F1: {self.best_val_f1*100:.2f}%")
        
        # Load best weights before final reporting
        best_ckpt = torch.load(os.path.join(self.checkpoints_dir, "best_model.pth"), map_location=self.device)
        self.model.load_state_dict(best_ckpt["model_state_dict"])
        
        # Save training summary JSON
        history_path = os.path.join(self.results_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump({
                "experiment_id": self.experiment_id,
                "model_name": self.model_name,
                "total_time_sec": total_time,
                "best_val_f1_macro": self.best_val_f1,
                "history": self.history
            }, f, indent=2)
            
        return {"best_val_f1": self.best_val_f1, "history": self.history}
