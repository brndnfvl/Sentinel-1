import argparse
import yaml
import json
import os
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

# Handle AMP deprecation
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.changeformer import build_model_from_config
from src.training.unimodal_dataset import create_unimodal_loaders
from src.training.losses import build_loss_from_config
from src.training.metrics import BinaryChangeMetrics
from src.training.train import train_one_epoch, validate, WarmupCosineScheduler, rotate_checkpoints

def main():
    parser = argparse.ArgumentParser(description="Train Unimodal ChangeFormer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if config['training']['device'] != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # 1. Create Model
    model = build_model_from_config(config)
    model = model.to(device)
    
    # 2. Create Dataloaders
    dataset_dir = config['paths']['data_processed']
    batch_size = config['training'].get('batch_size', 8)
    sensor = 's1' if 'S1' in config['model']['name'] else 's2'
    train_loader, val_loader = create_unimodal_loaders(dataset_dir, sensor, batch_size=batch_size)
    
    # 3. Criterion, Optimizer, Scheduler
    criterion = build_loss_from_config(config)
    optimizer = AdamW(model.parameters(), lr=config['training']['lr'], weight_decay=config['training']['weight_decay'])
    
    epochs = config['training']['epochs']
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=config['training']['warmup_epochs'],
        total_epochs=epochs,
        min_lr=config['training']['min_lr'],
        base_lr=config['training']['lr']
    )
    
    scaler = GradScaler() if config['training']['use_amp'] and device.type == 'cuda' else None
    
    # 4. Metrics
    metrics_tracker = BinaryChangeMetrics()
    best_f1 = 0.0
    
    checkpoints_dir = Path(config['paths']['checkpoints'])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Setup CSV Logging ---
    # Jika paths.logs tidak ada di config, gunakan default
    logs_dir = Path(config.get('paths', {}).get('logs', 'c:/data_thesis/logs'))
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    csv_log_path = logs_dir / f"training_log_{config['model']['name']}.csv"
    with open(csv_log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'LR', 'Train_Loss', 'Train_F1', 'Train_IoU', 'Val_Loss', 'Val_F1', 'Val_IoU'])
    
    print(f"Starting training... Logs saved to {csv_log_path}")
    for epoch in range(epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            metrics_tracker, grad_accum_steps=config['training'].get('grad_accum_steps', 1)
        )
        
        val_metrics = validate(model, val_loader, criterion, device, metrics_tracker)
        
        lr = scheduler.step(epoch)
        
        print(f"Epoch {epoch+1}/{epochs} - LR: {lr:.2e}")
        print(f"Train - Loss: {train_metrics['loss']:.4f} | F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} | F1: {val_metrics['f1']:.4f}")
        
        # Append to CSV
        with open(csv_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch+1, lr, 
                f"{train_metrics['loss']:.4f}", f"{train_metrics['f1']:.4f}", f"{train_metrics.get('iou', 0):.4f}",
                f"{val_metrics['loss']:.4f}", f"{val_metrics['f1']:.4f}", f"{val_metrics.get('iou', 0):.4f}"
            ])
        
        # Save Best
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_ckpt_path = checkpoints_dir / f"best_checkpoint_{config['model']['name']}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_f1,
            }, best_ckpt_path)
            print(f"  -> Best model saved to {best_ckpt_path.name}")
            
if __name__ == "__main__":
    main()
