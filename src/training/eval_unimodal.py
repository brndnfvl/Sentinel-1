import argparse
import yaml
import sys
import torch
from pathlib import Path
from torch.utils.data import DataLoader

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.changeformer import build_model_from_config
from src.training.unimodal_dataset import UnimodalDataset
from src.training.metrics import BinaryChangeMetrics
from src.training.losses import build_loss_from_config
from src.training.train import validate

def main():
    parser = argparse.ArgumentParser(description="Evaluate Unimodal ChangeFormer on Test Set")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if config['training']['device'] != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    
    # 1. Create Model & Load Checkpoint
    model = build_model_from_config(config)
    model = model.to(device)
    
    checkpoint_name = f"best_checkpoint_{config['model']['name']}.pth"
    checkpoint_path = Path(config['paths']['checkpoints']) / checkpoint_name
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'N/A')} with Val F1: {checkpoint.get('val_f1', 'N/A'):.4f}")
    
    # 2. Create Test Dataloader
    dataset_dir = config['paths']['data_processed']
    batch_size = config['training'].get('val_batch_size', 4)
    sensor = 's1' if 'S1' in config['model']['name'] else 's2'
    
    test_h5 = str(Path(dataset_dir) / f"{sensor}_test.h5")
    test_dataset = UnimodalDataset(test_h5, sensor=sensor, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=config['training'].get('num_workers', 4))
    
    # 3. Evaluate
    criterion = build_loss_from_config(config)
    metrics_tracker = BinaryChangeMetrics()
    
    print(f"\nStarting Evaluation on Test Set ({len(test_dataset)} patches)...")
    test_metrics = validate(model, test_loader, criterion, device, metrics_tracker)
    
    print("\n" + "="*30)
    print(f"[{config['model']['name']}] TEST SET RESULTS")
    print("="*30)
    print(f"Loss : {test_metrics['loss']:.4f}")
    print(f"F1   : {test_metrics['f1']:.4f}")
    if 'iou' in test_metrics:
        print(f"IoU  : {test_metrics['iou']:.4f}")
    if 'precision' in test_metrics:
        print(f"Prec : {test_metrics['precision']:.4f}")
    if 'recall' in test_metrics:
        print(f"Rec  : {test_metrics['recall']:.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
