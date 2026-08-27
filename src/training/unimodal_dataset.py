import h5py
import torch
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
from typing import Tuple

class UnimodalDataset(Dataset):
    """
    Dataset for Unimodal (S1 only or S2 only) Change Detection.
    Expects patches to be stored in an HDF5 file with 't1', 't2', 'label' datasets.
    """
    def __init__(self, h5_path: str, augment: bool = True):
        self.h5_path = h5_path
        self.augment = augment
        self.h5_file = None
        
        with h5py.File(h5_path, 'r') as f:
            self.n_samples = f['t1'].shape[0]
            
    def __len__(self):
        return self.n_samples
        
    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r')
            
        t1 = self.h5_file['t1'][idx]
        t2 = self.h5_file['t2'][idx]
        label = self.h5_file['label'][idx]
        
        t1_tensor = torch.from_numpy(t1).float()
        t2_tensor = torch.from_numpy(t2).float()
        label_tensor = torch.from_numpy(label).long()
        
        # Heuristic normalization based on channel count
        if t1_tensor.shape[0] == 3: # S1 (VV, VH, ratio)
            # VV and VH are typically [-25, 0] dB
            # Normalize approximately to [0, 1]
            t1_tensor = (t1_tensor + 25.0) / 25.0
            t2_tensor = (t2_tensor + 25.0) / 25.0
            t1_tensor = torch.clamp(t1_tensor, 0.0, 1.0)
            t2_tensor = torch.clamp(t2_tensor, 0.0, 1.0)
        elif t1_tensor.shape[0] == 6: # S2 (B2, B3, B4, B8, NDVI, NBR)
            # S2 reflectance is already roughly [0, 1], NDVI/NBR [-1, 1]
            # Clip for safety
            t1_tensor = torch.clamp(t1_tensor, -1.0, 1.0)
            t2_tensor = torch.clamp(t2_tensor, -1.0, 1.0)
            
        if self.augment:
            t1_tensor, t2_tensor, label_tensor = self._augment(t1_tensor, t2_tensor, label_tensor)
            
        return {
            't1': t1_tensor,
            't2': t2_tensor,
            'label': label_tensor
        }
        
    def _augment(self, t1: torch.Tensor, t2: torch.Tensor, label: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if random.random() > 0.5:
            t1 = torch.flip(t1, dims=[-1])
            t2 = torch.flip(t2, dims=[-1])
            label = torch.flip(label, dims=[-1])
            
        if random.random() > 0.5:
            t1 = torch.flip(t1, dims=[-2])
            t2 = torch.flip(t2, dims=[-2])
            label = torch.flip(label, dims=[-2])
            
        if random.random() > 0.5:
            k = random.randint(1, 3)
            t1 = torch.rot90(t1, k, dims=[-2, -1])
            t2 = torch.rot90(t2, k, dims=[-2, -1])
            label = torch.rot90(label, k, dims=[-2, -1])
            
        return t1, t2, label
        
    def close(self):
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None

def create_unimodal_loaders(h5_path: str, batch_size: int = 8, num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Creates dataloaders for the unimodal dataset.
    You will need to split your single H5 file into Train/Val sets.
    For simplicity, this function uses a random split on the dataset.
    """
    dataset = UnimodalDataset(h5_path, augment=True)
    
    # Simple 80/20 train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    # Disable augmentations for validation set by wrapping
    val_dataset.dataset.augment = False
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader
