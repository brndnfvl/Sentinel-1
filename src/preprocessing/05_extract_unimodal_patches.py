import h5py
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
from tqdm import tqdm

def extract_unimodal_patches(
    s1_path: str,
    s2_path: str,
    label_path: str,
    output_dir: str,
    patch_size: int = 256,
    stride: int = 128
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # We will save separate h5 files for S1 and S2 datasets
    s1_h5_path = out_dir / "s1_dataset.h5"
    s2_h5_path = out_dir / "s2_dataset.h5"
    
    # Open rasters
    with rasterio.open(s1_path) as src_s1, \
         rasterio.open(s2_path) as src_s2, \
         rasterio.open(label_path) as src_label:
        
        width = src_label.width
        height = src_label.height
        
        print(f"Rasters opened. Dimensions: {width}x{height}")
        
        n_cols = (width - patch_size) // stride + 1
        n_rows = (height - patch_size) // stride + 1
        
        with h5py.File(s1_h5_path, 'w') as f_s1, h5py.File(s2_h5_path, 'w') as f_s2:
            
            # S1: T1 (3 bands), T2 (3 bands)
            s1_t1_ds = f_s1.create_dataset('t1', shape=(0, 3, patch_size, patch_size), maxshape=(None, 3, patch_size, patch_size), dtype='float32')
            s1_t2_ds = f_s1.create_dataset('t2', shape=(0, 3, patch_size, patch_size), maxshape=(None, 3, patch_size, patch_size), dtype='float32')
            s1_label_ds = f_s1.create_dataset('label', shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size), dtype='int64')
            
            # S2: T1 (6 bands), T2 (6 bands)
            s2_t1_ds = f_s2.create_dataset('t1', shape=(0, 6, patch_size, patch_size), maxshape=(None, 6, patch_size, patch_size), dtype='float32')
            s2_t2_ds = f_s2.create_dataset('t2', shape=(0, 6, patch_size, patch_size), maxshape=(None, 6, patch_size, patch_size), dtype='float32')
            s2_label_ds = f_s2.create_dataset('label', shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size), dtype='int64')
            
            valid_patches = 0
            
            for row in tqdm(range(n_rows), desc="Extracting patches"):
                for col in range(n_cols):
                    x = col * stride
                    y = row * stride
                    window = Window(x, y, patch_size, patch_size)
                    
                    label = src_label.read(1, window=window)
                    s1_data = src_s1.read(window=window)
                    s2_data = src_s2.read(window=window)
                    
                    # Skip if nodata/padding
                    if np.all(s1_data == 0) or np.all(s2_data == 0):
                        continue
                    
                    # Decode as per GEE script
                    s1_t1 = (s1_data[0:3].astype(np.float32) / 100.0)
                    s1_t2 = (s1_data[3:6].astype(np.float32) / 100.0)
                    
                    s2_t1 = (s2_data[0:6].astype(np.float32) / 10000.0)
                    s2_t2 = (s2_data[6:12].astype(np.float32) / 10000.0)
                    
                    # Append S1
                    s1_t1_ds.resize(valid_patches + 1, axis=0)
                    s1_t2_ds.resize(valid_patches + 1, axis=0)
                    s1_label_ds.resize(valid_patches + 1, axis=0)
                    s1_t1_ds[valid_patches] = s1_t1
                    s1_t2_ds[valid_patches] = s1_t2
                    s1_label_ds[valid_patches] = label.astype(np.int64)
                    
                    # Append S2
                    s2_t1_ds.resize(valid_patches + 1, axis=0)
                    s2_t2_ds.resize(valid_patches + 1, axis=0)
                    s2_label_ds.resize(valid_patches + 1, axis=0)
                    s2_t1_ds[valid_patches] = s2_t1
                    s2_t2_ds[valid_patches] = s2_t2
                    s2_label_ds[valid_patches] = label.astype(np.int64)
                    
                    valid_patches += 1
            
            print(f"Extraction complete! Saved {valid_patches} patches.")

if __name__ == "__main__":
    base_dir = Path("c:/data_thesis/data_raw")
    extract_unimodal_patches(
        s1_path=str(base_dir / "Sentinel1_Stack_2020_2021.tif"),
        s2_path=str(base_dir / "Sentinel2_Stack_2020_2021.tif"),
        label_path=str(base_dir / "Ground_Truth_2020_2021.tif"),
        output_dir="c:/data_thesis/data_processed/unimodal_patches"
    )
