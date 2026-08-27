import h5py
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
from tqdm import tqdm

def create_h5_datasets(f, patch_size, s1_channels=3, s2_channels=6):
    d = {}
    # S1
    d['s1_t1'] = f.create_dataset('s1_t1', shape=(0, s1_channels, patch_size, patch_size), maxshape=(None, s1_channels, patch_size, patch_size), dtype='float32')
    d['s1_t2'] = f.create_dataset('s1_t2', shape=(0, s1_channels, patch_size, patch_size), maxshape=(None, s1_channels, patch_size, patch_size), dtype='float32')
    # S2
    d['s2_t1'] = f.create_dataset('s2_t1', shape=(0, s2_channels, patch_size, patch_size), maxshape=(None, s2_channels, patch_size, patch_size), dtype='float32')
    d['s2_t2'] = f.create_dataset('s2_t2', shape=(0, s2_channels, patch_size, patch_size), maxshape=(None, s2_channels, patch_size, patch_size), dtype='float32')
    # Label
    d['label'] = f.create_dataset('label', shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size), dtype='int64')
    return d

def append_to_h5(d, s1_t1, s1_t2, s2_t1, s2_t2, label, idx):
    for k in d.keys():
        d[k].resize(idx + 1, axis=0)
    d['s1_t1'][idx] = s1_t1
    d['s1_t2'][idx] = s1_t2
    d['s2_t1'][idx] = s2_t1
    d['s2_t2'][idx] = s2_t2
    d['label'][idx] = label.astype(np.int64)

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
    
    with rasterio.open(s1_path) as src_s1, \
         rasterio.open(s2_path) as src_s2, \
         rasterio.open(label_path) as src_label:
        
        width = src_label.width
        height = src_label.height
        
        print(f"Rasters opened. Dimensions: {width}x{height}")
        
        n_cols = (width - patch_size) // stride + 1
        n_rows = (height - patch_size) // stride + 1
        
        train_row_limit = int(0.6 * n_rows)
        val_row_limit = int(0.8 * n_rows)
        
        with h5py.File(out_dir / "train.h5", 'w') as f_train, \
             h5py.File(out_dir / "val.h5", 'w') as f_val, \
             h5py.File(out_dir / "test.h5", 'w') as f_test:
            
            d_train = create_h5_datasets(f_train, patch_size)
            d_val = create_h5_datasets(f_val, patch_size)
            d_test = create_h5_datasets(f_test, patch_size)
            
            counts = {'train': 0, 'val': 0, 'test': 0}
            
            for row in tqdm(range(n_rows), desc="Extracting patches"):
                if row < train_row_limit:
                    split, d_current = 'train', d_train
                elif row < val_row_limit:
                    split, d_current = 'val', d_val
                else:
                    split, d_current = 'test', d_test
                    
                for col in range(n_cols):
                    x = col * stride
                    y = row * stride
                    window = Window(x, y, patch_size, patch_size)
                    
                    label = src_label.read(1, window=window)
                    s1_data = src_s1.read(window=window)
                    s2_data = src_s2.read(window=window)
                    
                    if np.all(s1_data == 0) or np.all(s2_data == 0):
                        continue
                    
                    s1_t1 = (s1_data[0:3].astype(np.float32) / 100.0)
                    s1_t2 = (s1_data[3:6].astype(np.float32) / 100.0)
                    s2_t1 = (s2_data[0:6].astype(np.float32) / 10000.0)
                    s2_t2 = (s2_data[6:12].astype(np.float32) / 10000.0)
                    
                    append_to_h5(d_current, s1_t1, s1_t2, s2_t1, s2_t2, label, counts[split])
                    counts[split] += 1
            
            print(f"Extraction complete! Train: {counts['train']}, Val: {counts['val']}, Test: {counts['test']} patches.")

if __name__ == "__main__":
    base_dir = Path("c:/data_thesis/data_raw")
    extract_unimodal_patches(
        s1_path=str(base_dir / "Sentinel1_Stack_2020_2021.tif"),
        s2_path=str(base_dir / "Sentinel2_Stack_2020_2021.tif"),
        label_path=str(base_dir / "Ground_Truth_2020_2021.tif"),
        output_dir="c:/data_thesis/data_processed/unimodal_patches"
    )
