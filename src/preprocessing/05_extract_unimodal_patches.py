import h5py
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
from tqdm import tqdm

def create_h5_datasets(f, patch_size, channels):
    d = {}
    d['t1'] = f.create_dataset(
        't1', shape=(0, channels, patch_size, patch_size), maxshape=(None, channels, patch_size, patch_size), 
        dtype='float32', chunks=(1, channels, patch_size, patch_size), compression='lzf'
    )
    d['t2'] = f.create_dataset(
        't2', shape=(0, channels, patch_size, patch_size), maxshape=(None, channels, patch_size, patch_size), 
        dtype='float32', chunks=(1, channels, patch_size, patch_size), compression='lzf'
    )
    d['label'] = f.create_dataset(
        'label', shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size), 
        dtype='uint8', chunks=(1, patch_size, patch_size), compression='lzf'
    )
    return d

def append_to_h5(d, t1, t2, label, idx):
    d['t1'].resize(idx + 1, axis=0)
    d['t2'].resize(idx + 1, axis=0)
    d['label'].resize(idx + 1, axis=0)
    d['t1'][idx] = t1
    d['t2'][idx] = t2
    d['label'][idx] = label.astype(np.uint8)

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
        
        assert src_s1.width == src_s2.width == src_label.width, "Lebar raster tidak sama!"
        assert src_s1.height == src_s2.height == src_label.height, "Tinggi raster tidak sama!"
        assert src_s1.transform == src_label.transform, "Transform S1 tidak cocok dengan label!"
        assert src_s2.transform == src_label.transform, "Transform S2 tidak cocok dengan label!"
        
        width = src_label.width
        height = src_label.height
        
        print(f"Rasters opened and aligned. Dimensions: {width}x{height}")
        
        n_cols = (width - patch_size) // stride + 1
        n_rows = (height - patch_size) // stride + 1
        
        # Beri gap sebesar patch_size antar wilayah split (dalam satuan baris)
        # untuk mencegah data leakage karena overlap spasial.
        gap_rows = patch_size // stride
        
        train_row_limit = int(0.6 * n_rows)
        val_row_start = train_row_limit + gap_rows
        val_row_limit = val_row_start + int(0.2 * n_rows)
        test_row_start = val_row_limit + gap_rows
        
        # Open 6 separate files
        with h5py.File(out_dir / "s1_train.h5", 'w') as f_s1_train, \
             h5py.File(out_dir / "s1_val.h5", 'w') as f_s1_val, \
             h5py.File(out_dir / "s1_test.h5", 'w') as f_s1_test, \
             h5py.File(out_dir / "s2_train.h5", 'w') as f_s2_train, \
             h5py.File(out_dir / "s2_val.h5", 'w') as f_s2_val, \
             h5py.File(out_dir / "s2_test.h5", 'w') as f_s2_test:
            
            d_s1 = {
                'train': create_h5_datasets(f_s1_train, patch_size, 3),
                'val': create_h5_datasets(f_s1_val, patch_size, 3),
                'test': create_h5_datasets(f_s1_test, patch_size, 3)
            }
            d_s2 = {
                'train': create_h5_datasets(f_s2_train, patch_size, 6),
                'val': create_h5_datasets(f_s2_val, patch_size, 6),
                'test': create_h5_datasets(f_s2_test, patch_size, 6)
            }
            
            counts = {'train': 0, 'val': 0, 'test': 0}
            
            for row in tqdm(range(n_rows), desc="Extracting patches"):
                if row < train_row_limit:
                    split = 'train'
                elif val_row_start <= row < val_row_limit:
                    split = 'val'
                elif row >= test_row_start:
                    split = 'test'
                else:
                    continue # baris di zona gap, dilewati
                    
                    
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
                    
                    append_to_h5(d_s1[split], s1_t1, s1_t2, label, counts[split])
                    append_to_h5(d_s2[split], s2_t1, s2_t2, label, counts[split])
                    counts[split] += 1
            
            print(f"Extraction complete! Train: {counts['train']}, Val: {counts['val']}, Test: {counts['test']} patches per sensor.")

if __name__ == "__main__":
    base_dir = Path("c:/data_thesis/data_raw")
    extract_unimodal_patches(
        s1_path=str(base_dir / "Sentinel1_Stack_2020_2021.tif"),
        s2_path=str(base_dir / "Sentinel2_Stack_2020_2021.tif"),
        label_path=str(base_dir / "Ground_Truth_2020_2021.tif"),
        output_dir="c:/data_thesis/data_processed/unimodal_patches"
    )
