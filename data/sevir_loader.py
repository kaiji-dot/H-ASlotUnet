
import os
import glob
import random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm
from collections import defaultdict

class SEVIR20kmDataset(Dataset):
    
    def __init__(self, data_dirs, t_in=10, t_out=10, frame_ranges=None, resize=128, seq_ids=None):
        self.t_in = t_in
        self.t_out = t_out
        self.resize = resize
        
        if frame_ranges is None:
            frame_ranges = [(5, 25), (25, 45)]
        self.frame_ranges = frame_ranges
        
        self.samples = []
        for data_dir in data_dirs:
            if not os.path.exists(data_dir):
                print(f"Warning: {data_dir} does not exist")
                continue
            
            png_files = glob.glob(os.path.join(data_dir, '*.png'))
            
            seq_dict = defaultdict(list)
            for png_file in png_files:
                basename = os.path.basename(png_file)
                parts = basename.split('_')
                if len(parts) >= 2:
                    seq_id = parts[1]
                    seq_dict[seq_id].append(png_file)
            
            if seq_ids is not None:
                seq_ids = set(seq_ids)
                seq_dict = {sid: files for sid, files in seq_dict.items() if sid in seq_ids}
            
            for seq_id, files in seq_dict.items():
                sorted_files = sorted(files, key=lambda x: int(os.path.basename(x).split('_')[2].split('.')[0]))
                
                for start_idx, end_idx in frame_ranges:
                    if end_idx <= len(sorted_files):
                        self.samples.append((sorted_files, start_idx, end_idx))
        
        print(f"Loaded {len(self.samples)} samples from {data_dirs}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        seq_files, start_idx, end_idx = self.samples[idx]
        
        selected_files = seq_files[start_idx:end_idx]
        
        frames = []
        for img_file in selected_files:
            img = Image.open(img_file).convert('L')
            if self.resize:
                img = img.resize((self.resize, self.resize), Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0
            frames.append(arr)
        
        frames = np.stack(frames, axis=0)
        
        x = frames[:self.t_in]
        y = frames[self.t_in:]
        
        x = torch.from_numpy(x).unsqueeze(1)
        y = torch.from_numpy(y).unsqueeze(1)
        
        return x, y

def create_sevir20_dataloaders(train_years=[2017, 2018], val_year=2019,
                                batch_train=4, batch_val=4,
                                t_in=10, t_out=10,
                                frame_ranges=None, resize=128,
                                num_workers=4, drop_last=False, base_dir=None):
    base_dir = base_dir or os.environ.get('SEVIR_20KM_DIR', './datasets/sevir_20km')
    
    train_dirs = [os.path.join(base_dir, f'sevir_20_{year}') for year in train_years]
    train_dataset = SEVIR20kmDataset(
        data_dirs=train_dirs,
        t_in=t_in,
        t_out=t_out,
        frame_ranges=frame_ranges,
        resize=resize
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last
    )
    
    val_dir = os.path.join(base_dir, f'sevir_20_{val_year}')
    val_dataset = SEVIR20kmDataset(
        data_dirs=[val_dir],
        t_in=t_in,
        t_out=t_out,
        frame_ranges=frame_ranges,
        resize=resize
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_val,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last
    )
    
    return train_loader, val_loader

def _collect_sequence_ids(data_dirs):
    seq_ids = set()
    for data_dir in data_dirs:
        if not os.path.exists(data_dir):
            continue
        for png_file in glob.glob(os.path.join(data_dir, '*.png')):
            basename = os.path.basename(png_file)
            parts = basename.split('_')
            if len(parts) >= 2:
                seq_ids.add(parts[1])
    return sorted(seq_ids)

def _split_sequence_ids(seq_ids, val_ratio=1/6, seed=2026):
    rng = random.Random(seed)
    shuffled = list(seq_ids)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]
    return train_ids, val_ids

def create_sevir20_train_val_test_dataloaders(
        train_years=[2017, 2018],
        test_year=2019,
        val_ratio=1/6,
        split_seed=2026,
        batch_train=4, batch_val=4, batch_test=4,
        t_in=10, t_out=10,
        frame_ranges=None, resize=128,
        num_workers=4, drop_last=False, base_dir=None):
    base_dir = base_dir or os.environ.get('SEVIR_20KM_DIR', './datasets/sevir_20km')
    train_dirs = [os.path.join(base_dir, f'sevir_20_{year}') for year in train_years]
    test_dir = os.path.join(base_dir, f'sevir_20_{test_year}')

    all_seq_ids = _collect_sequence_ids(train_dirs)
    train_seq_ids, val_seq_ids = _split_sequence_ids(all_seq_ids, val_ratio=val_ratio, seed=split_seed)
    print(f"[Data split] total_sequences={len(all_seq_ids)}, train={len(train_seq_ids)}, val={len(val_seq_ids)}, test=2019")

    if frame_ranges is None:
        total = t_in + t_out
        frame_ranges = [(5, 5 + total), (5 + total, 5 + 2 * total)]

    train_dataset = SEVIR20kmDataset(
        data_dirs=train_dirs, t_in=t_in, t_out=t_out,
        frame_ranges=frame_ranges, resize=resize, seq_ids=train_seq_ids)
    val_dataset = SEVIR20kmDataset(
        data_dirs=train_dirs, t_in=t_in, t_out=t_out,
        frame_ranges=frame_ranges, resize=resize, seq_ids=val_seq_ids)
    test_dataset = SEVIR20kmDataset(
        data_dirs=[test_dir], t_in=t_in, t_out=t_out,
        frame_ranges=frame_ranges, resize=resize)

    train_loader = DataLoader(train_dataset, batch_size=batch_train, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=batch_val, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=drop_last)
    test_loader = DataLoader(test_dataset, batch_size=batch_test, shuffle=False,
                             num_workers=num_workers, pin_memory=True, drop_last=drop_last)

    return train_loader, val_loader, test_loader
