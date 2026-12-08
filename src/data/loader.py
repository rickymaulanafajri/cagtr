import os
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset, DataLoader

class StandardScaler:
    """
    Standard Z-Score Scaler fit strictly on training data.
    """
    def __init__(self, mean=0.0, std=1.0, target_channel=2):
        self.mean = mean
        self.std = std
        self.target_channel = target_channel

    def fit(self, data):
        # data shape: (T, N, F) or (N_samples, T_in, N, F)
        if isinstance(data, np.ndarray) and data.ndim >= 1:
            num_channels = data.shape[-1]
            self.target_channel = min(self.target_channel, num_channels - 1)
        self.mean = np.mean(data, axis=(0, 1) if data.ndim == 3 else (0, 1, 2), keepdims=True)
        self.std = np.std(data, axis=(0, 1) if data.ndim == 3 else (0, 1, 2), keepdims=True)
        # Avoid division by zero
        self.std = np.where(self.std == 0, 1.0, self.std)

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data, target_channel=None):
        ch = self.target_channel if target_channel is None else target_channel
        if isinstance(self.mean, np.ndarray) and self.mean.ndim >= 1 and self.mean.shape[-1] > ch:
            mean_target = self.mean[..., ch:ch+1]
            std_target = self.std[..., ch:ch+1]
        else:
            mean_target = self.mean
            std_target = self.std
        return data * std_target + mean_target


class TrafficDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def load_dataset(file_path):
    """
    Step 1: H5 / NPZ Dataset Input & Reader
    Step 2: Data Validation
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    ext = os.path.splitext(file_path)[-1].lower()
    
    if ext == '.h5':
        try:
            with h5py.File(file_path, 'r') as f:
                # Common H5 structures in traffic benchmarks
                if 'df' in f:
                    data = f['df']['block0_values'][:]
                elif 'speed' in f:
                    data = f['speed']['block0_values'][:]
                else:
                    first_key = list(f.keys())[0]
                    if isinstance(f[first_key], h5py.Group) and 'block0_values' in f[first_key]:
                        data = f[first_key]['block0_values'][:]
                    else:
                        data = f[first_key][:]
        except Exception as e:
            # Fallback to pandas
            df = pd.read_hdf(file_path)
            data = df.values
    elif ext == '.npz':
        try:
            npz_data = np.load(file_path)
            if 'data' in npz_data:
                data = npz_data['data']
            else:
                first_key = list(npz_data.keys())[0]
                data = npz_data[first_key]
        except ValueError:
            npz_data = np.load(file_path, allow_pickle=True)
            if 'data' in npz_data:
                data = npz_data['data']
            else:
                first_key = list(npz_data.keys())[0]
                data = npz_data[first_key]
    else:
        raise ValueError(f"Unsupported file format: {ext}. Expected .h5 or .npz")

    # Ensure shape is (T, N, F)
    if data.ndim == 2:
        data = np.expand_dims(data, axis=-1)
    elif data.ndim != 3:
        raise ValueError(f"Unexpected data dimensions: {data.ndim}. Expected 2 or 3 dims.")

    # Step 2: Data Validation
    num_nans = np.isnan(data).sum()
    num_infs = np.isinf(data).sum()
    if num_nans > 0 or num_infs > 0:
        print(f"[Data Validation Warning] Dataset contains {num_nans} NaNs and {num_infs} Infs. Replacing with 0.0.")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"[Dataset Loaded] Path: {os.path.basename(file_path)}, Shape: {data.shape} (Timesteps, Nodes, Features)")
    return data


def generate_sliding_window(data, window_in=12, window_out=12, target_channel=2):
    """
    Step 4: Sliding Window (Historical Traffic)
    Generates (X, Y) pairs where:
      X: (Num_samples, window_in, N, F)
      Y: (Num_samples, window_out, N, 1) - target is target_channel
    """
    num_samples = len(data) - window_in - window_out + 1
    if num_samples <= 0:
        raise ValueError(f"Data length {len(data)} is too short for window_in={window_in} and window_out={window_out}")

    # Fallback if dataset has fewer channels than target_channel
    actual_channel = min(target_channel, data.shape[-1] - 1)

    x_list = []
    y_list = []
    for i in range(num_samples):
        x_list.append(data[i : i + window_in])
        y_list.append(data[i + window_in : i + window_in + window_out, :, actual_channel : actual_channel + 1])

    X = np.array(x_list)
    Y = np.array(y_list)
    return X, Y


def get_dataloaders(file_path, window_in=12, window_out=12, batch_size=32, train_ratio=0.7, val_ratio=0.15, target_channel=None, data_fraction=1.0):
    """
    Complete Pipeline Steps 1 - 4:
    1. Load H5/NPZ
    2. Data Validation
    3. Normalization (fit scaler on train split)
    4. Sliding Window & DataLoader construction
    """
    raw_data = load_dataset(file_path)

    if data_fraction is not None and 0.0 < data_fraction < 1.0:
        orig_len = len(raw_data)
        new_len = int(orig_len * data_fraction)
        raw_data = raw_data[:new_len]
        print(
            f"[Dataset Subsample] Using {data_fraction * 100:.0f}% of {os.path.basename(file_path)} "
            f"({new_len} / {orig_len} timesteps)"
        )
    
    if target_channel is None:
        # Auto-detect target channel (2 for 3-channel speed datasets like pems04/pems08, 0 for others)
        if raw_data.ndim == 3 and raw_data.shape[-1] >= 3:
            target_channel = 2
        else:
            target_channel = 0

    actual_channel = min(target_channel, raw_data.shape[-1] - 1)
    
    # Split raw data temporally to prevent data leakage in scaling
    T = len(raw_data)
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    train_raw = raw_data[:train_end]
    val_raw = raw_data[train_end - window_in : val_end]
    test_raw = raw_data[val_end - window_in :]

    # Step 3: Normalization
    scaler = StandardScaler(target_channel=actual_channel)
    scaler.fit(train_raw)

    train_norm = scaler.transform(train_raw)
    val_norm = scaler.transform(val_raw)
    test_norm = scaler.transform(test_raw)

    # Step 4: Sliding Window
    X_train, Y_train = generate_sliding_window(train_norm, window_in, window_out, target_channel=actual_channel)
    X_val, Y_val = generate_sliding_window(val_norm, window_in, window_out, target_channel=actual_channel)
    X_test, Y_test = generate_sliding_window(test_norm, window_in, window_out, target_channel=actual_channel)

    train_dataset = TrafficDataset(X_train, Y_train)
    val_dataset = TrafficDataset(X_val, Y_val)
    test_dataset = TrafficDataset(X_test, Y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    num_nodes = raw_data.shape[1]
    in_dim = raw_data.shape[2]

    return train_loader, val_loader, test_loader, scaler, num_nodes, in_dim

