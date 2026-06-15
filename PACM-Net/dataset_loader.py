# dataset_loader.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import scipy.io as io
import os

# 调制类型名称（严格按数据集描述顺序）
MODULATION_TYPES = [
    'LFM', '2FSK', '4FSK', '8FSK', 'Costas',
    '2PSK', '4PSK', '8PSK', 'Barker', 'Huffman',
    'Frank', 'P1', 'P2', 'P3', 'P4', 'Px',
    'Zadoff-Chu', 'T1', 'T2', 'T3', 'T4',
    'NM', 'Noise'
]


class DeepRadarDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        self.data_dir = data_dir
        self.mode = mode

        # 根据mode确定文件后缀
        suffix = 'train' if mode == 'train' else ('val' if mode == 'val' else 'test')

        print(f"正在加载 {mode} 数据集...")

        # 1. 加载X文件（h5格式）
        x_path = os.path.join(data_dir, f'X_{suffix}.mat')
        with h5py.File(x_path, 'r') as f:
            x_key = f'X_{suffix}'
            data = np.array(f[x_key], dtype='float32')

        # 2. 加载Y文件（mat格式）
        y_path = os.path.join(data_dir, f'Y_{suffix}.mat')
        y_mat = io.loadmat(y_path)
        y_key = f'Y_{suffix}'
        y_data = y_mat[y_key]
        if len(y_data.shape) > 1:
            self.labels = np.argmax(y_data, axis=1).astype(np.int64)
        else:
            self.labels = y_data.astype(np.int64).flatten()

        # 3. 加载lbl文件（mat格式）
        lbl_path = os.path.join(data_dir, f'lbl_{suffix}.mat')
        lbl_mat = io.loadmat(lbl_path)
        lbl_key = f'lbl_{suffix}'
        lbl_data = lbl_mat[lbl_key]
        self.snrs = lbl_data[:, 1].astype(np.float32)

        # 4. 数据形状修正（确保为N×1024×2）
        if data.shape[0] == 2 and data.shape[1] == 1024:
            data = np.transpose(data, (2, 1, 0))
        elif data.shape[1] == 2 and data.shape[2] == 1024:
            data = np.transpose(data, (0, 2, 1))

        # 5. 数据归一化（关键改进：按每个样本归一化）
        # 原来的全局归一化效果不好，改为按每个样本归一化
        for i in range(len(data)):
            data[i] = (data[i] - np.mean(data[i])) / (np.std(data[i]) + 1e-8)

        self.data = data

        # 6. 打乱数据
        n_samples = len(self.data)
        inds = np.arange(n_samples)
        np.random.seed(1961)
        np.random.shuffle(inds)

        self.data = self.data[inds]
        self.labels = self.labels[inds]
        self.snrs = self.snrs[inds]

        print(f"  加载完成. 数据形状: {self.data.shape}, 标签范围: 0-{len(MODULATION_TYPES) - 1}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        snr = torch.tensor(self.snrs[idx], dtype=torch.float32)
        return x, y, snr
