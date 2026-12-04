import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset


class LungCT(Dataset):
    """Reads arrays prepared by prepare_data.py: <name>_image.npy and <name>_mask.npy."""

    def __init__(self, data_dir, split, points_dir=None, transform=None,
                 shift=(10, 30), sample_size=(64, 64, 64), replica=32):
        sub = os.path.join(data_dir, split)
        self.data_path = sub if os.path.isdir(sub) else data_dir
        self.files = sorted(glob.glob(os.path.join(self.data_path, '*_image.npy')))
        if not self.files:
            raise FileNotFoundError(f'No *_image.npy files found in {self.data_path}')

        self.split = split
        self.transform = transform
        self.shift = shift
        self.sample_size = sample_size
        self.replica = replica

        self.points = []
        if split == 'train':
            assert points_dir is not None, 'points_dir is required for training'
            for f in self.files:
                name = os.path.basename(f).replace('_image.npy', '')
                with np.load(os.path.join(points_dir, name + '.npz')) as p:
                    self.points.append((p['lung'], p['border']))

    @staticmethod
    def _normalize(image, lb=-1000.0, hb=600.0):
        image = np.clip(image, lb, hb)
        return (image - lb) / (hb - lb)

    def _pick_center(self, idx, shape):
        mode = np.random.choice(3, p=[0.45, 0.45, 0.1])    # lung, border, random
        if mode < 2:
            pts = self.points[idx][mode]
            c = pts[np.random.randint(len(pts))]
            shift_range = np.random.choice(self.shift, p=[0.7, 0.3])
            return c + np.random.randint(-shift_range, shift_range + 1, size=3)
        return np.array([np.random.randint(p // 2, max(s - p // 2, p // 2) + 1)
                         for s, p in zip(shape, self.sample_size)])

    @staticmethod
    def _crop(voxel, center, sample_size, pad_value=0):
        pad = [(0, max(p - s, 0)) for s, p in zip(voxel.shape, sample_size)]
        if any(after for _, after in pad):
            voxel = np.pad(voxel, pad, constant_values=pad_value)
        start = [max(0, min(c - p // 2, s - p))
                 for c, p, s in zip(center, sample_size, voxel.shape)]
        return voxel[tuple(slice(a, a + p) for a, p in zip(start, sample_size))]

    def __len__(self):
        return len(self.files) * (self.replica if self.split == 'train' else 1)

    def __getitem__(self, idx):
        idx = idx % len(self.files)
        image_path = self.files[idx]
        voxel = np.load(image_path, mmap_mode='r')
        mask = np.load(image_path.replace('_image.npy', '_mask.npy'), mmap_mode='r')

        if self.split == 'train':
            c = self._pick_center(idx, voxel.shape)
            voxel = self._crop(voxel, c, self.sample_size, pad_value=-1000)
            mask = self._crop(mask, c, self.sample_size)

        voxel = np.array(voxel, dtype=np.float32)     
        mask = np.array(mask, dtype=np.uint8)

        if self.transform:
            voxel, mask = self.transform(voxel, mask)

        voxel = torch.from_numpy(self._normalize(voxel).astype(np.float32))
        mask = torch.from_numpy(mask).float()
        return voxel, mask