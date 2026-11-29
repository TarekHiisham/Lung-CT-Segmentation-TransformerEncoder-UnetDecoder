"""NPZ dataset adapter for LCTSC volumes. One NPZ file = one patient volume."""
import os, glob, random
import numpy as np
import torch
from torch.utils.data import Dataset


def _make_mask(data):
    if 'mask' in data.files:
        return (data['mask'] > 0).astype(np.uint8)
    if 'label' in data.files:
        return (data['label'] > 0).astype(np.uint8)
    if 'Lung_R' not in data.files or 'Lung_L' not in data.files:
        raise KeyError("NPZ must contain 'mask', 'label', or both 'Lung_R' and 'Lung_L'.")
    return ((data['Lung_R'] == 1) | (data['Lung_L'] == 1)).astype(np.uint8)


def _normalize(image, mode='zscore'):
    x = np.asarray(image, dtype=np.float32)
    if mode == 'none': return x
    if mode == 'ct':
        x = np.clip(x, -1000.0, 400.0)
        return (x + 300.0) / 700.0
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip(x, lo, hi)
    mean, std = float(x.mean()), float(x.std())
    return (x - mean) / max(std, 1e-6)


def _pad_to_roi(image, mask, roi):
    pads = [(0, max(0, r-s)) for s, r in zip(image.shape, roi)]
    # symmetric padding avoids always shifting small structures to one side
    pads = [(p//2, p-p//2) for _, p in pads]
    return np.pad(image, pads, mode='constant'), np.pad(mask, pads, mode='constant')


def _crop_pair(image, mask, roi, foreground_probability=0.7):
    image, mask = _pad_to_roi(image, mask, roi)
    starts = []
    use_fg = mask.any() and random.random() < foreground_probability
    coords = np.argwhere(mask) if use_fg else None
    center = coords[random.randrange(len(coords))] if use_fg else None
    for axis, (size, r) in enumerate(zip(image.shape, roi)):
        if center is not None:
            start = int(center[axis]) - r//2
            start = min(max(start, 0), size-r)
        else:
            start = random.randint(0, size-r)
        starts.append(start)
    sl = tuple(slice(s, s+r) for s, r in zip(starts, roi))
    return image[sl], mask[sl]


class LCTSCNPZDataset(Dataset):
    """PyTorch equivalent of the supplied Keras Sequence.

    Expected files: data/{train,val}/*.npz. Keys: image and (Lung_R,Lung_L),
    or image and mask/label. Training returns fixed-size random 3D crops.
    Validation returns each complete patient volume (batch_size must be 1).
    """
    def __init__(self, data_path, split='train', roi_size=(96,128,128),
                 augment=True, intensity_mode='zscore', foreground_probability=0.7):
        self.data_path = os.path.join(data_path, split) if os.path.isdir(os.path.join(data_path, split)) else data_path
        self.files = sorted(glob.glob(os.path.join(self.data_path, '*.npz')))
        if not self.files: raise FileNotFoundError(f'No .npz files found in {self.data_path}')
        self.split, self.roi_size = split, tuple(roi_size)
        self.augment = bool(augment and split == 'train')
        self.intensity_mode = intensity_mode
        self.foreground_probability = foreground_probability
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        path = self.files[idx]
        with np.load(path) as data:
            image = np.asarray(data['image'], dtype=np.float32)
            mask = _make_mask(data)
            voxel_size = np.asarray(data['pixel_dim'], dtype=np.float32) if 'pixel_dim' in data.files else np.ones(3, np.float32)
        if image.ndim != 3 or mask.ndim != 3: raise ValueError(f'{path}: image and mask must be 3D, got {image.shape}, {mask.shape}')
        if image.shape != mask.shape: raise ValueError(f'{path}: image/mask shape mismatch: {image.shape} vs {mask.shape}')
        image = _normalize(image, self.intensity_mode)
        if self.split == 'train':
            image, mask = _crop_pair(image, mask, self.roi_size, self.foreground_probability)
            if self.augment:
                # Identical spatial transforms are applied to image and mask.
                for axis in range(3):
                    if random.random() < 0.5:
                        image, mask = np.flip(image, axis), np.flip(mask, axis)
                if image.shape[1] == image.shape[2] and random.random() < 0.5:
                    k = random.randint(0, 3)
                    image, mask = np.rot90(image, k, axes=(1,2)), np.rot90(mask, k, axes=(1,2))
                if random.random() < 0.5:
                    image = image * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
                if random.random() < 0.15:
                    image = image + np.random.normal(0, 0.03, image.shape).astype(np.float32)
        image = np.ascontiguousarray(image[None], dtype=np.float32)
        mask = np.ascontiguousarray(mask[None], dtype=np.float32)
        return {'image': torch.from_numpy(image), 'mask': torch.from_numpy(mask),
                'patient_id': os.path.splitext(os.path.basename(path))[0],
                'voxel_size': torch.as_tensor(voxel_size, dtype=torch.float32)}

    def get_voxel_sizes(self):
        values=[]
        for f in self.files:
            with np.load(f) as d: values.append(d['pixel_dim'] if 'pixel_dim' in d.files else np.ones(3))
        return np.asarray(values)
    def get_voxel_size(self, idx): return self.get_voxel_sizes()[idx]
