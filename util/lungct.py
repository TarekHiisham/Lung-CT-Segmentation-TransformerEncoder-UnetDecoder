
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

category_ids = {
    'Lung_R': 1,
    'Lung_L': 2
}
class LungCT(Dataset):
    def __init__(
        self,
        data_dir,
        split,
        transform = None,
        shift = (10, 30),
        sample_size=(64, 64, 64),
        replica=32
    ):
        self.data_path = (os.path.join(data_dir, split) if os.path.isdir(os.path.join(data_dir, split)) else data_dir)
        assert os.path.isdir(self.data_path)
        self.files = sorted(glob.glob(os.path.join(self.data_path, '*.npz')))

        if not self.files:
            raise FileNotFoundError(
                f'No NPZ files found in {self.data_path}'
            )

        self.split = split
        self.transform = transform
        self.shift = shift
        self.sample_size = sample_size
        self.replica = replica
    @staticmethod
    def _normalize(image, lb=-1000.0, hb=600.0):
        HU_MIN, HU_MAX = lb, hb, 
        image = np.clip(image, HU_MIN, HU_MAX)
        image = (image - HU_MIN) / (HU_MAX - HU_MIN)
        return image
    
    @staticmethod
    def _crop(voxel, center, sample_size):
        D, H, W = voxel.shape
        pd, ph, pw = sample_size
        cd, ch, cw = center
        d1 = cd - pd // 2
        h1 = ch - ph // 2
        w1 = cw - pw // 2

        # Keep patch inside volume boundaries
        d1 = max(0, min(d1, D - pd))
        h1 = max(0, min(h1, H - ph))
        w1 = max(0, min(w1, W - pw))

        return voxel[d1:d1+pd, h1:h1+ph, w1:w1+pw]
    def __len__(self):
        if self.split != 'train':
            return len(self.files)
        else:
            return len(self.files) * self.replica
        
    def __getitem__(self, idx):
        idx = idx % len(self.files)

        file_path = self.files[idx]

        try:
            with np.load(file_path) as data:
                voxel = np.asarray(data['image'], dtype=np.float32)

                lung_l = np.asarray(data['Lung_L']) > 0
                lung_r = np.asarray(data['Lung_R']) > 0
                lungs = [lung_l, lung_r]

                mask  = np.zeros(data['image'].shape, dtype=np.uint8)
                mask[(lung_l > 0) | (lung_r > 0)] = 1
                
        except Exception as e:
            raise RuntimeError(f"Error loading {file_path}: {e}") from e

        if self.split=='train':
            order = np.random.permutation(2)

            selected_lung = next((lungs[i] for i in order if np.any(lungs[i])), None)

            c = np.mean(np.where(selected_lung), axis=1).round().astype(int)
            shift_range = np.random.choice(self.shift, p=[0.7, 0.3])

            shift = np.random.randint(-shift_range, shift_range+1, size=3)
            c = c + shift
            voxel = self._crop(voxel, c, self.sample_size)
            mask = self._crop(mask, c, self.sample_size)
            
        if self.transform:
            voxel, mask = self.transform(voxel, mask)
        
        voxel = torch.from_numpy(self._normalize(voxel))
        mask = torch.from_numpy(mask).float()

        return voxel, mask