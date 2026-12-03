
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
        shift = (10, 25),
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
    def _crop(voxel, center, sample_size):
        D, H, W = voxel.shape
        pd, ph, pw = sample_size
        cd, ch, cw = center
        d1 = cd - pd // 2
        h1 = ch - ph // 2
        w1 = cw - pw // 2

        d2 = d1 + pd
        h2 = h1 + ph
        w2 = w1 + pw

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
                mask  = np.zeros(data['image'].shape, dtype=np.uint8)
                for c, i in category_ids.items():
                    mask[data[c]>0] = i
        except Exception as e:
            print(e)
            print(file_path)

        if self.split=='train':
            selected_mask = np.random.choice(list(category_ids.values())).astype(np.int8)
            c = np.mean(np.where(mask==selected_mask), axis=1).round().astype(int)
            
            if np.random.rand() < 0.7:
                shift_range = np.min(self.shift)
            else:
                shift_range = np.max(self.shift)

            shift = np.random.randint(-shift_range, shift_range+1, size=3)
            c = c + shift
            voxel = self._crop(voxel, c, self.sample_size)
            mask = self._crop(mask, c, self.sample_size)
            
        if self.transform:
            voxel, mask = self.transform(voxel, mask)
        
        voxel = torch.from_numpy(voxel)
        mask = torch.from_numpy(mask).float()
        return voxel, mask