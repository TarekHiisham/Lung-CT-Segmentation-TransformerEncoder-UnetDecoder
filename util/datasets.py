import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .lungct import LungCT

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation


class Augmentation(object):

    def __init__(
        self,
        p_flip=0.3,
        p_shift=0.3,
        p_rot=0.3,
        p_noise=0.3,
        shift_range=5,       
        rotation_range=8,    
        noise_std=20         
    ):
        self.p_flip = p_flip
        self.p_shift = p_shift
        self.p_rot = p_rot
        self.p_noise = p_noise

        self.shift_range = shift_range
        self.rotation_range = rotation_range
        self.noise_std = noise_std

    def __call__(self, image, mask):

        image = image.numpy().copy()
        mask = mask.numpy().copy()

        # 1. Random Flip
        for axis in range(3):
            if np.random.rand() < self.p_flip:
                image = np.flip(image, axis=axis)
                mask = np.flip(mask, axis=axis)

        # 2. Random Shift
        if np.random.rand() < self.p_shift:
            translation = np.random.uniform(
                -self.shift_range,
                self.shift_range,
                size=3
            )
        else:
            translation = np.zeros(3)

        # 3. Random Rotation
        if np.random.rand() < self.p_rot:
            angles = np.random.uniform(
                -self.rotation_range,
                self.rotation_range,
                size=3
            )
            rotation = Rotation.from_euler(
                'xyz', angles, degrees=True
            ).as_matrix()
        else:
            rotation = np.eye(3)

        # Build one affine transformation
        center = (np.array(image.shape) - 1) / 2

        forward = np.eye(4)
        forward[:3, :3] = rotation
        forward[:3, 3] = center + translation - rotation @ center

        # Convert forward transform to output-to-input mapping
        pull = np.linalg.inv(forward)

        kwargs = dict(
            matrix=pull[:3, :3],
            offset=pull[:3, 3],
            output_shape=image.shape,
            mode='constant',
            prefilter=False
        )

        # Apply same geometry with different interpolation
        image = ndimage.affine_transform(
            image, order=1, cval=-1000, **kwargs
        )

        mask = ndimage.affine_transform(
            mask, order=0, cval=0, **kwargs
        )

        # 4. Gaussian Noise (image only)
        if np.random.rand() < self.p_noise:
            noise = np.random.normal(
                0, self.noise_std, image.shape
            ).astype(np.float32)

            image = image + noise

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        return image, mask


def build_voxel_mask_pair_dataset(split, args):
    if split == 'train':
        transform = Augmentation(p_flip=0.3, p_shift=0.3, p_rot=0.3, p_noise=0.3, shift_range=5, rotation_range=8, noise_std=20)
        return LungCT(args.data_path, split=split, transform=transform, shift=(10, 25), sample_size=(64, 64, 64))
    elif split == 'val':
        return LungCT(args.data_path, split=split, transform=None)
    else:
        return LungCT(args.data_path, split=split, transform=None)