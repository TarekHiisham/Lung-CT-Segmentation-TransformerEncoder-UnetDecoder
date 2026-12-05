import argparse
import csv
import glob
import os

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.metrics import compute_dice, compute_hausdorff_distance
from scipy import ndimage

from model_tranunet import TransUNet3D
from util.lungct import LungCT


def load_model(path, device, heads=None):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    saved = ckpt.get('args') or {}
    saved = saved if isinstance(saved, dict) else vars(saved)

    # sizes are read from the weights, so they always match the checkpoint
    blocks = {k.split('.')[2] for k in state if k.startswith('transformer.blocks.')}
    cfg = dict(base_channels=state['stem.0.weight'].shape[0],
               embed_dim=state['transformer.patch_embed.weight'].shape[0],
               depth=len(blocks),
               heads=heads or saved.get('heads', 8))     # heads cannot be read from weights
    model = TransUNet3D(**cfg)
    model.load_state_dict(state)
    print(f'model: {cfg} | checkpoint epoch: {ckpt.get("epoch", "?")}')
    return model.to(device).eval()


@torch.no_grad()
def predict_volume(model, image, device, args):
    x = np.ascontiguousarray(LungCT._normalize(image), dtype=np.float32)   # same as training
    x = torch.from_numpy(x)[None, None]                                    # [1,1,D,H,W]
    logits = sliding_window_inference(
        inputs=x, roi_size=tuple(args.roi_size), sw_batch_size=args.sw_batch_size,
        predictor=model, overlap=args.overlap, mode='gaussian',
        padding_mode='constant', cval=0.0, sw_device=device, device='cpu')
    return (torch.sigmoid(logits[0, 0]) > args.threshold).numpy().astype(np.uint8)


def keep_largest(mask, n):
    labels, count = ndimage.label(mask)
    if count <= n:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return np.isin(labels, np.argsort(sizes)[-n:] + 1).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output_dir', default='./outputs/predictions')
    p.add_argument('--roi_size', type=int, nargs=3, default=[64, 64, 64])
    p.add_argument('--overlap', type=float, default=0.5)
    p.add_argument('--sw_batch_size', type=int, default=8)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--heads', type=int, default=None)
    p.add_argument('--keep_largest', type=int, default=0, help='0 = off')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    model = load_model(args.checkpoint, device, args.heads)
    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, '*.npz')))
    if not files:
        raise FileNotFoundError(f'No NPZ files in {args.input_dir}')

    rows = []
    for path in files:
        name = os.path.basename(path)
        with np.load(path) as data:
            image = np.asarray(data['image'], dtype=np.float32)
            extra = {'pixel_dim': data['pixel_dim']} if 'pixel_dim' in data.files else {}
            gt = None
            if 'Lung_L' in data.files and 'Lung_R' in data.files:
                gt = ((data['Lung_L'] > 0) | (data['Lung_R'] > 0)).astype(np.uint8)

        mask = predict_volume(model, image, device, args)
        if args.keep_largest:
            mask = keep_largest(mask, args.keep_largest)
        np.savez_compressed(os.path.join(args.output_dir, name), mask=mask, **extra)

        if gt is None:
            print(f'{name}: shape={mask.shape} foreground={int(mask.sum())}')
            continue
        pred_t = torch.from_numpy(mask)[None, None].float()
        gt_t = torch.from_numpy(gt)[None, None].float()
        dice = compute_dice(pred_t, gt_t, include_background=True).item()
        hd95 = compute_hausdorff_distance(pred_t, gt_t, include_background=True,
                                          percentile=95).item()
        rows.append((name, dice, hd95))
        print(f'{name}: dice={dice:.4f} hd95={hd95:.2f} voxels')

    if rows:
        with open(os.path.join(args.output_dir, 'metrics.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['case', 'dice', 'hd95_voxels'])
            w.writerows(rows)
        values = np.array([r[1:] for r in rows], dtype=float)
        for i, label in enumerate(['dice', 'hd95 (voxels)']):
            v = values[np.isfinite(values[:, i]), i]
            if len(v):
                print(f'mean {label}: {v.mean():.4f} +/- {v.std():.4f}  (n={len(v)}/{len(rows)})')


if __name__ == '__main__':
    main()