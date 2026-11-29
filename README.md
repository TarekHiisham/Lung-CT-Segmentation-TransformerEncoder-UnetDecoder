# LCTSC 3D Transformer–U-Net

A PyTorch project for binary lung segmentation from 3D LCTSC CT volumes stored as one `.npz` file per patient. The code follows the separation of concerns in [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) (model / engine / dataset / utilities / entry point), while replacing its shape autoencoder and diffusion workflow with supervised volumetric segmentation.

## 1. Dataset layout

```text
data/
  train/
    patient_001.npz
    patient_002.npz
  val/
    patient_101.npz
  test/                  # optional, labels may be absent only if you adapt evaluation
    patient_201.npz
```

Each labelled NPZ must contain:
- `image`: 3D NumPy array `[D,H,W]`.
- Either `Lung_R` and `Lung_L` (binary arrays, foreground value 1), **or** a combined `mask` (or `label`) array.
- Optional `pixel_dim`: three voxel spacings. Preserved by the dataset adapter for later physical-space analysis.

The mask is built as `(Lung_R == 1) | (Lung_L == 1)`, exactly matching the supplied data-handling logic. The dataset class is a PyTorch `Dataset` analogue of the supplied Keras `Sequence`: it enumerates NPZ files, returns image/mask tensors with a channel dimension, exposes voxel-size methods, and shuffles through the DataLoader.

**Important:** split by patient, never by slice or patch. The validation directory must contain held-out patients. Do not place a patient's volume in both train and validation.

## 2. Architecture

`models/transunet3d.py` implements a 3D Transformer encoder + U-Net decoder:
1. 3D convolutional feature stem and three downsampling stages create multi-scale skip features.
2. A 3D patch embedding maps the `/8` feature map to `/16` tokens.
3. The Transformer encoder uses canonical pre-normalized Vision Transformer blocks: multi-head self-attention, residual connections, LayerNorm, and an MLP. Learned 3D positional embeddings are interpolated to the current token grid.
4. The decoder upsamples progressively and concatenates the corresponding encoder features at `/8`, `/4`, `/2`, and full resolution.
5. A 1×1×1 convolution produces one-channel binary segmentation logits.

This is a 3D adaptation of the ViT encoder / U-Net skip-decoder pattern. It is not a pretrained model; all weights are initialized and learned from scratch. The convolutional skip pathway is retained to preserve local anatomical detail while attention models longer-range context.

## 3. Augmentation and regularization

Training uses fixed-size 3D crops (foreground-centered sampling with probability 0.7), synchronized flips on all three axes, optional 90-degree in-plane rotations only when the two in-plane crop dimensions match, mild intensity scaling/shifting, and low-amplitude Gaussian noise. Spatial transforms are always applied identically to image and mask. There is no elastic deformation or independent mask transform.

With only 36 training patients, use patient-level validation, moderate model capacity, early monitoring, and avoid treating patches as independent validation samples. Start with the defaults, then reduce ROI size / base channels / embedding dimension if GPU memory is insufficient.

## 4. Install and train

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python train.py --data_path ./data --epochs 300 --batch_size 1 \
  --roi_size 96 128 128 --num_workers 2
```

Windows PowerShell (single line):
```powershell
python train.py --data_path .\data --epochs 300 --batch_size 1 --roi_size 96 128 128 --num_workers 0
```

Outputs are written to `outputs/run1/`: `best.pth`, `last.pth`, `history.csv`, and TensorBoard logs. Resume with `--resume ./outputs/run1/last.pth`.

### GPU memory adjustments

If CUDA runs out of memory, try in this order:
```bash
python train.py --batch_size 1 --accum_iter 2 --roi_size 64 96 96 --base_channels 16 --embed_dim 128 --depth 3 --heads 4
```

The default ROI dimensions should be divisible by 16. For anisotropic voxels or a different preprocessed grid, adjust `--roi_size` to your volume shape and memory budget. The model also aligns odd intermediate shapes by interpolation, but divisible-by-16 inputs are preferable.

## 5. Learning-rate policy

The training entry point keeps the original repository's modular training style and retains warm-up + cosine learning-rate decay, AdamW, weight decay, optional layer-wise learning-rate decay, gradient accumulation, gradient clipping, mixed precision, checkpointing, and TensorBoard logging. The layer-wise groups are adapted to the `transformer.blocks` hierarchy in this model.

## 6. Evaluation protocol (patient-level Dice)

Validation and evaluation use sliding-window inference to cover each complete patient volume, blend overlapping logits, restore the original delivered grid, threshold the reconstructed probability volume, and compute **one binary Dice value per patient**:

`DSC = 2 * TP / (2 * TP + FP + FN)`

No per-patch or per-slice Dice is averaged to create the reported score. The main validation metric is the unweighted mean of the patient-level Dice scores. This makes each patient contribute once regardless of volume size.

```bash
python evaluate.py --data_path ./data --split val \
  --checkpoint ./outputs/run1/best.pth
```

The script writes one row per patient to `outputs/patient_dice.csv`.

## 7. Visual inspection

```bash
python visualize.py --npz ./data/val/patient_101.npz \
  --checkpoint ./outputs/run1/best.pth --output ./outputs/patient_101_overlay.png
```

The overlay shows ground truth contours in green and predictions in red on central axial, coronal, and sagittal slices. Inspect multiple patients and include difficult cases, not only the best Dice case.

## 8. Files

- `train.py`: training entry point and arguments.
- `evaluate.py`: full-volume patient-level evaluation.
- `visualize.py`: three-plane visual inspection.
- `models/transunet3d.py`: 3D ViT encoder and U-Net decoder.
- `datasets/lctsc_dataset.py`: NPZ loading, binary mask creation, crops, augmentation.
- `engine/engine.py`: training, loss, full-volume validation.
- `engine/inference.py`: sliding-window reconstruction.
- `engine/metrics.py`: binary Dice.
- `util/lr_sched.py`, `util/lr_decay.py`, `util/misc.py`: schedule, layer decay, reproducibility/checkpoints.

## Assumptions to verify before a long run

1. Array axes are consistently `[D,H,W]` for all patients and masks match images exactly.
2. `pixel_dim` ordering matches the array-axis ordering if you later use it for physical-space metrics.
3. The `image` values are either raw CT HU (`--intensity_mode ct`) or suitable for per-volume z-score (`--intensity_mode zscore`, default). If already normalized, use `--intensity_mode none`.
4. The validation split is representative and patient-independent.
5. The delivered challenge evaluation grid matches the preprocessed arrays. If resampling back to a separate original grid is required, that inverse-resampling metadata and operation must be added before the official score is computed.

This archive contains the training code and example configuration, not the LCTSC data or pretrained weights. Run a one-batch smoke test and verify shapes / orientation / mask values before launching the full training.
