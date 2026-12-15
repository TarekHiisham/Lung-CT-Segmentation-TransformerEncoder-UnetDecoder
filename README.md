# LCTSC 3D Transformer–U-Net

The project aims to introduce an approach for the Lung CT Segmentation Challenge 2017 (LCTSC).

## 1. Dataset Processing
Take a look at this repository: https://github.com/AI-For-Experimental-And-Applied-Physics/LCTSCProject2024.git to get insight into how to prepare the npz from DICOM files, and the processed data can be found here: https://drive.google.com/drive/folders/1N4J2T6Do3GvyIKRtR_9ahjIz5jHSWDhN?usp=sharing

## 2. Architecture

`models/transunet3d.py` implements a 3D Transformer encoder + U-Net decoder:
1. 3D convolutional feature stem and three downsampling stages create multi-scale skip features.
2. A 3D patch embedding maps the `/8` feature map to `/16` tokens.
3. The Transformer encoder uses canonical pre-normalized Vision Transformer blocks: multi-head self-attention, residual connections, LayerNorm, and an MLP. Learned 3D positional embeddings are interpolated to the current token grid.
4. The decoder upsamples progressively and concatenates the corresponding encoder features at `/8`, `/4`, `/2`, and full resolution.
5. A 1×1×1 convolution produces one-channel binary segmentation logits.

This is a 3D adaptation of the ViT encoder / U-Net skip-decoder pattern. It is not a pretrained model; all weights are initialized and learned from scratch. The convolutional skip pathway is retained to preserve local anatomical detail while attention models longer-range context.

## 3. Install and train

```bash
!python train.py --data_path /content/dataset \
                --points_path /content/points \
                --resume /content/drive/MyDrive/checkpoint-170.pth \
                --lr 3e-4 \
                --accum_iter=2 \
                --output_dir /content/drive/MyDrive/model \
                --log_dir    /content/drive/MyDrive/model \
                --epochs 300 \
                --batch_size 32 \
                --num_workers 2 \
                --warmup_epochs 5
```
