"""3D Transformer encoder + U-Net decoder for binary lung segmentation."""
import torch
from torch import nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True), nn.GELU(),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True), nn.GELU(),
    )


class TransformerBlock3D(nn.Module):
    """Pre-norm ViT block: multi-head self-attention + MLP residuals."""
    def __init__(self, dim=256, heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))
    def forward(self, x):
        z = self.norm1(x)
        x = x + self.attn(z, z, z, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TransformerEncoder3D(nn.Module):
    """Patch-token transformer; positional grid is interpolated for arbitrary ROI sizes."""
    def __init__(self, in_ch=128, embed_dim=256, depth=6, heads=8, dropout=0.0):
        super().__init__()
        self.patch_embed = nn.Conv3d(in_ch, embed_dim, kernel_size=2, stride=2)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, 4, 4, 4))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock3D(embed_dim, heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        x = self.patch_embed(x)
        pos = F.interpolate(self.pos_embed, size=x.shape[2:], mode='trilinear', align_corners=False)
        x = x + pos
        b, c, d, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).transpose(1, 2).reshape(b, c, d, h, w)
        return x


class UpBlock3D(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2)
        self.fuse = conv_block(out_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class TransUNet3D(nn.Module):
    """Input/output: [B,1,D,H,W] -> [B,1,D,H,W] logits."""
    def __init__(self, in_channels=1, out_channels=1, base_channels=32,
                 embed_dim=256, depth=6, heads=8, dropout=0.0):
        super().__init__()
        b = base_channels
        self.stem = conv_block(in_channels, b)                 # full resolution
        self.down1 = nn.Sequential(nn.MaxPool3d(2), conv_block(b, b*2))
        self.down2 = nn.Sequential(nn.MaxPool3d(2), conv_block(b*2, b*4))
        self.down3 = nn.Sequential(nn.MaxPool3d(2), conv_block(b*4, b*4))
        self.transformer = TransformerEncoder3D(b*4, embed_dim, depth, heads, dropout)
        self.dec3 = UpBlock3D(embed_dim, b*4, b*4)             # /16 -> /8
        self.dec2 = UpBlock3D(b*4, b*4, b*2)                   # /8 -> /4
        self.dec1 = UpBlock3D(b*2, b*2, b)                     # /4 -> /2
        self.dec0 = UpBlock3D(b, b, b)                         # /2 -> full
        self.head = nn.Conv3d(b, out_channels, 1)
    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        z = self.transformer(s3)
        z = self.dec3(z, s3)
        z = self.dec2(z, s2)
        z = self.dec1(z, s1)
        z = self.dec0(z, s0)
        logits = self.head(z)
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(logits, size=x.shape[2:], mode='trilinear', align_corners=False)
        return logits


def transunet3d(**kwargs):
    return TransUNet3D(**kwargs)
