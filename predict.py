"""Run full-volume prediction on image-only NPZ files and save binary masks."""
import argparse, os, glob
import numpy as np, torch
from LCTSC_3D_TransUNet.model_tranunet import TransUNet3D
from datasets.lctsc_dataset import _normalize
from engine.inference import sliding_window_logits

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input_dir',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--output_dir',default='./outputs/predictions'); p.add_argument('--roi_size',type=int,nargs=3,default=[64,64,64])
    p.add_argument('--overlap',type=float,default=.5); p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--intensity_mode',choices=['zscore','ct','none'],default='zscore'); a=p.parse_args()
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(a.checkpoint,map_location=dev,weights_only=False); cfg=ck.get('args',{})
    model=TransUNet3D(base_channels=cfg.get('base_channels',24),embed_dim=cfg.get('embed_dim',192),depth=cfg.get('depth',4),heads=cfg.get('heads',6)).to(dev)
    model.load_state_dict(ck['model']); model.eval(); os.makedirs(a.output_dir,exist_ok=True)
    files=sorted(glob.glob(os.path.join(a.input_dir,'*.npz')))
    if not files: raise FileNotFoundError(f'No NPZ files in {a.input_dir}')
    for path in files:
        with np.load(path) as data:
            image=np.asarray(data['image'],dtype=np.float32)
            voxel_size=np.asarray(data['pixel_dim']) if 'pixel_dim' in data.files else np.ones(3,dtype=np.float32)
        x=torch.from_numpy(_normalize(image,a.intensity_mode)[None,None]).to(dev)
        with torch.no_grad():
            logits=sliding_window_logits(model,x,tuple(a.roi_size),a.overlap,dev)
            mask=(torch.sigmoid(logits[0,0].cpu())>=a.threshold).numpy().astype(np.uint8)
        out=os.path.join(a.output_dir,os.path.basename(path))
        np.savez_compressed(out,mask=mask,pixel_dim=voxel_size)
        print(f'Saved {out} | shape={mask.shape} | foreground={int(mask.sum())}')
if __name__=='__main__': main()
