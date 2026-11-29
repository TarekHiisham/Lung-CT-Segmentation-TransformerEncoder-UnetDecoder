"""Save central axial/coronal/sagittal overlays for a selected NPZ patient."""
import argparse, os
import numpy as np, torch
import matplotlib.pyplot as plt
from models.transunet3d import TransUNet3D
from datasets.lctsc_dataset import LCTSCNPZDataset
from engine.inference import sliding_window_logits

def main():
    p=argparse.ArgumentParser(); p.add_argument('--npz',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',default='./outputs/overlay.png'); p.add_argument('--roi_size',type=int,nargs=3,default=[96,128,128]); p.add_argument('--overlap',type=float,default=.5)
    a=p.parse_args(); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(a.checkpoint,map_location=dev,weights_only=False); cfg=ck.get('args',{})
    model=TransUNet3D(base_channels=cfg.get('base_channels',24),embed_dim=cfg.get('embed_dim',192),depth=cfg.get('depth',4),heads=cfg.get('heads',6)).to(dev)
    model.load_state_dict(ck['model']); model.eval()
    with np.load(a.npz) as d:
        image=d['image'].astype(np.float32); gt=((d['Lung_R']==1)|(d['Lung_L']==1)) if 'Lung_R' in d else (d['mask']>0)
    # Reuse dataset normalization exactly.
    from datasets.lctsc_dataset import _normalize
    x=torch.from_numpy(_normalize(image)[None,None]).to(dev)
    with torch.no_grad(): pred=(torch.sigmoid(sliding_window_logits(model,x,tuple(a.roi_size),a.overlap,dev))[0,0].cpu().numpy()>=.5)
    z,y,xidx=[s//2 for s in image.shape]
    fig,axs=plt.subplots(1,3,figsize=(15,5))
    views=[(image[z],gt[z],pred[z],'Axial'),(image[:,y,:],gt[:,y,:],pred[:,y,:],'Coronal'),(image[:,:,xidx],gt[:,:,xidx],pred[:,:,xidx],'Sagittal')]
    for ax,(im,g,q,title) in zip(axs,views):
        ax.imshow(im,cmap='gray'); ax.contour(g,levels=[.5],colors=['lime'],linewidths=.7); ax.contour(q,levels=[.5],colors=['red'],linewidths=.7); ax.set_title(title); ax.axis('off')
    fig.suptitle('Ground truth: green | Prediction: red'); fig.tight_layout(); os.makedirs(os.path.dirname(a.output) or '.',exist_ok=True); fig.savefig(a.output,dpi=160); print(a.output)
if __name__=='__main__': main()
