"""Evaluate best checkpoint; reports one Dice value per complete patient volume."""
import argparse, csv, os
import numpy as np, torch
from torch.utils.data import DataLoader
from models.transunet3d import TransUNet3D
from datasets.lctsc_dataset import LCTSCNPZDataset
from engine.inference import sliding_window_logits
from engine.metrics import dice_score

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data_path',default='./data'); p.add_argument('--checkpoint',default='./outputs/run1/best.pth')
    p.add_argument('--split',default='test',choices=['val','test']); p.add_argument('--output_csv',default='./outputs/patient_dice.csv')
    p.add_argument('--roi_size',type=int,nargs=3,default=[96,128,128]); p.add_argument('--overlap',type=float,default=.5)
    p.add_argument('--intensity_mode',choices=['zscore','ct','none'],default='zscore'); p.add_argument('--threshold',type=float,default=.5)
    a=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False); cfg=ck.get('args',{})
    model=TransUNet3D(base_channels=cfg.get('base_channels',24),embed_dim=cfg.get('embed_dim',192),depth=cfg.get('depth',4),heads=cfg.get('heads',6)).to(device)
    model.load_state_dict(ck['model']); model.eval()
    ds=LCTSCNPZDataset(a.data_path,a.split,tuple(a.roi_size),False,a.intensity_mode); loader=DataLoader(ds,batch_size=1,shuffle=False)
    os.makedirs(os.path.dirname(a.output_csv) or '.',exist_ok=True); rows=[]
    with torch.no_grad():
        for b in loader:
            x=b['image'].to(device); y=b['mask'][0,0]
            logits=sliding_window_logits(model,x,tuple(a.roi_size),a.overlap,device)
            pred=torch.sigmoid(logits[0,0].cpu())>=a.threshold
            d=dice_score(pred,y); pid=b['patient_id'][0]; rows.append((pid,d)); print(f'{pid}: Dice={d:.5f}')
    with open(a.output_csv,'w',newline='') as f:
        w=csv.writer(f); w.writerow(['patient_id','dice']); w.writerows(rows)
    print(f'Patient-mean Dice: {np.mean([r[1] for r in rows]):.5f}')
if __name__=='__main__': main()
