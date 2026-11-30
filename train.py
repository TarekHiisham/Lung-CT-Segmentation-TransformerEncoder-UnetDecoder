import argparse, os, csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from models.transunet3d import TransUNet3D
from datasets.lctsc_dataset import LCTSCNPZDataset
from engine.engine import train_one_epoch, evaluate
from util.lr_sched import adjust_learning_rate
from util.lr_decay import param_groups_lrd
from util.misc import seed_everything, save_checkpoint, load_checkpoint


def parse_args():
    p=argparse.ArgumentParser('LCTSC 3D Transformer U-Net training')
    p.add_argument('--data_path',default='./data'); p.add_argument('--output_dir',default='./outputs/run1')
    p.add_argument('--epochs',type=int,default=300); p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--accum_iter',type=int,default=1); p.add_argument('--num_workers',type=int,default=2)
    p.add_argument('--roi_size',type=int,nargs=3,default=[64,64,64])
    p.add_argument('--base_channels',type=int,default=24); p.add_argument('--embed_dim',type=int,default=192)
    p.add_argument('--depth',type=int,default=4); p.add_argument('--heads',type=int,default=6); p.add_argument('--dropout',type=float,default=0.0)
    p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--min_lr',type=float,default=1e-6)
    p.add_argument('--weight_decay',type=float,default=1e-4); p.add_argument('--layer_decay',type=float,default=0.9)
    p.add_argument('--warmup_epochs',type=int,default=10); p.add_argument('--clip_grad',type=float,default=1.0)
    p.add_argument('--bce_weight',type=float,default=0.5); p.add_argument('--dice_weight',type=float,default=0.5)
    p.add_argument('--overlap',type=float,default=0.5); p.add_argument('--threshold',type=float,default=0.5)
    p.add_argument('--intensity_mode',choices=['zscore','ct','none'],default='zscore')
    p.add_argument('--foreground_probability',type=float,default=0.7); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',default=''); p.add_argument('--no_amp',action='store_true')
    return p.parse_args()


def main():
    args=parse_args(); args.roi_size=tuple(args.roi_size); args.amp=not args.no_amp
    seed_everything(args.seed); os.makedirs(args.output_dir,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds=LCTSCNPZDataset(args.data_path,'train',args.roi_size,True,args.intensity_mode,args.foreground_probability)
    val_ds=LCTSCNPZDataset(args.data_path,'val',args.roi_size,False,args.intensity_mode)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,
                            pin_memory=device.type=='cuda',drop_last=False,persistent_workers=args.num_workers>0)
    val_loader=DataLoader(val_ds,batch_size=1,shuffle=False,num_workers=0)
    model=TransUNet3D(base_channels=args.base_channels,embed_dim=args.embed_dim,depth=args.depth,heads=args.heads,dropout=args.dropout).to(device)
    groups=param_groups_lrd(model,args.weight_decay,args.layer_decay)
    optimizer=torch.optim.AdamW(groups,lr=args.lr)
    scaler=torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    start=0; best=0.0
    if args.resume:
        ckpt=load_checkpoint(args.resume,model,optimizer,device); start=ckpt['epoch']+1; best=ckpt.get('best_dice',0.0)
    writer=SummaryWriter(os.path.join(args.output_dir,'tensorboard'))
    csv_path=os.path.join(args.output_dir,'history_st_ep19.csv')
    write_header=not os.path.exists(csv_path)
    with open(csv_path,'a',newline='') as f:
        log=csv.writer(f)
        if write_header:
            log.writerow([
                'epoch',
                'lr',
                'train_loss',
                'train_dice',
                'val_patient_mean_dice'
                ])
        for epoch in range(start,args.epochs):
            lr=adjust_learning_rate(optimizer,epoch,args)
            train_stats=train_one_epoch(model,train_loader,optimizer,scaler,device,epoch,args,writer)
            val_stats=evaluate(model,val_loader,device,args,epoch,writer)
            
            score = val_stats['dice']
            
            print(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"lr={lr:.2e} | "
                f"Train Loss={train_stats['loss']:.4f} | "
                f"Train Dice={train_stats['dice']:.4f} | "
                f"Val Dice={score:.4f}",
                flush=True
            )

            log.writerow([
                epoch + 1,
                lr,
                train_stats['loss'],
                train_stats['dice'],
                score])
            f.flush()
            save_checkpoint(os.path.join(args.output_dir,'last.pth'),model,optimizer,epoch,best,args)
            if score>best:
                best=score; save_checkpoint(os.path.join(args.output_dir,'best.pth'),model,optimizer,epoch,best,args)
            if device.type=='cuda': torch.cuda.empty_cache()
    writer.close(); print(f'Best validation patient-mean Dice: {best:.4f}')

if __name__=='__main__': main()
