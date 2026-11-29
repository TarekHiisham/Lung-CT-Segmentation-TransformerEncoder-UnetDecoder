import random, numpy as np, torch

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_checkpoint(path, model, optimizer, epoch, best_dice, args):
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'epoch':epoch,'best_dice':best_dice,'args':vars(args)},path)

def load_checkpoint(path, model, optimizer=None, map_location='cpu'):
    ckpt=torch.load(path,map_location=map_location,weights_only=False)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None and 'optimizer' in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt
