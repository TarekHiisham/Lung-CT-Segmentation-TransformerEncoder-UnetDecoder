import math

def adjust_learning_rate(optimizer, epoch, args):
    """Linear warm-up followed by cosine decay, with optional per-layer lr_scale."""
    if epoch < args.warmup_epochs:
        lr=args.lr*(epoch+1)/max(1,args.warmup_epochs)
    else:
        progress=(epoch-args.warmup_epochs)/max(1,args.epochs-args.warmup_epochs)
        lr=args.min_lr+(args.lr-args.min_lr)*0.5*(1+math.cos(math.pi*min(1.0,progress)))
    for group in optimizer.param_groups:
        group['lr']=lr*group.get('lr_scale',1.0)
    return lr
