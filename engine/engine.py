import torch
from .inference import sliding_window_logits
from .metrics import dice_score


def soft_dice_loss(logits, target, eps=1e-6):
    probs=torch.sigmoid(logits)
    dims=(1,2,3,4)
    inter=(probs*target).sum(dims)
    denom=probs.sum(dims)+target.sum(dims)
    return 1-((2*inter+eps)/(denom+eps)).mean()



def train_one_epoch(model, loader, optimizer, scaler, device, epoch, args, writer=None):
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    steps = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        x = batch['image'].to(device, non_blocking=True)
        y = batch['mask'].to(device, non_blocking=True)

        use_amp = args.amp and device.type == 'cuda'

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):
            logits = model(x)

            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y
            )
            dloss = soft_dice_loss(logits, y)

            loss = (
                args.bce_weight * bce +
                args.dice_weight * dloss
            ) / args.accum_iter

        # Calculate hard Dice on the training batch
        with torch.no_grad():
            pred = torch.sigmoid(logits) >= args.threshold
            target = y >= 0.5

            dims = (1, 2, 3, 4)
            intersection = (pred & target).sum(dim=dims)
            denominator = pred.sum(dim=dims) + target.sum(dim=dims)

            dice = (
                2.0 * intersection.float() + 1e-6
            ) / (denominator.float() + 1e-6)

            total_dice += dice.mean().item()

        scaler.scale(loss).backward()

        if (step + 1) % args.accum_iter == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.clip_grad
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * args.accum_iter
        steps += 1

    avg_loss = total_loss / max(steps, 1)
    avg_dice = total_dice / max(steps, 1)

    # Save training metrics to TensorBoard
    if writer:
        writer.add_scalar('train/loss', avg_loss, epoch)
        writer.add_scalar('train/dice', avg_dice, epoch)

    return {
        'loss': avg_loss,
        'dice': avg_dice
    }

@torch.no_grad()
def evaluate(model, loader, device, args, epoch=0, writer=None):
    model.eval(); patient_dices=[]
    for batch in loader:
        x=batch['image'].to(device); y=batch['mask'].to(device)
        logits=sliding_window_logits(model,x,args.roi_size,args.overlap,device)
        pred=torch.sigmoid(logits)>=args.threshold
        # Dice is computed once over the restored complete patient volume.
        patient_dices.append(dice_score(pred[0,0].cpu(),y[0,0].cpu()))
    mean_dice=sum(patient_dices)/max(1,len(patient_dices))
    if writer: writer.add_scalar('val/patient_mean_dice',mean_dice,epoch)
    return {'dice':mean_dice,'patient_dice':patient_dices}
