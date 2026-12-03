import math
import sys
from typing import Iterable
from metrics import dice_score
from inference import sliding_window_logits
import torch
import torch.nn.functional as F

import util.misc as misc
import util.lr_sched as lr_sched

class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predict, target):

        predict = torch.sigmoid(predict)

        predict = predict.reshape(predict.shape[0], -1)
        target = target.reshape(target.shape[0], -1).float()

        intersection = (predict * target).sum(dim=1)
        denominator = (predict.pow(2).sum(dim=1) + target.pow(2).sum(dim=1))

        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)

        return 1 - dice.mean()

def train_one_epoch(model: torch.nn.Module, criterion: dict,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20
    criterion_vox = criterion['vox_criterion']
    criterion_dice = criterion['dice_criterion']

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (voxel, mask) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        voxel = voxel.to(device, non_blocking=True).unsqueeze(1)
        mask = mask.to(device, non_blocking=True).unsqueeze(1)

        with torch.amp.autocast('cuda', enabled=False):
            logits = model(voxel)

            loss_vox = criterion_vox(logits, mask)
            loss_dice = criterion_dice(logits, mask)
            
            loss = 0.05*loss_vox + loss_dice

        loss_value = loss.item()

        dice = dice_score(logits, mask)

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        
        if device.type == 'cuda':
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        metric_logger.update(loss_vox=loss_vox.item())
        metric_logger.update(loss_dice=loss_dice.item())

        metric_logger.update(dice=dice)

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device):

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    for voxel, mask in metric_logger.log_every(data_loader, 50, header):

        voxel = voxel.to(device, non_blocking=True).unsqueeze(1)
        mask = mask.to(device, non_blocking=True).unsqueeze(1)

        # compute output
        with torch.amp.autocast('cuda', enabled=False):

            logits = sliding_window_logits(model, voxel)

        dice = dice_score(logits, mask)

        batch_size = voxel.shape[0]
        metric_logger.meters['dice'].update(dice, n=batch_size)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* dice {dice.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(dice=metric_logger.dice))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}