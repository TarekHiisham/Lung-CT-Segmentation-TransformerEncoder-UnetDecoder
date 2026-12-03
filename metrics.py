import torch

def dice_score(prediction, target, eps=1e-7):
    """Global binary Dice for one complete patient volume."""
    prediction = torch.sigmoid(prediction)
    p = prediction > 0.5
    g = target.bool()
    tp = (p & g).sum(dtype=torch.float64)
    denom = p.sum(dtype=torch.float64) + g.sum(dtype=torch.float64)
    if denom == 0: return 1.0
    return float((2.0 * tp / (denom + eps)).item())
