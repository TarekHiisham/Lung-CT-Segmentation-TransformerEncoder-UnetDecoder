import torch
import torch.nn.functional as F

@torch.no_grad()
def sliding_window_logits(model, volume, roi_size=(96,128,128), overlap=0.5, device='cuda'):
    """Predict one full [1,1,D,H,W] volume, blending overlapping windows."""
    assert volume.ndim == 5 and volume.shape[0] == 1
    _, _, d, h, w = volume.shape
    rd, rh, rw = roi_size
    pd, ph, pw = max(0,rd-d), max(0,rh-h), max(0,rw-w)
    pads = (pw//2, pw-pw//2, ph//2, ph-ph//2, pd//2, pd-pd//2)
    x = F.pad(volume, pads)
    _, _, D, H, W = x.shape
    def starts(n, r):
        step=max(1,int(r*(1-overlap)))
        vals=list(range(0,max(n-r,0)+1,step))
        if not vals or vals[-1] != n-r: vals.append(n-r)
        return vals
    ds, hs, ws = starts(D,rd), starts(H,rh), starts(W,rw)
    output = torch.zeros((1,1,D,H,W), dtype=torch.float32, device=device)
    count = torch.zeros_like(output)
    model.eval()
    for z in ds:
        for y in hs:
            for xx in ws:
                patch=x[:,:,z:z+rd,y:y+rh,xx:xx+rw].to(device, non_blocking=True)
                logits=model(patch).float()
                output[:,:,z:z+rd,y:y+rh,xx:xx+rw] += logits
                count[:,:,z:z+rd,y:y+rh,xx:xx+rw] += 1
    output = output / count.clamp_min(1)
    z0,y0,x0=pads[4],pads[2],pads[0]
    return output[:,:,z0:z0+d,y0:y0+h,x0:x0+w]
