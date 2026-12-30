import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import json
from pathlib import Path

## ================================================================================
def main():
    sn = SqueezeNet()
    return

## ================================================================================
def huber(pred, target):
    return F.huber_loss(pred, target, delta=3)

# ---------------------------------------------------------------------------------
def mse(pred, target):
    loss = F.mse_loss(pred, target)
    return loss

# ---------------------------------------------------------------------------------
def wt_mse(pred, target):
    wt = torch.abs(target)
    return F.mse_loss(pred, target, weight=wt)

# ---------------------------------------------------------------------------------
def quantile(pred, target, alpha=0.95):
    diff = pred - target
    return torch.mean(torch.where(diff > 0, (1 - alpha) * diff, alpha * torch.abs(diff)))

# ---------------------------------------------------------------------------------
# Multi-quantile utilities.  Predictions/targets live in the standardized
# log1p(precip) space produced by OTPrecipDataset.  Each channel of a
# multi-quantile prediction estimates one conditional quantile; the mean
# pinball over the grid is a proper score (optimum = the true conditional
# quantile function at each grid level) and a discrete CRPS proxy.
# q0.99 anchors the top edge of quantile_mean: without it the flat
# [0.95, 1] edge undercredits the heavy tail (mm means read ~40% low on
# this target); with it the bias is ~6% (measured on train quantiles).
QUANTILE_GRID = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]

def _grid_tensor(grid, like):
    # (1, K, 1, ..., 1): quantile weights broadcast along every non-channel dim
    return torch.as_tensor(grid, dtype=like.dtype, device=like.device).view(
        (1, -1) + (1,) * max(like.dim() - 2, 0)
    )

# ---------------------------------------------------------------------------------
def multi_quantile(pred, target, grid=QUANTILE_GRID, weights=None):
    """Mean pinball loss over ``grid``.

    pred   (B, K, H, W) or (rows, K): channel/col k estimates the grid[k] quantile.
    target (B, 1, H, W) or (rows, 1): broadcasts along the channel dimension.

    weights: optional length-K channel weights (default: uniform).  A
    TRAINING-only knob -- it scales each channel's gradient share without
    changing what any channel converges to (pinball is proper per channel).
    All scoring conventions (pinball_per_quantile, the baselines ladder,
    coverage) stay uniform regardless.  Suggested for the 7-level grid:
    [1,1,1,1,1,1,0.2] -> q99 at ~0.03 (its downstream stake), shared channels
    near their 6-grid weight.
    """
    diff = pred - target
    w = _grid_tensor(grid, pred)
    loss = torch.where(diff > 0, (1 - w) * diff, w * (-diff))
    if weights is None:
        return torch.mean(loss)
    cw = torch.as_tensor(weights, dtype=pred.dtype, device=pred.device)
    cw = (cw / cw.sum()).view((1, -1) + (1,) * max(pred.dim() - 2, 0))
    return torch.mean((loss * cw).sum(dim=1))

# ---------------------------------------------------------------------------------
def pinball_per_quantile(pred, target, grid=QUANTILE_GRID):
    """Per-channel pinball averaged over every dim but the channel; returns (K,)."""
    diff = pred - target
    w = _grid_tensor(grid, pred)
    loss = torch.where(diff > 0, (1 - w) * diff, w * (-diff))
    return loss.mean(dim=(0,) + tuple(range(2, loss.dim())))

# ---------------------------------------------------------------------------------
def quantile_mean(pred, grid=QUANTILE_GRID):
    """Conditional-mean estimate by trapezoid integration of the quantile function.

    Edge intervals [0, grid[0]] and [grid[-1], 1] are held at the nearest
    fitted level; the lower edge is exact for this zero-inflated target (the
    ~<=0.6 conditional quantile is log1p(0)).

    Space matters: fed standardized log1p channels this estimates
    E[log1p(Y)|X] (a geometric-type mean after expm1 -- strongly below the
    arithmetic mean by Jensen).  Feed channels unstandardized to mm FIRST for
    an arithmetic E[Y|X] estimate (see test_model.MeanFieldAdapter(space=...)).
    Diagnostic use only -- score models with multi_quantile /
    pinball_per_quantile.
    """
    a = _grid_tensor(grid, pred)
    widths = (a[0, 1:, 0, 0] - a[0, :-1, 0, 0]).view(1, -1, 1, 1)
    inner = (0.5 * (pred[:, :-1] + pred[:, 1:]) * widths).sum(dim=1, keepdim=True)
    return a[0, :1] * pred[:, :1] + inner + (1 - a[0, -1:]) * pred[:, -1:]

# ---------------------------------------------------------------------------------
def neg_relu(pred):
    return torch.mean(F.relu(-1 * pred))  # relu set neg values to 0 --> switch

# ---------------------------------------------------------------------------------
def neg_pen(pred):
    return torch.sum(torch.where(pred < 0, 1, 0))

# ---------------------------------------------------------------------------------
def mae(pred, target):
    return F.l1_loss(pred, target)

# ---------------------------------------------------------------------------------
def wt_mae(pred, target):
    wt = torch.where(target <= MIN, MIN, target)
    wt = torch.where(wt >= MAX, MAX, wt)
    l1 = torch.mean(wt * torch.abs(pred - target))
    return l1

# ---------------------------------------------------------------------------------
def pcc(pred, target):
    t = torch.exp(target) - 1
    mt = torch.mean(t, dim=(2, 3), keepdim=True)
    ts = t - mt
    p = torch.exp(pred) - 1
    mp = torch.mean(p, dim=(2, 3), keepdim=True)
    ps = p - mp
    eps = 0
    pcc_loss = torch.sum(ps * ts) / torch.sqrt(torch.sum(ps ** 2) * torch.sum(ts ** 2) + eps)
    return 1 - pcc_loss

# ---------------------------------------------------------------------------------
def fft(pred, target):
    p = pred - torch.mean(pred, dim=(2, 3), keepdim=True)
    t = target - torch.mean(target, dim=(2, 3), keepdim=True)
    fft_pred = torch.abs(torch.fft.fft2(p, norm='ortho'))
    fft_target = torch.abs(torch.fft.fft2(t, norm='ortho'))
    fft_wt = torch.log(1 + F.l1_loss(fft_pred, fft_target, reduction='none'))
    fft_loss = F.l1_loss(fft_pred, fft_target, weight=fft_wt)
    return fft_loss

# ---------------------------------------------------------------------------------
def cross_entropy(pred, target):
    target = target.to(torch.long)
    loss = F.cross_entropy(pred, target)#, weight=wt)
    return loss

# ---------------------------------------------------------------------------------
def dice(pred, target):
    a = pred.contiguous().view(-1)
    b = target.contiguous().view(-1)
    return 1 - (2 * (a * b).sum() + 1e-5) / (a.sum() + b.sum() + 1e-5)
    
# ---------------------------------------------------------------------------------
def comp_loss_fn(pred, target):
    mse_loss = mse(pred, target)
    #mae_loss = mae(pred, target)
    fft_loss = fft(pred, target)
    #return mse_loss + 0.25 * fft_loss
    return mse_loss + 0.35 * fft_loss

# ---------------------------------------------------------------------------------
def unstd(pred, mn, std):
    return pred * std + mn 

# ---------------------------------------------------------------------------------
def linex(pred, target, a=-0.5):
    diff = pred - target
    return torch.mean(torch.exp(a * diff) - a * diff - 1)

# ---------------------------------------------------------------------------------
class SqueezeNet(nn.Module):
    """SqueezeNet/Perceptual Loss
    
    Parameters
    ----------
    conv_index : str
        Convolutional layer in VGG model to use as perceptual output

    """
    def __init__(self, model_name, conv_index: str = 'mid'):
        super(SqueezeNet, self).__init__()
        weights = torchvision.models.SqueezeNet1_0_Weights.DEFAULT
        features = torchvision.models.squeezenet1_0(weights=weights).features
        self.transforms = weights.transforms()
        modules = [m for m in features]
        # 0: Conv, 1: ReLU, 2: MaxPool, 3-5: "Fire", 6: MaxPool, 7-10: "Fire", 11: MaxPool, 12: Fire
        if conv_index == 'start':
            self.sn = nn.Sequential(*modules[:3])
        elif conv_index == 'mid':
            self.sn = nn.Sequential(*modules[:8])
        elif conv_index == 'late':
            self.sn = nn.Sequential(*modules[:11])
        elif conv_index == 'full':
            self.sn = nn.Sequential(*modules)

        with open(Path.cwd().parent/'models'/model_name/'norm_vars.json', 'r') as f:
            stats = json.load(f)
            self.p_mn = stats['precipitationmn']
            self.p_std = stats['precipitationstd']
            self.log1p_mn = stats['precipitation_log1p_mn']
            self.log1p_std = stats['precipitation_log1p_std']
        self.u_zero = -self.log1p_mn / self.log1p_std

        #vgg_mean = (0.485, 0.456, 0.406)
        #vgg_std = (0.229, 0.224, 0.225)
        #self.sub_mean = common.MeanShift(rgb_range, vgg_mean, vgg_std)
        # self.sn.requires_grad = False
        for p in self.sn.parameters():
            p.requires_grad_(False)
        self.sn.eval()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute SqueezeNet/Perceptual loss between Super-Resolved and High-Resolution

        Parameters
        ----------
        sr : torch.Tensor
            Super-Resolved model output tensor
        hr : torch.Tensor
            High-Resolution image tensor

        Returns
        -------
        loss : torch.Tensor
            Perceptual VGG loss between sr and hr

        """
        def _forward(x):
            #x = self.sub_mean(x)
            x = self.sn(x)
            return x

        mse_loss = mse(pred, target)  # standardized log1p space
        quantile_loss = quantile(pred, target, alpha=0.95)
        #q2_loss = quantile(pred, target, alpha=0.95)
        #fft = fft(pred, target)
        #mae_loss = mae(pred, target)
        #linex_loss = linex(pred, target, a=-0.1)
        #pcc = pcc(pred, target)

        # pred/target are standardized log1p(precip). Penalize predictions
        # below log1p(0) (i.e. physically negative) in physical units.
        log_pred = pred * self.log1p_std + self.log1p_mn
        log_targ = target * self.log1p_std + self.log1p_mn
        targ_phys = torch.expm1(torch.clamp(log_targ, max=10.0)).clamp_min(0)
        # base weight 1 for spatial structure; upweight wet/high-intensity pixels
        wt = 1.0 + 1. * torch.tanh(targ_phys / 3.0)  # tune 0.5 / 5.0
        huber_loss = (F.huber_loss(pred, target, delta=2., reduction='none') * wt).mean()
        neg_pen_loss = F.relu(-torch.expm1(torch.clamp(log_pred, max=0.0))).mean()

        # SqueezeNet perceptual input is already normalized log1p(precip).
        # Clamp below log1p(0) to match the old physical clamp at 0 mm.
        _pred = torch.cat([torch.clamp(pred, min=self.u_zero)] * 3, dim=1)
        _target = torch.cat([target] * 3, dim=1)
        #_pred = self.transforms(_pred)
        #_target = self.transforms(_target)
        _pred = _forward(_pred)  # should this also be with torch.no_grad() when validating.?

        with torch.no_grad():
            _target = _forward(_target.detach())

        perceptual_loss = F.mse_loss(_pred, _target)  # formerly mse!

        #print(f'Perceptual: {1e-3 * perceptual_loss.item()}', f'MAE: {mae_loss.item()}')
                #, f'Q1: {quantile_loss.item() * 5}', f'Q2: {2 * q2_loss.item()}', f'ReLU: {neg_pen_loss.item()}')
        ## R1
        return 1e-3 * perceptual_loss, huber_loss, neg_pen_loss, quantile_loss
        # + 5 * quantile_loss \
        # + 2 * q2_loss \
        # + neg_pen_loss

## ================================================================================
if __name__ == '__main__':
    main()
