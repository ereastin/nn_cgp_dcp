"""Verification scores for the multi-quantile precipitation model.

Repo-side and locally testable (torch only, no cluster dependencies). Three
score currencies, matching the three product types of the quantile store:

  per-channel pinball   proper score for each conditional-quantile channel
                        (importance as a function of rain intensity level)
  mean-field ETS        categorical score on the arithmetic mean field --
                        legacy-importance continuity (event: mean >= thresh)
  exceedance Brier      proper probabilistic counterpart of threshold-ETS
                        (event: observed >= thresh; forecast: P(Y >= t) from
                        the channels)

All scores are returned PER SAMPLE (per timestep) so importance statistics can
keep the full distribution (IQR, whiskers, outliers) rather than pre-averaged
scalars.  Sign conventions used by the importance battery:
  pinball / Brier importance = pert - ctrl        (positive = skill lost)
  ETS importance             = (ctrl - pert) / (ctrl + eps)   (legacy convention)
"""
import numpy as np
import torch


## ================================================================================
def ets(pred, target, thresh):
    """Equitable threat score (Gilbert skill score with the unbiased random
    correction), per sample.

    pred, target: (B, H, W) tensors; event = value >= thresh on both.
    Returns (B,) floats; NaN where undefined (no events of either kind, or a
    degenerate denominator).  ETS = 1 for a perfect forecast, 0 for random.
    """
    pred = torch.as_tensor(pred)
    target = torch.as_tensor(target)
    o = target >= thresh
    f = pred >= thresh
    a = (o & f).flatten(1).sum(1).float()          # hits
    ob = o.flatten(1).sum(1).float()               # observed events
    fo = f.flatten(1).sum(1).float()               # forecast events
    n = float(o[0].numel())
    a_ref = fo * ob / n                            # expected random hits
    denom = a + (ob - a) + (fo - a) - a_ref        # hits + misses + false alarms - a_ref
    num = a - a_ref
    out = num / denom.clamp_min(1e-12)
    return torch.where(denom > 0, out, torch.full_like(out, float('nan')))


## ================================================================================
def brier(p, target, thresh):
    """Mean (per sample) Brier score for the event target >= thresh given
    predicted probabilities p.  p, target: (B, H, W).  Returns (B,)."""
    y = (torch.as_tensor(target) >= thresh).float()
    return ((torch.as_tensor(p) - y) ** 2).flatten(1).mean(1)


## ================================================================================
def pinball_per_timestep(pred, target_std, grid):
    """Per-timestep, per-channel pinball (mean over pixels only).

    pred (B, K, H, W): standardized log1p quantile channels;
    target_std (B, H, W): standardized log1p observed precip.
    Returns (B, K).  Mean over the time axis reproduces
    loss.pinball_per_quantile exactly.
    """
    a = torch.as_tensor(grid, dtype=pred.dtype, device=pred.device).view(1, -1, 1, 1)
    diff = pred - target_std[:, None]
    loss = torch.where(diff > 0, (1 - a) * diff, a * (-diff))
    return loss.mean(dim=(2, 3))


## ================================================================================
def p_exceed_torch(q_mm, grid, t):
    """P(Y >= t | X) by monotone interpolation of the mm-space quantile channels.

    q_mm: (B, K, H, W) channels already unstandardized to mm.  Edge conventions
    match the analysis-notebook p_exceed: t <= q10 -> 1 - a0 (honest floor);
    t > q99 -> 0 (tail truncated above the fitted top level).
    """
    a = torch.as_tensor(grid, dtype=q_mm.dtype, device=q_mm.device).view(1, -1, 1, 1)
    B, K, H, W = q_mm.shape
    p = q_mm.new_full((B, H, W), float('nan'))
    for k in range(K - 1):
        lo, hi = q_mm[:, k], q_mm[:, k + 1]
        m = (lo <= t) & (t < hi) & torch.isnan(p)
        frac = (t - lo) / (hi - lo).clamp_min(1e-9)
        p = torch.where(m, 1.0 - (a[0, k] + frac * (a[0, k + 1] - a[0, k])), p)
    p = torch.where(torch.isnan(p) & (q_mm[:, 0] >= t), 1.0 - a[0, 0], p)
    p = torch.where(torch.isnan(p), torch.zeros_like(p), p)
    return p


## ================================================================================
def importance_stats(delta):
    """Summary stats of a per-timestep importance array (NaN-aware).

    Returns dict with mean/med/q25/q75 (IQR), whis_lo/whis_hi (1.5 x IQR
    whiskers) and n -- everything a box plot needs; keep the raw arrays too
    if outliers beyond the whiskers matter.
    """
    keys = ['mean', 'med', 'q25', 'q75', 'whis_lo', 'whis_hi']
    d = np.asarray(delta, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {k: float('nan') for k in keys} | {'n': 0}
    q25, q75 = np.percentile(d, [25, 75])
    iqr = q75 - q25
    return {
        'mean': float(d.mean()),
        'med': float(np.median(d)),
        'q25': float(q25),
        'q75': float(q75),
        'whis_lo': float(q25 - 1.5 * iqr),
        'whis_hi': float(q75 + 1.5 * iqr),
        'n': int(d.size),
    }
