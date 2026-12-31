#!/usr/bin/env python
"""Multi-quantile scoreboard and head-init levels for a model directory.

Step 0 of the multi-quantile plan: fixes the evaluation metric (mean pinball
over QUANTILE_GRID on the scored split -- val by default, `--split test` for
the frozen test-2021 ladder, in standardized log1p space) and prints
the baseline ladder the CNN has to beat:

    global per-quantile climatology      one constant field per quantile
    per-pixel per-quantile climatology   empirical train quantiles per pixel
    linear 14-feature quantile regression
    MLP-14 quantile regression           <- the line to beat

Also writes ``models/<model>/quantile_levels.json``: the empirical train-set
quantile levels consumed by ``Simple(q_grid=...).init_quantile_levels()``
(see train.ipynb cell 9), so the CNN starts training from per-quantile
climatology.

The 14 local features are fixed by design -- they define the ladder: QV at
900/850/700/550 hPa, OMEGA at 850/700/550, T/U/V at 850, H at 550, 3x3
neighbourhood means of OMEGA550 and QV850, and the domain-mean OMEGA550, all
standardized with the model dir's norm_vars.json stats.  The probes are
ALWAYS fit on a seeded subsample of train timesteps and scored on every
timestep of the `--split` split; `quantile_levels.json` is always the
train-set empirical levels regardless of `--split` (a `--split test` run
rewrites the identical file).

`--drop-qw` runs the DELETION-ONLY restricted ladder for the noQW input
ablation: the QV/OMEGA features are removed and only T850/U850/V850/H550
survive (linear-4 / MLP-4 rows).  It is a mechanism diagnostic -- the
full-feature MLP-14 remains the line to beat for every model, including
noQW ones; the restricted run asks whether the convective features carry
marginal information for a simple local probe at all.

Usage (repo root, cusnn env):
    python baselines.py NNall_JJA_F00h [--grid 0.1,0.25,0.5,0.75,0.9,0.95]
                                       [--n-train 2400] [--epochs 12] [--seed 0]
                                       [--split {val,test}] [--drop-qw]

--grid selects the quantile grid (default: loss.QUANTILE_GRID) and rewrites
models/<model>/quantile_levels.json + the ladder for it; switching the model
between grids is therefore just a baselines.py run with the other --grid.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import file_utils as futils
from loss import QUANTILE_GRID, multi_quantile, pinball_per_quantile

scratch = Path('/scratch', 'eastinev') if os.environ.get('USER') == 'eastinev' else Path.home() / 'scratch'
MET_ZARR = str(scratch / 'cus.zarr')
PRECIP_ZARR = str(scratch / 'mswepv3.zarr')

VARS = ['QV', 'OMEGA', 'T', 'U', 'V', 'H']
LEV_SEL = [4, 6, 9, 11]      # zarr lev indices: 900, 850, 700, 550 hPa
LAT_HALO = slice(11, 70)     # 53x65 core (rows 14..66) + 3-px halo for nb means
LON_HALO = slice(37, 108)    # core cols 40..104 + 3-px halo
CORE = (slice(3, 56), slice(3, 68))

## canonical feature order -- keep in sync with build_features' feats list.
## The full 14 ARE the ladder.  FEATS_NOQW is the deletion-only ablation
## subset mirroring the noQW model's input restriction (QV/OMEGA features
## deleted; the surviving large-scale locals unchanged, nothing invented):
## the probe-side diagnostic for the input ablation, NOT a new line to beat.
FEAT_NAMES = ['QV900', 'QV850', 'QV700', 'QV550',
              'OM850', 'OM700', 'OM550',
              'T850', 'U850', 'V850', 'H550',
              'nbOM550', 'nbQV850', 'domOM550']
FEATS_FULL = list(range(len(FEAT_NAMES)))
FEATS_NOQW = [FEAT_NAMES.index(n) for n in ('T850', 'U850', 'V850', 'H550')]


## ================================================================================
def split_mask(split, times, t_strs):
    """Boolean timestep mask for a data-split week list (mirrors OTPrecipDataset)."""
    m = np.zeros(len(times), dtype=bool)
    for (y, mo, w) in t_strs:
        days = futils._get_wk_days_leap(y, mo, w)
        start, end = days[0], days[-1] + np.timedelta64(1, 'D')
        m |= (times >= start) & (times < end)
    return m


## ================================================================================
def nbmean(a):
    """3x3 neighbourhood mean over the core region; a is (N, 59, 71)."""
    k = torch.ones((1, 1, 3, 3)) / 9
    m = torch.nn.functional.conv2d(torch.from_numpy(a[:, None]).float(), k, padding=1)[:, 0].numpy()
    return m[:, CORE[0], CORE[1]]


## ================================================================================
def build_features(time_idx, mds, stats):
    """Standardized 14-feature stack for the given timestep indices -> (N, 14, 53, 65).

    Channel order is FEAT_NAMES (the ladder's fixed feature list, keep in
    sync).  --drop-qw selects a deletion-only subset AFTER this build, so
    this function always stacks all 14."""
    sel = mds.isel(time=time_idx, lev=LEV_SEL, lat=LAT_HALO, lon=LON_HALO)
    arr = {v: sel[v].values.astype(np.float32) for v in VARS}
    for v in VARS:
        arr[v] = (arr[v] - stats[v + 'mn']) / stats[v + 'std']
    qv, om = arr['QV'], arr['OMEGA']
    om550_mean = om[:, 3].mean(axis=(1, 2), keepdims=True)

    def core(a):
        return a[:, CORE[0], CORE[1]]

    feats = [
        core(qv[:, 0]), core(qv[:, 1]), core(qv[:, 2]), core(qv[:, 3]),   # QV 900/850/700/550
        core(om[:, 1]), core(om[:, 2]), core(om[:, 3]),                    # OMEGA 850/700/550
        core(arr['T'][:, 1]), core(arr['U'][:, 1]), core(arr['V'][:, 1]),   # T/U/V 850
        core(arr['H'][:, 3]),                                               # H 550
        nbmean(om[:, 3]), nbmean(qv[:, 1]),                                # 3x3-mean OMEGA550, QV850
        np.broadcast_to(om550_mean, core(om[:, 3]).shape),                  # domain-mean OMEGA550
    ]
    return np.stack(feats, axis=1)


## ================================================================================
def fit_probe(model, X, Y, levels, grid, dev, epochs, lr=2e-3, wd=1e-2, bs=1 << 19):
    """Train a per-pixel probe with multi_quantile; X (rows, 14), Y (rows,)."""
    model = model.to(dev)
    with torch.no_grad():  # start from per-quantile climatology, like the CNN head
        last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        last.bias.copy_(torch.as_tensor(levels, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt, Yt = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    n = Xt.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = multi_quantile(model(Xt[idx]), Yt[idx][:, None], grid)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


## ================================================================================
def eval_rows(model, X, Y, dev, grid, bs=1 << 20):
    """Mean pinball + per-quantile pinball of a rows->K probe."""
    model.eval()
    tot, n = 0.0, 0
    per_q = None
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            xb = torch.from_numpy(X[i:i + bs]).to(dev)
            yb = torch.from_numpy(Y[i:i + bs]).to(dev)
            pred = model(xb)
            tot += multi_quantile(pred, yb[:, None], grid).item() * xb.shape[0]
            pq = pinball_per_quantile(pred, yb[:, None], grid) * xb.shape[0]
            per_q = pq if per_q is None else per_q + pq
            n += xb.shape[0]
    return tot / n, (per_q / n).cpu().numpy()


## ================================================================================
def eval_field(pred, targ, dev, grid):
    """Mean pinball + per-quantile for full-field predictions (N, K, 53, 65)."""
    with torch.no_grad():
        pt = torch.as_tensor(pred, dtype=torch.float32, device=dev)
        if pt.dim() == 1:  # global levels -> constant field per quantile
            pt = pt.view(1, -1, 1, 1).expand(targ.shape[0], -1, targ.shape[-2], targ.shape[-1])
        tt = torch.as_tensor(targ, dtype=torch.float32, device=dev)
        m = multi_quantile(pt, tt[:, None], grid).item()
        pq = pinball_per_quantile(pt, tt[:, None], grid).cpu().numpy()
    return m, pq


## ================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('model', nargs='?', default='NNall_JJA_F00h')
    ap.add_argument('--n-train', type=int, default=2400,
                    help='train-subsample timesteps for the probes (default 2400)')
    ap.add_argument('--epochs', type=int, default=12, help='probe epochs (default 12)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--grid', type=str, default=None,
                    help='comma-separated quantile levels (default: loss.QUANTILE_GRID)')
    ap.add_argument('--split', choices=['val', 'test'], default='val',
                    help='split the ladder is scored on (default: val); probes are '
                         'always fit on the train subsample')
    ap.add_argument('--drop-qw', action='store_true',
                    help='deletion-only restricted ladder (T/U/V/H 850/550 locals) for '
                         'the noQW input ablation; the full MLP-14 stays the line to beat')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_dir = REPO / 'models' / args.model
    stats = json.load(open(model_dir / 'norm_vars.json'))
    LOG_MN, LOG_STD = stats['precipitation_log1p_mn'], stats['precipitation_log1p_std']
    grid = [float(v) for v in args.grid.split(',')] if args.grid else list(QUANTILE_GRID)
    K = len(grid)

    splits = json.load(open(model_dir / 'data_splits.json'))
    tds = xr.open_zarr(PRECIP_ZARR)
    tgt = tds['precipitation'].values.astype(np.float32)
    times = tds['time'].values
    tu = (np.log1p(np.clip(tgt, 0, None)) - LOG_MN) / LOG_STD     # standardized targets

    tr_m = split_mask('train', times, splits['train'])
    sc_m = split_mask(args.split, times, splits[args.split])
    print(f'train {tr_m.sum()} (fit) | {args.split} {sc_m.sum()} (scored) timesteps | grid {grid}')

    # ---- climatology baselines + head init levels ----
    levels = np.quantile(tu[tr_m], grid, axis=None)               # global levels (K,)
    clim_px = np.quantile(tu[tr_m], grid, axis=0)                 # per-pixel (K, 53, 65)
    u_zero = -LOG_MN / LOG_STD
    assert abs(levels[0] - u_zero) < 1e-3, 'lowest grid level should be 0 mm'

    out = {
        'grid': grid,
        'levels': [float(v) for v in levels],
        'u_zero': float(u_zero),
        'n_train_timesteps': int(tr_m.sum()),
        'note': ('empirical train-set quantiles of standardized log1p precip; '
                 'consumed by Simple.init_quantile_levels / QuantileHead.set_levels'),
    }
    with open(model_dir / 'quantile_levels.json', 'w') as f:
        json.dump(out, f, indent=4)
    print('wrote', model_dir / 'quantile_levels.json')
    print('levels (std log1p):', [round(float(v), 4) for v in levels])

    res = {}
    res['global climatology'] = eval_field(levels.astype(np.float32), tu[sc_m], dev, grid)
    res['per-pixel climatology'] = eval_field(
        np.broadcast_to(clim_px.astype(np.float32)[None], (sc_m.sum(), K, 53, 65)),
        tu[sc_m], dev, grid)

    # ---- feature probes ----
    rng = np.random.default_rng(args.seed)
    tr_idx = rng.choice(np.flatnonzero(tr_m), size=args.n_train, replace=False)
    sc_idx = np.flatnonzero(sc_m)
    all_idx = np.concatenate([tr_idx, sc_idx])

    feat_idx = FEATS_NOQW if args.drop_qw else FEATS_FULL
    F = len(feat_idx)
    feat_desc = 'noQW deletion-only (T850/U850/V850/H550)' if args.drop_qw else 'full'
    print(f'features: {F} of 14, {feat_desc}')

    print(f'loading inputs for {len(all_idx)} timesteps...', flush=True)
    t0 = time.time()
    mds = xr.open_zarr(MET_ZARR)
    feats = build_features(all_idx, mds, stats)[:, feat_idx]        # (N, F, 53, 65)
    print(f'  loaded in {time.time() - t0:.0f}s')

    Ntr = len(tr_idx)
    mu = feats[:Ntr].mean(axis=(0, 2, 3), keepdims=True)
    sd = feats[:Ntr].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    feats = (feats - mu) / sd

    P = 53 * 65
    X = feats.transpose(0, 2, 3, 1).reshape(-1, F)                 # (N*P, F)
    Y = tu[all_idx].reshape(-1)                                  # (N*P,)
    Xtr, Xsc = X[:Ntr * P], X[Ntr * P:]
    Ytr, Ysc = Y[:Ntr * P], Y[Ntr * P:]

    lin = fit_probe(nn.Linear(F, K), Xtr, Ytr, levels, grid, dev, epochs=args.epochs)
    res[f'linear-{F}' + (' (noQW)' if args.drop_qw else '')] = eval_rows(lin, Xsc, Ysc, dev, grid)

    mlp = nn.Sequential(nn.Linear(F, 64), nn.GELU(),
                        nn.Linear(64, 64), nn.GELU(), nn.Linear(64, K))
    fit_probe(mlp, Xtr, Ytr, levels, grid, dev, epochs=args.epochs)
    res[f'MLP-{F}' + (' (noQW)' if args.drop_qw else ' (line to beat)')] = \
        eval_rows(mlp, Xsc, Ysc, dev, grid)

    # ---- report ----
    print(f'\n=== {args.split} ladder: mean pinball over grid ===')
    for name, (m, _) in res.items():
        print(f'{name:26s}: {m:.4f}')
    print('\n=== per-quantile pinball ===')
    hdr = f'{"baseline":26s} ' + ' '.join(f'{f"q{a:g}":>8s}' for a in grid)
    print(hdr)
    for name, (_, pq) in res.items():
        print(f'{name:26s} ' + ' '.join(f'{v:8.4f}' for v in pq))
    print('\nscore models with loss.multi_quantile(pred, target) -- same function, same grid.')


## ================================================================================
if __name__ == '__main__':
    main()
