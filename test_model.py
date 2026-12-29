## test_model.py: testing framework for proposed models
# ---------------------------------------------------------------------------------
# pytorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# std lib imports
import os
import sys
from argparse import ArgumentParser
import numpy as np
import time
import json
import dask
from dask import array
from dask.distributed import Client, LocalCluster
import xarray as xr
import pandas as pd

# custom imports
from OTPrecipDataset import OTPrecipDataset, collate_samples
from simple import Simple
from Components import QuantileHead
from loss import quantile_mean
import mcs_data as mcs
from analysis_utils import *

sys.path.append('/home/eastinev/ai')
import plot_utils as utils
import paths as pth

CUS_LON = slice(-110 - 1, -70 + 1)
CUS_LAT = slice(51 + 1, 25 - 1)  # mswep has these backwards, need buffer for remap
MERRA_VARS = ['QV', 'U', 'V', 'OMEGA', 'H', 'T']
LEV = np.array([
    1000, 975, 950, 925, 900, 875, 850,
    825, 775, 700, 600, 550, 450, 400, 350, 300,
    250, 200, 150, 100, 70, 
    50, 40, 30, 20, 10, 7, 3
])

COMP = False
HOURLY = False
DAILY = False
SEASONAL = False
ANNUAL = False
PRECIP = False
PDF = False
MCS = False
MCS_MASK = False
RET_AS_TNSR = False
CESM = False
CESM_EXP = ''
SAVE = True
TEST_BATCH_SIZE = 32  # timesteps per batch

# these dont seem to matter for testing..?
C, D, H, W = 6, 28, 81, 145
Q_SCALE_SUM = np.array([0.73947986, 0.79641958, 0.82545568, 0.85676614, 0.8690772,  0.85588648,
 0.85501163, 0.83975696, 0.80672031, 0.77467831, 0.7172267,  0.67628894,
 0.5605,     0.53792147, 0.51062403, 0.47532429, 0.43959246, 0.37773203,
 0.36366254, 0.61924349, 0.72442247, 0.73853947, 0.7590272,  0.76995612,
 0.77492441, 0.78310098, 0.7887769,  0.80430977]).reshape(1, 28, 1, 1)
Q_SCALE_SPR = np.array([0.73484835, 0.7741839,  0.79289228, 0.78702883, 0.77525633, 0.75809729,
 0.767235,   0.75190734, 0.73003483, 0.68878793, 0.64439483, 0.61227615,
 0.54781833, 0.52006356, 0.4883695,  0.44912579, 0.40702892, 0.35720196,
 0.36740634, 0.63666115, 0.76133438, 0.78194161, 0.77004798, 0.76141909,
 0.76900295, 0.78955253, 0.79839702, 0.81697179])

## ================================================================================
def main():
    parser = ArgumentParser()
    parser.add_argument('model_name', type=str)
    parser.add_argument('-e', '--exp', type=str)
    parser.add_argument('-n', '--note', type=str, default='')
    parser.add_argument('-v', '--var', type=str, default='')
    parser.add_argument('-x', '--drop', nargs='+', default=[])
    args = parser.parse_args()

    model_name = args.model_name
    exp = args.exp
    note = args.note
    test_var = args.var
    drop_vars = args.drop

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        print('Using CPU')

    if CESM:
        mode = 'cesm'
        note += f'_CESM{CESM_EXP}'
    else:
        mode = 'test'
        if not MCS: note += '_all'

    test_loader = prep_loader(model_name, exp, mode=mode, drop_vars=drop_vars)
    model = prep_model(model_name)
    model = load_model(model, model_name, device)

    n_cpus = int(os.environ['SLURM_JOB_CPUS_PER_NODE'])
    cluster = LocalCluster(n_workers=n_cpus)
    print(cluster, flush=True)
    with Client(cluster) as client:
        print(client, flush=True)

        ## Run Feature Importance Testing
        #run_feature_importance(test_var, model, model_name, test_loader, device, exp, note)
        #return
        '''
        Song 2019:
        Here, we use the zonal and meridional winds at three levels (925, 500, and 200 hPa)
        and the specific humidity at two levels (925 and 500 hPa)
        (and geopotential at these levels)

        Feng 2019:
        large-scale 925-hPa wind and specific humidity, and 500-hPa geopotential height

        low-level: 1000-925 hPa
        mid-level: 925-500 hPa
        LLJ: approx as 850 hPa winds (?)
        '''

        perturb_dict = {
            0: {
                'var': 'V',
                'type': 'hshear',
                'scale': .1,
                'invert': False,
                'levels': LEV[:7],
            },
        }
        perturb_dict = {}
        check_accuracy(
            model,
            model_name,
            test_loader,
            device,
            exp,
            note=note,
            perturb_dict=perturb_dict,
        ) 

# ---------------------------------------------------------------------------------
def check_accuracy(model, model_name, loader, device, exp, note='', perturb_dict={}, df_list=None):
    _, season, _ = model_name.split('_')
    # CUS 3D Inc MERRA2 grid
    gridshape = (53, 65)  # (H, W)
    extent = (-110, -70, 25, 51)
    lons, lats = np.linspace(extent[0], extent[1], gridshape[1]), np.linspace(extent[2], extent[3], gridshape[0])
    plot_params = {'extent': extent, 'lons': lons, 'lats': lats}

    # For un-standardizing predicted/target precip data
    with open(f'./models/{model_name}/norm_vars.json', 'r') as f:
        stats = json.load(f)
    mn_p = stats['precipitationmn']
    std_p = stats['precipitationstd']

    # output storage
    all_preds, all_obs = [], []
    all_comp = []
    losses, pccs, ets = [], [], []
    meas_time = []

    model = model.to(device)
    model.eval()
    print('*' * 60, flush=True)
    print(f'Perturbation Experiment: {perturb_dict}', flush=True)
    with torch.no_grad():
        for i, (source_ds, target_ds, time_id) in enumerate(loader):
            if source_ds is None or target_ds is None: continue

            print(f'Testing model on {time_id[0].astype(str)}-{time_id[-1].astype(str)}...', flush=True)
            # save coordinates of target for reuse
            out_coords = target_ds.coords

            if MCS_MASK:  # do perturbations within/outside the MCS CCS
                # get mask and valid times
                mask, times = mcs.run(time_id)
                if perturb_dict != {}:
                    for k in perturb_dict.keys():
                        perturb_dict[k]['region'] = mask
            else:
                if perturb_dict != {}:
                    for k in perturb_dict.keys():
                        perturb_dict[k]['region'] = None

            # identify w experiment type
            if i == 0:
                note += build_exp_note(perturb_dict)

            # do input perturbation
            source_ds = perturb(source_ds, perturb_dict)

            # standardize after perturbation
            for v in source_ds.variables:
                if v in ['time', 'lat', 'lon', 'plev', 'lev']:
                    continue
                source_ds[v] = (source_ds[v] - stats[v + 'mn']) / stats[v + 'std']
            for v in target_ds.variables:
                if v in ['time', 'lat', 'lon', 'plev', 'lev']:
                    continue
                target_ds[v] = (target_ds[v] - mn_p) / std_p

            # compute and close open Datasets
            source = source_ds.to_dataarray().to_numpy()
            source_ds.close()
            source = torch.tensor(source).permute(1, 0, 2, 3, 4) # return as (time, var, (lev), lat, lon) 
            target = target_ds.to_dataarray().to_numpy()
            target_ds.close()
            target = torch.tensor(target).permute(1, 0, 2, 3) # return as (time, var, lat, lon) 

            # send to device and predict
            source, target = source.to(device=device), target.to(device=device)
            t1 = time.perf_counter_ns()
            pred = model(source)
            t2 = time.perf_counter_ns()
            meas_time.append((t2 - t1) / 10**6)  # milliseconds per batch

            # un-standardize
            pred, target = pred * std_p + mn_p, target * std_p + mn_p

            # accumulate loss
            loss = torch.mean((pred - target) ** 2, dim=(2, 3))
            losses.append(loss)

            # grab test metrics
            pccs.append(utils.cum_pcc(pred, target))
            ets.append(utils.cum_ets(pred, target))

            # store in DataArray
            if SAVE:
                pred_da = xr.DataArray(
                    data=pred.squeeze(1).numpy(force=True),
                    dims=('time', 'lat', 'lon'),
                    coords=out_coords,
                    name='precip'
                )
                obs_da = xr.DataArray(
                    data=target.squeeze(1).numpy(force=True),
                    dims=('time', 'lat', 'lon'),
                    coords=out_coords,
                    name='precip'
                )
                all_preds.append(pred_da)
                all_obs.append(obs_da)

    # Compile test performance metrics
    test_loss = torch.cat(losses, dim=0).numpy(force=True).flatten()
    all_pccs = torch.cat(pccs, dim=0).numpy(force=True).flatten()
    good_pccs = np.sum(np.where(all_pccs >= 0.7, 1, 0))
    test_pcc = np.mean(all_pccs)
    all_ets = torch.cat(ets, dim=0).numpy(force=True).flatten()
    test_ets = np.mean(all_ets)
    perf_txt = f'''Per-item mean MSE: {np.mean(test_loss)}
Per-item mean centered PCC: {test_pcc}
Items w/PCC > 0.7: {good_pccs} of {len(all_pccs)}, {good_pccs / len(all_pccs) * 100:.2f}%
Per-item mean ETS: {test_ets}
    '''
    print(perf_txt)
    total_time = np.sum(meas_time)
    print(f'total time: {total_time}')

    ## Output testing
    if SAVE:
        print(perf_txt)
        if not CESM:
            with open(f'./models/{model_name}/test_perf{note}.txt', 'w') as f:
                f.write(perf_txt)

        ## NOTE: careful here
        # to save rmse and ets for each test item
        #df = pd.DataFrame({'rmse': np.sqrt(test_loss), 'ets': all_ets})
        #df.to_csv(f'./models/{model_name}/ctrl_test_stats.csv')

        # Compile all predicted and observed precip data
        complete_pred = xr.merge(all_preds)
        complete_obs = xr.merge(all_obs)
        complete = [complete_pred, complete_obs]

        if COMP:
            times = complete_pred.time
            complete_comp = xr.open_dataset(f'./MSWEP_1979-1983.nc').convert_calendar('noleap', use_cftime=True).sel(time=times)
            complete.insert(1, complete_comp)

        complete_pred.to_netcdf(f'./models/{model_name}/MODEL_PRED{note}.nc', engine='netcdf4')
        if not CESM:
            complete_obs.to_netcdf(f'./models/{model_name}/MSWEP{note}.nc')

    if df_list is not None:
        df_list = feature_importance_stats(test_loss, all_ets, test_ets, test_pcc, good_pccs, model_name, perturb_dict, df_list)
        return df_list

    # Plot precip from selected days
    # if PRECIP:
    #     precip(complete, plot_params, model_name, note)

    # # Hourly statistics
    # if HOURLY:
    #     hourly_stats(complete, plot_params, model_name, note)

    # # Daily statistics
    # if DAILY:
    #     daily_stats(complete)

    # # Seasonal statistics
    # if SEASONAL:
    #     seasonal_stats(complete, plot_params, model_name, note)

    # # Annual statistics
    # if ANNUAL:
    #     annual_stats(complete, plot_params, model_name, note)

# ---------------------------------------------------------------------------------
def feature_importance_stats(test_loss, all_ets, test_ets, test_pcc, good_pccs, model_name, perturb_dict, df_list):
    # RMSE/ETS importance metrics:
    ctrl_df = pd.read_csv(f'./models/{model_name}/ctrl_test_stats.csv')
    ctrl_loss = ctrl_df['rmse'].to_numpy()
    ctrl_ets = ctrl_df['ets'].to_numpy()
    Irmse = (np.sqrt(test_loss) - ctrl_loss) / ctrl_loss
    a1, b1, c1, d1 = calc_importance_stats(Irmse)
    Iets = (ctrl_ets - all_ets) / (ctrl_ets + 1e-5)
    a2, b2, c2, d2 = calc_importance_stats(Iets)
    df_index = perturb_dict[0]['var'] + str(perturb_dict[0]['levels'])
    df = pd.DataFrame({
        'mean_mse': np.mean(test_loss),
        'mean_pcc': test_pcc,
        'n_good_pcc': good_pccs,
        'mean_ets': test_ets,
        'rmse_imp_mean': a1,
        'rmse_imp_med': b1,
        'rmse_imp_25p': c1,
        'rmse_imp_75p': d1,
        'ets_imp_mean': a2,
        'ets_imp_med': b2,
        'ets_imp_25p': c2,
        'ets_imp_75p': d2,
    },
    index=[df_index])
    df_list.append(df)
    return df_list

# ---------------------------------------------------------------------------------
def run_feature_importance(test_var, model, model_name, test_loader, device, exp, note):
    print(f'running feature importance on {model_name} for {test_var}')
    df_list = []
    try:
        for v in [test_var]:
            for l in LEV:
                perturb_dict = {
                    0: {
                        'var': v,
                        'type': 'shuffle',
                        'scale': 1,
                        'invert': False,
                        'levels': l,
                    }
                }
                df_list = check_accuracy(
                    model,
                    model_name,
                    test_loader,
                    device,
                    exp,
                    note=note,
                    perturb_dict=perturb_dict,
                    df_list=df_list
                )

            out_df = pd.concat(df_list)
            print(out_df)
            out_df.to_csv(f'./models/{model_name}/{v}_shuffle.csv')
    except KeyboardInterrupt:
        out_df = pd.concat(df_list)
        print(out_df)
        out_df.to_csv(f'./models/{model_name}/{v}_shuffle.csv')

# ---------------------------------------------------------------------------------
def calc_importance_stats(arr):
    mn, md = np.mean(arr), np.median(arr)
    iqr25, iqr75 = np.percentile(arr, 25), np.percentile(arr, 75)
    print(mn, md, iqr25, iqr75, flush=True)
    return mn, md, iqr25, iqr75

# ---------------------------------------------------------------------------------
def prep_model(hyperparams_pth, model_obj, n_channels, depth):
    with open(hyperparams_pth, 'r') as f:
        hps = json.load(f)
    print(f'Loading hyperparams for model @ {hyperparams_pth}:\n {hps}')
    Na, Nb, Nc = hps['Na'], hps['Nb'], hps['Nc']
    base = hps['base']
    lin_act = hps['lin_act']
    bias = hps['bias']
    drop_p = hps['drop_p']
    # multi-quantile checkpoints store their grid in hyperparams.json; older
    # single-channel models have no q_grid key and build the legacy head.
    q_grid = hps.get('q_grid')

    return model_obj(n_channels, depth=depth, Na=Na, Nb=Nb, Nc=Nc, base=base, bias=bias,
                     drop_p=drop_p, lin_act=lin_act, q_grid=q_grid)

# ---------------------------------------------------------------------------------
def prep_loader(model_name, exp, mode='test', drop_vars=[]):
    n_workers = int(os.environ['SLURM_CPUS_PER_TASK']) if RET_AS_TNSR else 0
    test_ds = OTPrecipDataset(
        mode,
        exp,
        model_name,
        standardize=False,
        shuffle=False,
        ret_as_tnsr=RET_AS_TNSR,
        sel_mcs=MCS,
        drop_vars=drop_vars,
        cesm_exp=CESM_EXP
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=n_workers,
        collate_fn=collate_samples,
        pin_memory=False,
        persistent_workers=bool(n_workers),
    )

    return test_loader

# ---------------------------------------------------------------------------------
def load_model(model_inst, params_pth, device):
    model_inst.load_state_dict(torch.load(params_pth, map_location=device))
    return model_inst

# ---------------------------------------------------------------------------------
class MeanFieldAdapter(nn.Module):
    """Reduce a multi-quantile Simple to the single-channel field the testing
    stack expects, so unstandardization/plots/composites work unchanged.

    space='mm' (recommended): unstandardize each quantile channel to mm FIRST,
    then apply the trapezoid weights -> an arithmetic-mean (E[Y|X]) estimate.
    Measured against true quantiles on this target: +~5% (essentially
    unbiased); diurnal composites recover ~94% of observed amplitude.

    space='log': trapezoid in standardized log1p space, then unstandardize ->
    E[log1p(Y)|X] mapped back, a geometric-type mean.  Jensen's inequality
    puts this far below the arithmetic mean for zero-inflated rain (domain
    mean reads ~-0.23 mm/3h low; composites attenuated to ~46% of observed
    even for a perfectly calibrated model).  Kept only for continuity with
    legacy single-channel outputs, which had the same semantics.

    For intensity-scale fields, do not use the mean at all: read the raw
    quantile channels (model.net(x)[:, 4/5/6] = q90/q95/q99 in mm).
    """
    def __init__(self, net, norm_vars_pth=None, space='log'):
        super(MeanFieldAdapter, self).__init__()
        self.net = net
        self.q_grid = net.final[-1].grid
        self.space = space
        self.mn = self.sd = None
        if space == 'mm':
            with open(norm_vars_pth) as f:
                _st = json.load(f)
            self.mn = _st['precipitation_log1p_mn']
            self.sd = _st['precipitation_log1p_std']

    def forward(self, x):
        q = self.net(x)
        if self.space == 'mm':
            q = torch.expm1(torch.clamp(q * self.sd + self.mn, max=10.0)).clamp_min(0)
        return quantile_mean(q, self.q_grid)

# ---------------------------------------------------------------------------------
def mean_field(net, norm_vars_pth=None, space='log'):
    """Wrap quantile-head models in MeanFieldAdapter; legacy models pass through."""
    final = getattr(net, 'final', None)
    head = final[-1] if isinstance(final, nn.Sequential) else final
    return MeanFieldAdapter(net, norm_vars_pth=norm_vars_pth, space=space) \
        if isinstance(head, QuantileHead) else net

 

# ---------------------------------------------------------------------------------
if __name__ == '__main__': 
    main()

