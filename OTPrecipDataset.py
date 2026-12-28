import torch
from torch.utils.data import Dataset
import dask
from dask.distributed import Client, LocalCluster
import xarray as xr
import numpy as np
import os
import sys
import time
import json
from itertools import product
import file_utils as futils
from pathlib import Path
scratch = Path('/scratch', 'eastinev') if os.environ.get('USER') == 'eastinev' else Path.home()/'scratch'
## ================================================================================
STATS = False
DRY = False  # TODO: allow assignment from outside
MET_ZARR = str(scratch/'cus.zarr')
PRECIP_ZARR = str(scratch/'mswepv3.zarr')

## ================================================================================
def collate_samples(batch):
    """Collate per-timestep dataset samples into one batch.

    Handles both tensor samples (ret_as_tnsr=True) and xarray Dataset samples
    (ret_as_tnsr=False).
    """
    source0 = batch[0][0]
    if isinstance(source0, xr.Dataset):
        source = xr.concat([b[0] for b in batch], dim='time')
        target = xr.concat([b[1] for b in batch], dim='time')
    else:
        source = torch.stack([b[0] for b in batch])
        target = torch.stack([b[1] for b in batch])
    time_id = np.concatenate([b[2] for b in batch])
    return source, target, time_id

## ================================================================================
def main():
    n_cpus = int(os.environ['SLURM_JOB_CPUS_PER_NODE'])
    cluster = LocalCluster(n_workers=n_cpus, memory_limit=None)  # have to specify this think it defaults to 4 or smthn
    print(cluster, flush=True)
    with Client(cluster) as client:
        print(client, flush=True)
        pd = OTPrecipDataset('train', 'cus', 'nR1_JJA_F00h', standardize=False, sel_mcs=True)
        t1 = time.time()
        for i, (s, t, tt) in enumerate(pd):
            print(tt)

    if STATS: pd.get_stats()
    t2 = time.time()
    print('time:', (t2 - t1))

## ================================================================================
class OTPrecipDataset(Dataset):
    def __init__(
        self,
        mode,
        exp,
        model_name,
        standardize=True,
        shuffle=False,
        ret_as_tnsr=True,
        sel_mcs=True,
        drop_vars=[],
        cesm_exp='',
        met_path=MET_ZARR,
        precip_path=PRECIP_ZARR,
    ):
        super(OTPrecipDataset, self).__init__()
        self.mode = mode  # train, val, test, all
        self.exp = exp
        self.model_name = model_name
        self._STANDARDIZE = standardize
        self._SHUFFLE = shuffle  # kept for API compatibility; DataLoader handles shuffling
        self._RET_AS_TNSR = ret_as_tnsr
        self._MCS = sel_mcs
        self._CESM = True if mode == 'cesm' else False
        self._CESM_EXP = cesm_exp
        self._drop_vars = drop_vars
        self.met_path = met_path
        self.precip_path = precip_path

        if mode == 'cesm':
            raise NotImplementedError('CESM mode is not available from the zarr stores')
        if not sel_mcs:
            print('WARNING: zarr stores are already MCS-filtered; sel_mcs=False has no effect')

        _, self.season, forecast = self.model_name.split('_')
        self._LEAD_TIME_HOURS = int(forecast[1:3])
        self._FORECAST = False if self._LEAD_TIME_HOURS == 0 else True
        n_months = len(self.season)
        mn_offset = 'JFMAMJJASOND'.find(self.season) + 1

        yrs = list(range(2004, 2021))
        mnths = list(range(mn_offset, mn_offset + n_months))
        wks = list(range(4))

        model_pth = Path.cwd().parent/'models'/self.model_name
        data_splits_path = model_pth/'data_splits.json'
        if not os.path.exists(data_splits_path):
            print(f'writing data splits {data_splits_path}')
            assert False
            futils.write_t_strs(yrs, mnths, wks, self.model_name)
        with open(data_splits_path, 'r') as f:
            print(f'loading data splits for mode {mode}: {data_splits_path}')
            data_splits = json.load(f)

        match mode:
            case 'train':
                self.t_strs = data_splits['train']
            case 'val':
                self.t_strs = data_splits['val']
            case 'test':
                self.t_strs = data_splits['test']
                # NOTE: stores are already MCS-filtered; dry days are not present
            case 'cesm':
                self.t_strs = data_splits['cesm']
            case 'check':
                self.t_strs = data_splits['all']
            case '2021':
                self.t_strs = futils.get_time_strs(years=[2021], months=mnths, weeks=wks) 
            case _:
                print('Mode {mode} is not correct')
                sys.exit(21)

        self._source_ds = None
        self._target_ds = None
        self._build_split_indices()

        ## For variable statistics/data norm
        self.merra_vars = ['U', 'V', 'OMEGA', 'H', 'T', 'QV']
        self._stats = {k + 'mn': [] for k in self.merra_vars} | {k + 'var': [] for k in self.merra_vars}
        self._stats['Nv'] = []
        self._stats['precipitationmn'] = []
        self._stats['precipitationvar'] = []
        self._stats['Np'] = []

        self.stats_pth = model_pth / 'norm_vars.json'
        if os.path.exists(self.stats_pth):
            print(f'Loading training set statistics from {self.stats_pth}')
            with open(self.stats_pth, 'r') as f:
                self.stats = json.load(f)
        else:
            print(f'No stats available for this experiment: {STATS=}')
            inp = input('continue?')
            if inp != 'y': return

        print(f'''Dataset status :
              MODEL NAME: {self.model_name}
              EXPERIMENT: {self.exp}
              MODE: {mode}
              MET ZARR: {self.met_path}
              PRECIP ZARR: {self.precip_path}
              TIMESTEPS: {len(self.indices)}
              FORECAST: {self._FORECAST}
              LEAD TIME (HRS): {self._LEAD_TIME_HOURS}
              MCS: {self._MCS}
              CESM: False
              STANDARDIZE: {self._STANDARDIZE}
              SHUFFLE: {self._SHUFFLE}
              RETURN TENSOR: {self._RET_AS_TNSR}
              DROPPED VARS: {self._drop_vars}
        ''')

    # -----------------------------------------------------------------------------
    def _build_split_indices(self):
        ds = xr.open_zarr(self.met_path, chunks=None)
        self._times = ds.time.values.copy()
        ds.close()

        ds = xr.open_zarr(self.precip_path, chunks=None)
        precip_times = ds.time.values.copy()
        ds.close()
        if not np.array_equal(self._times, precip_times):
            raise ValueError('Met and precip zarr time coordinates do not match')

        split_idx = []
        for year, month, week in self.t_strs:
            days = futils._get_wk_days_leap(year, month, week)
            start = days[0]
            end = days[-1] + np.timedelta64(1, 'D')
            split_idx.append(np.flatnonzero((self._times >= start) & (self._times < end)))
        split_idx = np.concatenate(split_idx) if split_idx else np.array([], dtype=int)
        self.indices = np.unique(split_idx)
        print(f'Dataset split {self.mode}: {len(self.indices)} timesteps')

    # -----------------------------------------------------------------------------
    def _ensure_open(self):
        if self._source_ds is None:
            self._source_ds = xr.open_zarr(
                self.met_path, chunks={}, drop_variables=self._drop_vars
            )
        if self._target_ds is None:
            self._target_ds = xr.open_zarr(self.precip_path, chunks={})

    # -----------------------------------------------------------------------------
    def __len__(self):
        return len(self.indices)

    # -----------------------------------------------------------------------------
    def __getitem__(self, idx):
        t_idx = int(self.indices[idx])
        t = self._times[t_idx]
        self._ensure_open()

        try:
            source = self.read_source(t_idx)
            target = self.read_target(t_idx)
        except FileNotFoundError:
            return (None, None, np.asarray([t]))

        if STATS:
            return (None, None, np.asarray([t]))

        if self._RET_AS_TNSR:
            source, target = self._ret_tensor(source, target)

        sample = (source, target, np.asarray([t]))
        return sample

    # -----------------------------------------------------------------------------
    def __getitems__(self, indices):
        """Batch-fetch samples so multiple timesteps are read from zarr at once."""
        indices = [int(i) for i in indices]
        if len(indices) == 0:
            return []
        if STATS:
            return [self.__getitem__(i) for i in indices]

        self._ensure_open()
        t_idxs = [int(self.indices[i]) for i in indices]
        try:
            source_batch = self._source_ds.isel(time=t_idxs).load()
            target_batch = self._target_ds.isel(time=t_idxs).load()
        except FileNotFoundError:
            return [self.__getitem__(i) for i in indices]

        if self._STANDARDIZE:
            for v in source_batch.data_vars:
                if v in self._drop_vars:
                    continue
                source_batch[v] = (source_batch[v] - self.stats[v + 'mn']) / self.stats[v + 'std']
            for v in target_batch.data_vars:
                target_batch[v] = (target_batch[v] - self.stats[v + 'mn']) / self.stats[v + 'std']

        times = self._times[np.asarray(t_idxs)]
        if self._RET_AS_TNSR:
            source_vars = [v for v in self.merra_vars if v not in self._drop_vars]
            source_arr = source_batch[source_vars].to_dataarray().to_numpy()
            target_arr = target_batch.to_dataarray().to_numpy()
            return [
                (
                    torch.tensor(source_arr[:, j]),
                    torch.tensor(target_arr[:, j]),
                    np.asarray([times[j]]),
                )
                for j in range(len(t_idxs))
            ]

        return [
            (
                source_batch.isel(time=[j]),
                target_batch.isel(time=[j]),
                np.asarray([times[j]]),
            )
            for j in range(len(t_idxs))
        ]

    # -----------------------------------------------------------------------------
    def _ret_tensor(self, source_ds, target_ds):
        source_vars = [v for v in self.merra_vars if v not in self._drop_vars]
        source = torch.tensor(
            source_ds[source_vars].to_dataarray().squeeze('time', drop=True).to_numpy()
        )
        source_ds.close()

        target = torch.tensor(
            target_ds.to_dataarray().squeeze('time', drop=True).to_numpy()
        )
        target_ds.close()

        return source, target

    # -----------------------------------------------------------------------------
    @staticmethod
    def prune(source, target, f_id):
        # if batch size doesn't match then trim to smaller
        print(f'pruning {f_id}...')
        trim = min(source.shape[0], target.shape[0])
        return source[:trim], target[:trim]
 
    # -----------------------------------------------------------------------------
    def get_stats(self):
        print('writing var stats...')
        with open(self.stats_pth, 'w') as f:
            Nv = np.asarray(self._stats.pop('Nv'))
            Np = np.asarray(self._stats.pop('Np'))
            stats_dump = {}
            for v in self.merra_vars:
                mn, vr = np.asarray(self._stats[v + 'mn']), np.asarray(self._stats[v + 'var'])
                comb_mn = np.sum(Nv * mn) / np.sum(Nv)
                stats_dump[v + 'mn'] = comb_mn
                qc = np.sum((Nv - 1) * vr + Nv * mn ** 2)
                stats_dump[v + 'std'] = np.sqrt((qc - np.sum(Nv) * comb_mn ** 2) / (np.sum(Nv) - 1))

            mn, vr = np.asarray(self._stats['precipitationmn']), np.asarray(self._stats['precipitationvar'])
            comb_mn = np.sum(Np * mn) / np.sum(Np)
            stats_dump['precipitationmn'] = comb_mn
            qc = np.sum((Np - 1) * vr + Np * mn ** 2)
            stats_dump['precipitationstd'] = np.sqrt((qc - np.sum(Np) * comb_mn ** 2) / (np.sum(Np) - 1))

            # copy these over for using CESM data
            stats_dump['Z3mn'] = stats_dump['Hmn']
            stats_dump['Z3std'] = stats_dump['Hstd']
            stats_dump['Qmn'] = stats_dump['QVmn']
            stats_dump['Qstd'] = stats_dump['QVstd']
            stats_dump['PRECTmn'] = stats_dump['precipitationmn']
            stats_dump['PRECTstd'] = stats_dump['precipitationstd']

            json.dump(stats_dump, f)

    # -----------------------------------------------------------------------------
    def read_source(self, t_idx):
        ds = self._source_ds.isel(time=[t_idx]).load()

        if STATS:
            for v in self.merra_vars:
                dav = ds[v]
                self._stats[v + 'mn'].append(dav.mean().data)
                self._stats[v + 'var'].append(dav.var().data)
            self._stats['Nv'].append(dav.count().data)
            return

        if self._STANDARDIZE:
            for v in ds.data_vars:
                if v in self._drop_vars:
                    continue
                ds[v] = (ds[v] - self.stats[v + 'mn']) / self.stats[v + 'std']

        return ds

    # -----------------------------------------------------------------------------
    def read_target(self, t_idx):
        ds = self._target_ds.isel(time=[t_idx]).load()
        # ds = ds.where(ds >= 1, 0)  # filter for i guess 3-hour accum less than 1 mm.. as estimate of daily?
 
        if STATS:
            v = 'precipitation'
            dav = ds[v]
            self._stats[v + 'mn'].append(dav.mean().data)
            self._stats[v + 'var'].append(dav.var().data)
            self._stats['Np'].append(dav.count().data)
            return
        
        if self._STANDARDIZE:
            for v in ds.data_vars:
                ds[v] = (ds[v] - self.stats[v + 'mn']) / self.stats[v + 'std']
 
        return ds

## ================================================================================
if __name__ == '__main__':
    main()
