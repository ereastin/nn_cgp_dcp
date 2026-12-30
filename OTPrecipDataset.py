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

# CESM zarr stores use the native CESM names for these two fields.
CESM_RUN_ALIASES = {'ctrl': 'ctrl', 'control': 'ctrl', '4k': '4k'}
CESM_SOURCE_VAR_MAP = {'Z3': 'H', 'Q': 'QV'}
CESM_TARGET_VAR_MAP = {'PRECT': 'precipitation'}

## ================================================================================
class BatchedSample(tuple):
    """Marks a sample that is already batched.

    ``__getitems__`` reads and standardizes a whole batch at once, so there is no
    point splitting it back into per-timestep samples only for ``collate_samples``
    to stack/concat them again.  It returns ``[BatchedSample(...)]`` and the
    collate function unwraps it as-is (one copy instead of three).
    """


def collate_samples(batch):
    """Collate per-timestep dataset samples into one batch.

    Handles both tensor samples (ret_as_tnsr=True) and xarray Dataset samples
    (ret_as_tnsr=False).  Batches already assembled by
    ``OTPrecipDataset.__getitems__`` pass through untouched.
    """
    if len(batch) == 1 and isinstance(batch[0], BatchedSample):
        return tuple(batch[0])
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
def split_episodes(times):
    """Episode id per timestep: maximal runs of exactly-3h-contiguous datetimes.

    Episodes are the operational unit of sampling redundancy: consecutive 3h
    timesteps of one storm period are near-duplicates (lag-1 target
    autocorr ~0.8), while different episodes are effectively independent
    scenes (~274 episodes cover the 10198-timestep train split).
    """
    dt = np.diff(times).astype('timedelta64[m]').astype(int) / 60.0
    return np.cumsum(np.concatenate([[0], (dt != 3.0).astype(int)]))

## ================================================================================
class EpisodeBatchSampler(torch.utils.data.Sampler):
    """Batches of timesteps drawn from distinct 3h-contiguous episodes.

    Each batch = ``batch_size`` distinct episodes (without replacement), one
    uniformly-random member each; members are re-drawn on every visit so every
    timestep stays reachable and hour-of-day coverage stays unbiased (a fixed
    stride would alias onto specific diurnal phases).  ``__len__`` matches the
    old ``drop_last=True`` batch count, so LR schedules keyed to
    ``len(train_loader)`` are unaffected.

    Note the training marginal becomes uniform-over-episodes (timestep visit
    rate ~ 1/episode length): long storm periods stop dominating gradients just
    by lasting longer.  Validation should keep scoring every timestep.
    """
    def __init__(self, times, batch_size, seed=0):
        ep_of = split_episodes(times)
        members = [[] for _ in range(int(ep_of[-1]) + 1)]
        for i, e in enumerate(ep_of):
            members[int(e)].append(i)
        self.members = [np.asarray(m, dtype=np.int64) for m in members]
        self.n_episodes = len(self.members)
        self.batch_size = min(batch_size, self.n_episodes)
        self.n_batches = max(len(times) // batch_size, 1)  # drop_last semantics
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.n_batches):
            eps = self.rng.choice(self.n_episodes, self.batch_size, replace=False)
            yield [int(self.members[e][self.rng.integers(len(self.members[e]))]) for e in eps]

    def __len__(self):
        return self.n_batches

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
        if self._CESM:
            if met_path == MET_ZARR or precip_path == PRECIP_ZARR:
                run = CESM_RUN_ALIASES.get(cesm_exp.lstrip('.').lower())
                if run is None:
                    raise ValueError(
                        f'Unrecognized cesm_exp={cesm_exp!r}; expected one of '
                        f'{sorted(CESM_RUN_ALIASES)} or explicit met_path/precip_path'
                    )
                if met_path == MET_ZARR:
                    met_path = str(scratch / f'cesm_{run}_met.zarr')
                if precip_path == PRECIP_ZARR:
                    precip_path = str(scratch / f'cesm_{run}_p.zarr')
            # PS is stored for analysis but is not a model input.
            self._drop_vars = [CESM_SOURCE_VAR_MAP.get(v, v) for v in drop_vars]
            if 'PS' not in self._drop_vars:
                self._drop_vars.append('PS')
        else:
            self._drop_vars = list(drop_vars)
        self.met_path = met_path
        self.precip_path = precip_path

        if not sel_mcs and not self._CESM:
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
        self._target_vars = ['precipitation']
        self._norm_arrays = None
        self._build_split_indices()

        ## For variable statistics/data norm
        self.merra_vars = ['U', 'V', 'OMEGA', 'H', 'T', 'QV']
        self._source_vars = [v for v in self.merra_vars if v not in self._drop_vars]
        self._stats = {k + 'mn': [] for k in self.merra_vars} | {k + 'var': [] for k in self.merra_vars}
        self._stats['Nv'] = []
        self._stats['precipitationmn'] = []
        self._stats['precipitationvar'] = []
        self._stats['precipitation_log1p_mn'] = []
        self._stats['precipitation_log1p_var'] = []
        self._stats['Np'] = []

        self.stats_pth = model_pth / 'norm_vars.json'
        if os.path.exists(self.stats_pth):
            print(f'Loading training set statistics from {self.stats_pth}')
            with open(self.stats_pth, 'r') as f:
                self.stats = json.load(f)
            if self._STANDARDIZE:
                for key in ('precipitation_log1p_mn', 'precipitation_log1p_std'):
                    if key not in self.stats:
                        raise KeyError(f'{key} missing from {self.stats_pth}; add log1p target stats')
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
              CESM: {self._CESM}
              CESM EXP: {self._CESM_EXP}
              STANDARDIZE: {self._STANDARDIZE}
              SHUFFLE: {self._SHUFFLE}
              RETURN TENSOR: {self._RET_AS_TNSR}
              DROPPED VARS: {self._drop_vars}
        ''')

    # -----------------------------------------------------------------------------
    @staticmethod
    def _normalize_times(times):
        """Convert cftime/python-datetime arrays to plain numpy datetime64."""
        times = np.asarray(times)
        if np.issubdtype(times.dtype, np.datetime64):
            return times
        norm = []
        for t in times:
            if isinstance(t, np.datetime64):
                norm.append(t)
            else:
                norm.append(np.datetime64(
                    f'{t.year:04d}-{t.month:02d}-{t.day:02d}T'
                    f'{getattr(t, "hour", 0):02d}:{getattr(t, "minute", 0):02d}:'
                    f'{getattr(t, "second", 0):02d}'
                ))
        return np.asarray(norm, dtype='datetime64[ns]')

    # -----------------------------------------------------------------------------
    def _build_split_indices(self):
        ds = xr.open_zarr(self.met_path, chunks=None)
        met_times = self._normalize_times(ds.time.values)
        ds.close()

        ds = xr.open_zarr(self.precip_path, chunks=None)
        precip_times = self._normalize_times(ds.time.values)
        ds.close()
        if not np.array_equal(met_times, precip_times):
            raise ValueError('Met and precip zarr time coordinates do not match')
        self._times = met_times

        split_idx = []
        for year, month, week in self.t_strs:
            if self._CESM:
                days = futils._get_wk_days_no_leap(year, month, week)
            else:
                days = futils._get_wk_days_leap(year, month, week)
            start = days[0]
            end = days[-1] + np.timedelta64(1, 'D')
            split_idx.append(np.flatnonzero((self._times >= start) & (self._times < end)))
        split_idx = np.concatenate(split_idx) if split_idx else np.array([], dtype=int)
        self.indices = np.unique(split_idx)
        print(f'Dataset split {self.mode}: {len(self.indices)} timesteps')

    # -----------------------------------------------------------------------------
    def _get_norm_arrays(self):
        """float32 per-variable standardization constants (reshape for broadcasting)."""
        if self._norm_arrays is None:
            src_mn = np.array([self.stats[v + 'mn'] for v in self._source_vars], dtype=np.float32)
            src_std = np.array([self.stats[v + 'std'] for v in self._source_vars], dtype=np.float32)
            tgt_mn = np.array([self.stats[v + '_log1p_mn'] for v in self._target_vars], dtype=np.float32)
            tgt_std = np.array([self.stats[v + '_log1p_std'] for v in self._target_vars], dtype=np.float32)
            self._norm_arrays = (
                src_mn.reshape(1, -1, 1, 1, 1),
                src_std.reshape(1, -1, 1, 1, 1),
                tgt_mn.reshape(1, -1, 1, 1),
                tgt_std.reshape(1, -1, 1, 1),
            )
        return self._norm_arrays

    # -----------------------------------------------------------------------------
    def _ensure_open(self):
        # chunks=None reads straight from zarr in the calling worker: no dask graph
        # per batch and no dask thread pool to oversubscribe / deadlock on fork.
        if self._source_ds is None:
            if self._CESM:
                ds = xr.open_zarr(self.met_path, chunks=None)
                rename = {
                    src: dst for src, dst in CESM_SOURCE_VAR_MAP.items()
                    if src in ds.data_vars and dst not in ds.data_vars
                }
                if rename:
                    ds = ds.rename(rename)
                to_drop = [v for v in self._drop_vars if v in ds.data_vars]
                if to_drop:
                    ds = ds.drop_vars(to_drop)
                self._source_ds = ds
            else:
                self._source_ds = xr.open_zarr(
                    self.met_path, chunks=None, drop_variables=self._drop_vars
                )
        if self._target_ds is None:
            ds = xr.open_zarr(self.precip_path, chunks=None)
            if self._CESM:
                rename = {
                    src: dst for src, dst in CESM_TARGET_VAR_MAP.items()
                    if src in ds.data_vars and dst not in ds.data_vars
                }
                if rename:
                    ds = ds.rename(rename)
            self._target_ds = ds
            self._target_vars = list(self._target_ds.data_vars)

    # -----------------------------------------------------------------------------
    def __len__(self):
        return len(self.indices)

    # -----------------------------------------------------------------------------
    def episode_batch_sampler(self, batch_size, seed=0):
        """EpisodeBatchSampler over this split's timesteps (see split_episodes)."""
        return EpisodeBatchSampler(self._times[self.indices], batch_size, seed=seed)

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
        t_idxs = np.asarray([int(self.indices[i]) for i in indices])
        times = self._times[t_idxs]

        if not self._RET_AS_TNSR:
            try:
                source_batch = self._source_ds.isel(time=t_idxs).load()
                target_batch = self._target_ds.isel(time=t_idxs).load()
            except FileNotFoundError:
                return [self.__getitem__(i) for i in indices]

            if self._STANDARDIZE:
                for v in source_batch.data_vars:
                    source_batch[v] = (source_batch[v] - self.stats[v + 'mn']) / self.stats[v + 'std']
                for v in target_batch.data_vars:
                    target_batch[v] = (
                        np.log1p(target_batch[v].clip(min=0)) - self.stats[v + '_log1p_mn']
                    ) / self.stats[v + '_log1p_std']

            return [BatchedSample((source_batch, target_batch, times))]

        # Read each variable's batch once into a preallocated (B, C, ...) float32
        # array.  Standardization is in-place with vectorized constants, then the
        # numpy buffer is wrapped as a tensor without a copy.
        try:
            B = len(t_idxs)
            src_shape = self._source_ds[self._source_vars[0]].shape
            source_arr = np.empty((B, len(self._source_vars), *src_shape[1:]), dtype=np.float32)
            src_mn, src_std, tgt_mn, tgt_std = self._get_norm_arrays() if self._STANDARDIZE else (None,) * 4
            for i, v in enumerate(self._source_vars):
                arr = self._source_ds[v].isel(time=t_idxs).to_numpy()
                if self._STANDARDIZE:
                    arr = np.asarray(arr, dtype=np.float32)
                    arr -= src_mn[0, i]
                    arr /= src_std[0, i]
                source_arr[:, i] = arr

            tgt_shape = self._target_ds[self._target_vars[0]].shape
            target_arr = np.empty((B, len(self._target_vars), *tgt_shape[1:]), dtype=np.float32)
            for i, v in enumerate(self._target_vars):
                arr = self._target_ds[v].isel(time=t_idxs).to_numpy()
                if self._STANDARDIZE:
                    arr = np.log1p(np.clip(np.asarray(arr, dtype=np.float32), 0, None))
                    arr -= tgt_mn[0, i]
                    arr /= tgt_std[0, i]
                target_arr[:, i] = arr
        except FileNotFoundError:
            return [self.__getitem__(i) for i in indices]

        return [BatchedSample((torch.from_numpy(source_arr), torch.from_numpy(target_arr), times))]

    # -----------------------------------------------------------------------------
    def _ret_tensor(self, source_ds, target_ds):
        source = torch.tensor(
            source_ds[self._source_vars].to_dataarray().squeeze('time', drop=True).to_numpy()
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

            mn_l, vr_l = (
                np.asarray(self._stats['precipitation_log1p_mn']),
                np.asarray(self._stats['precipitation_log1p_var']),
            )
            comb_mn_l = np.sum(Np * mn_l) / np.sum(Np)
            stats_dump['precipitation_log1p_mn'] = comb_mn_l
            qc_l = np.sum((Np - 1) * vr_l + Np * mn_l ** 2)
            stats_dump['precipitation_log1p_std'] = np.sqrt(
                (qc_l - np.sum(Np) * comb_mn_l ** 2) / (np.sum(Np) - 1)
            )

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
            log_dav = np.log1p(dav.clip(min=0))
            self._stats[v + 'mn'].append(dav.mean().data)
            self._stats[v + 'var'].append(dav.var().data)
            self._stats[v + '_log1p_mn'].append(log_dav.mean().data)
            self._stats[v + '_log1p_var'].append(log_dav.var().data)
            self._stats['Np'].append(dav.count().data)
            return
        
        if self._STANDARDIZE:
            for v in ds.data_vars:
                ds[v] = (
                    np.log1p(ds[v].clip(min=0)) - self.stats[v + '_log1p_mn']
                ) / self.stats[v + '_log1p_std']
 
        return ds

## ================================================================================
if __name__ == '__main__':
    main()
