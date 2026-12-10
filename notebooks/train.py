#!/usr/bin/env python
# coding: utf-8


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP 
import torch.distributed as dist
from socket import gethostname
import numpy as np
from datetime import timedelta
import os
import sys 
sys.path.append('/home/eastinev/ai')
sys.path.append('/home/eastinev/ai/incept')
import time
import json
from pathlib import Path

# Optuna is only needed for search mode, so keep normal training usable without it.
try:
    import optuna
except ImportError:
    optuna = None

## personal imports
# models
from TrainHelper import TrainHelper
from simple import Simple
from Dummy import Dummy
# datasets
from OTPrecipDataset import OTPrecipDataset
# other
from decorators import timeit
from loss import SqueezeNet, huber, mse, wt_mse, mae


# =================================================================================
# Configuration
# =================================================================================
model_name = 'NNall_JJA_F00h'
MODEL_PTH = Path('/home', 'eastinev', 'ai', 'incept', 'models', model_name)
n_epochs = 500
exp = 'cus'  # NOTE change futils._get_filepaths to draw from mswepv3 regardless of this
search = False  # set True to run the Optuna hyperparameter search
n_trials = 50  # number of Optuna trials (only used when search=True)
optuna_storage = None  # e.g. f'sqlite:///{MODEL_PTH}/optuna.db' to persist/resume the study
ddp = False
if 'no' in model_name:
    drop_tmp = list(model_name.split('_')[0])[2:]
    drop_vars = [s.replace('Q', 'QV').replace('W', 'OMEGA') for s in drop_tmp]
else:
    drop_vars = []
print(f'Dropping {drop_vars}')
MCS = True
C, D, H, W = 6 - len(drop_vars), 28, 81, 145
WARMUP = 8

# Loss functions that used to be sampled in the random-search block.
LOSS_FNS = {
    'huber': huber,
    'mse': mse,
    'wt_mse': wt_mse,
    'mae': mae,
}


# =================================================================================
# Training / validation / setup helpers
# =================================================================================
def train(model, device, train_loader, optimizer, loss_fn):
    try:
        losses, Ns = [], []
        model.train()
        for i, (source, target, tt) in enumerate(train_loader):
            source, target = source.to(device).float(), target.to(device).float()
            optimizer.zero_grad()
            out = model(source)
            loss = loss_fn(out, target)
            losses.append(loss.item())
            Ns.append(source.shape[0])
            loss.backward()
            tot_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        return torch.sum(torch.tensor(losses) * torch.tensor(Ns)), torch.sum(torch.tensor(Ns))
    except Exception as e:
        print(f'[ERROR]: Training on {device} @ {time.time()} -- {e}', flush=True)
        raise e
        return

def validate(model, device, val_loader, loss_fn, ddp=False):
    try:
        losses, Ns = [], []
        model.eval()  # think this is OK here but make sure.?
        val_model = model if not ddp else model.module
        with torch.no_grad():
            for i, (source, target, tt) in enumerate(val_loader):
                source, target = source.to(device).float(), target.to(device).float()
                out = val_model(source)
                loss = loss_fn(out, target)
                losses.append(loss.item())
                Ns.append(source.shape[0])

        val_loss = np.sum(np.array(Ns) * np.array(losses)) / np.sum(np.array(Ns))
        return torch.tensor(val_loss)
    except Exception as e:
        print(f'[ERROR]: Validating on {device} @ {time.time()} -- {e}', flush=True)
        raise e
        return


def prep_optimizer(model_params, lr=1e-4, wd=1e-2, opt_type='adamw'):
    match opt_type:
        case 'adamw':
            optimizer = optim.AdamW(model_params, lr=lr, weight_decay=wd)  # use default betas?
        case 'adam':
            optimizer = optim.Adam(model_params, lr=lr, weight_decay=wd)
        case 'sgd':
            optimizer = optim.SGD(model_params, lr=lr, weight_decay=wd, momentum=0.9)

    return optimizer

def prep_loaders(exp, model_name, rank, world_size, ddp=False, drop_vars=[]):
    n_workers = int(os.environ['SLURM_CPUS_PER_TASK'])
    print(n_workers)
    prefetch = 1
    shuffle = True
    # Create datasets
    train_ds = OTPrecipDataset('train', exp, model_name, shuffle=shuffle, sel_mcs=MCS, drop_vars=drop_vars)
    val_ds = OTPrecipDataset('val', exp, model_name, sel_mcs=MCS, drop_vars=drop_vars)

    # Create sampler
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank) if ddp else None

    # define collate function (necessary for using datetime objs as identifiers)
    def collate(batch):
        return batch

    # Create training loader
    if sampler:
        train_loader = DataLoader(
            train_ds,
            batch_size=None,
            sampler=sampler,
            num_workers=n_workers,
            collate_fn=collate,
            prefetch_factor=prefetch
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=None,
            shuffle=shuffle,
            num_workers=n_workers,
            collate_fn=collate,
            prefetch_factor=prefetch,
            persistent_workers=True
        )

    # Create validation loader
    val_loader = DataLoader(val_ds, batch_size=None, num_workers=n_workers, collate_fn=collate, prefetch_factor=prefetch)

    return train_loader, val_loader, sampler

def cleanup(ddp):
    if ddp: dist.destroy_process_group()


# =================================================================================
# Hyperparameters
# =================================================================================
def suggest_hps(trial):
    """Sample every hyperparameter that used to live under `if search:`."""
    base = trial.suggest_categorical('base', [6, 8, 12, 16, 24, 32])
    lin_act = trial.suggest_categorical(
        'lin_act', [*np.linspace(0.05, 0.3, 10).tolist(), 1.0]
    )
    Na = trial.suggest_int('Na', 1, 5)
    Nb, Nc = 2 * Na, Na
    lr = trial.suggest_categorical('lr', np.logspace(-5, -1, 20).tolist())
    max_lr = lr * 50
    wd = trial.suggest_categorical(
        'wd',
        sorted(set(np.append(np.logspace(-3, -1, 10), np.linspace(0.0, 0.5, 5)).tolist())),
    )
    drop_p = trial.suggest_categorical('drop_p', np.linspace(0.0, 0.3, 10).tolist())
    bias = trial.suggest_categorical('bias', [True, False])
    # `opt_type` used to be fixed to 'adamw' in the search block; now it is tunable too.
    opt_type = trial.suggest_categorical('optim', ['adamw', 'adam', 'sgd'])
    loss_name = trial.suggest_categorical('loss_fn', list(LOSS_FNS))

    hps = {
        'base': base, 'lin_act': lin_act, 'Na': Na, 'Nb': Nb, 'Nc': Nc,
        'loss_fn': loss_name, 'optim': opt_type, 'lr': lr, 'max_lr': max_lr,
        'wd': wd, 'drop_p': drop_p, 'bias': bias,
    }
    return hps


def fixed_hps():
    """Hyperparameters used for a normal (non-search) training run."""
    base = 4  # 30
    lin_act = 0.1
    Na, Nb, Nc = 2, 4, 2  # 5, 10, 5
    lr = 5e-4  # 1e-4
    wd = 0.1
    drop_p = 0.05  # probably just leave as 0 these dont do great with CNNs?
    bias = True
    opt_type = 'adamw'  # adamw?
    hps = {
        'base': base, 'lin_act': lin_act, 'Na': Na, 'Nb': Nb, 'Nc': Nc,
        'loss_fn': 'SqueezeNet+Quantile+negReLU', 'optim': opt_type,
        'lr': lr, 'wd': wd, 'drop_p': drop_p, 'bias': bias,
    }
    return hps


# =================================================================================
# Single training run (one Optuna trial, or one normal run)
# =================================================================================
def run_training(hps, train_loader, val_loader, sampler, local_rank,
                 rank=0, world_size=1, ddp=False, cpu_grp=None, trial=None):
    base, lin_act = hps['base'], hps['lin_act']
    Na, Nb, Nc = hps['Na'], hps['Nb'], hps['Nc']
    lr, wd, drop_p, bias = hps['lr'], hps['wd'], hps['drop_p'], hps['bias']
    opt_type = hps['optim']
    loss_name = hps['loss_fn']
    loss_fn = LOSS_FNS[loss_name] if loss_name in LOSS_FNS else SqueezeNet(model_name).to(local_rank).float()

    # Create model
    model = Simple(C, depth=D, Na=Na, Nb=Nb, Nc=Nc, base=base, bias=bias, drop_p=drop_p, lin_act=lin_act).to(local_rank).float()

    # dry-run for Lazy modules -- must be called before DDP init
    model(torch.ones(1, C, D, H, W).to(local_rank))

    # Convert model to DDP-accessible type for distributed training
    if ddp: model = DDP(model, device_ids=[local_rank])

    # Create optimizer
    optimizer = prep_optimizer(model.parameters(), lr, wd, opt_type)

    # Create scheduler
    plateau = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2, cooldown=0, threshold=1e-3, min_lr=1e-6)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP)

    # Create TrainHelper to manage training progress
    helper = TrainHelper(model_name, hyperparams=hps) if rank == 0 else None

    # Create tensor for collecting stop training signal across GPUs
    stop_signal = torch.tensor([0], dtype=torch.int)
    best_val = float('inf')

    try:
        curr_lr = lr
        if rank == 0: t1 = time.time()
        for epoch in range(1, n_epochs + 1):
            if rank == 0: tx = time.time()
            if ddp: sampler.set_epoch(epoch)  # necessary for DataLoaders w/DDP to correctly shuffle

            # Train epoch
            l, n = train(model, local_rank, train_loader, optimizer, loss_fn)

            # Collect training loss and validate
            if ddp:
                dist.barrier()
                all_loss = [torch.zeros_like(l, device=torch.device('cpu')) for _ in range(world_size)]
                all_n = [torch.zeros_like(n, device=torch.device('cpu')) for _ in range(world_size)]
                dist.all_gather(all_loss, l, group=cpu_grp)
                dist.all_gather(all_n, n, group=cpu_grp)
                val_loss = torch.tensor([float('nan')], device=torch.device('cpu'))
                if rank == 0:
                    train_loss = torch.sum(torch.tensor(all_loss)) / torch.sum(torch.tensor(all_n))
                    if torch.isfinite(train_loss):
                        val_loss = validate(model, local_rank, val_loader, loss_fn, ddp=ddp)
                dist.barrier()
                dist.broadcast(val_loss, src=0, group=cpu_grp)
                if not torch.isfinite(val_loss).item():
                    raise ValueError(f'Non-finite loss at epoch {epoch}')
            else:
                train_loss = l / n
                if not torch.isfinite(train_loss).item():
                    raise ValueError(f'Non-finite training loss at epoch {epoch}')
                val_loss = validate(model, local_rank, val_loader, loss_fn, ddp=ddp)
                if not torch.isfinite(val_loss).item():
                    raise ValueError(f'Non-finite validation loss at epoch {epoch}')

            best_val = min(best_val, float(val_loss))

            # Optuna pruning (uses the validation loss reported for this epoch)
            if trial is not None:
                trial.report(float(val_loss), epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Step LR scheduler
            if epoch < WARMUP:
                warmup.step()
            else:
                plateau.step(val_loss)
                tmp_lr = plateau.get_last_lr()[0]
                if tmp_lr != curr_lr:
                    print(f'Learning rate update on plateau at epoch {epoch}: {curr_lr} -> {tmp_lr}', flush=True)
                    curr_lr = tmp_lr

            # Checkpoint model
            if ddp: dist.barrier()  # make sure all training in epoch is done before saving
            if rank == 0:
                helper.add(train_loss, val_loss)
                helper.print(epoch)
                if ddp:
                    stop_signal = helper.checkpoint(model.module, epoch)
                else:
                    stop_signal = helper.checkpoint(model, epoch, search)

            # Check for stop training signal
            if ddp: dist.barrier()  # make sure to not move forward with training while saving in rank0
            if ddp: dist.all_reduce(stop_signal, op=dist.ReduceOp.SUM, group=cpu_grp)
            if stop_signal.item() > 0:
                print(f'No improvement, stopping at epoch {epoch}', flush=True)
                break

            if rank == 0:
                ty = time.time()
                print(f'Epoch {epoch} done in {ty - tx} seconds', flush=True)

        if rank == 0:
            t2 = time.time()
            print(f'Run completed in {t2 - t1}', flush=True)

        return best_val

    finally:
        if rank == 0 and helper is not None:
            helper.finish(search)


# =================================================================================
# Main
# =================================================================================
print(f'Job ID: {os.environ["SLURM_JOBID"]}', flush=True)

# Set up DDP-necessary identifications
if ddp:
    rank = int(os.environ['SLURM_PROCID'])
    world_size = int(os.environ['WORLD_SIZE'])
    gpus_per_node = int(os.environ['SLURM_GPUS_ON_NODE'])
    assert gpus_per_node == torch.cuda.device_count()
    print(f'Rank {rank} of {world_size} on {gethostname()} with {gpus_per_node} allocated GPUs per node', flush=True)

    dist.init_process_group('nccl', rank=rank, world_size=world_size, timeout=timedelta(minutes=2))
    if rank == 0: print(f'Init: {dist.is_initialized()}', flush=True)
    local_rank = rank - gpus_per_node * (rank // gpus_per_node)
    torch.cuda.set_device(local_rank)
else:
    world_size = 1
    rank = 0
    local_rank = torch.device('cuda')

# Create DataLoaders once so every Optuna trial reuses the same workers/datasets
train_loader, val_loader, sampler = prep_loaders(exp, model_name, rank, world_size, ddp=ddp, drop_vars=drop_vars)

# Create CPU backend for aggregating losses across GPUs
if ddp:
    cpu_grp = dist.new_group(backend='gloo')
    dist.barrier()
else:
    cpu_grp = None

try:
    if search:
        if optuna is None:
            raise ImportError('Optuna is required for search mode. Install it with `pip install optuna`.')
        if ddp:
            try:
                from optuna_integration import TorchDistributedTrial
            except ImportError:
                try:
                    from optuna.integration import TorchDistributedTrial
                except ImportError as e:
                    raise ImportError(
                        'DDP search requires Optuna\'s TorchDistributedTrial. '
                        'Install `optuna-integration` for newer Optuna versions.'
                    ) from e

        study_kwargs = dict(
            study_name=f'{model_name}_search',
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=0),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=WARMUP),
        )
        if optuna_storage is not None:
            study_kwargs['storage'] = optuna_storage
            study_kwargs['load_if_exists'] = True
        study = optuna.create_study(**study_kwargs)

        def objective(trial):
            # In DDP mode every rank must run the same trial. rank 0 owns the real
            # trial; the other ranks pass None and receive the sampled values.
            if ddp:
                trial = TorchDistributedTrial(trial if rank == 0 else None, group=cpu_grp)
            hps = suggest_hps(trial)
            if rank == 0:
                print(f'Hyperparameters: {hps}', flush=True)
            return run_training(
                hps, train_loader, val_loader, sampler, local_rank,
                rank=rank, world_size=world_size, ddp=ddp, cpu_grp=cpu_grp, trial=trial,
            )

        study.optimize(objective, n_trials=n_trials, catch=(ValueError,))

        if rank == 0:
            print(f'Number of finished trials: {len(study.trials)}', flush=True)
            try:
                best = dict(study.best_trial.params)
                if 'Na' in best:
                    best['Nb'], best['Nc'] = 2 * best['Na'], best['Na']
                if 'lr' in best:
                    best['max_lr'] = best['lr'] * 50
                print(f'Best trial value: {study.best_value}', flush=True)
                print(f'Best hyperparameters: {best}', flush=True)
                with open(MODEL_PTH / 'best_hyperparams.json', 'w') as f:
                    json.dump({'value': study.best_value, 'params': best}, f, indent=4)
            except ValueError:
                print('No completed trials to report.', flush=True)
    else:
        hps = fixed_hps()
        if rank == 0:
            print(f'Hyperparameters: {hps}', flush=True)
        run_training(
            hps, train_loader, val_loader, sampler, local_rank,
            rank=rank, world_size=world_size, ddp=ddp, cpu_grp=cpu_grp,
        )

except ValueError as e:
    print(f'[ERROR]: Loss is nan with message {e}, exiting...')
except Exception as e:
    print(f'[ERROR]: Main on {local_rank} @ {time.time()} -- {e}')
    raise e
finally:
    cleanup(ddp)
