#!/usr/bin/env python
# coding: utf-8
"""Train the precipitation-correction model.

Normal training (one GPU, fixed hyperparameters):

    python train.py NNall_JJA_F00h --n-epochs 500

Hyperparameter search (one worker per GPU; see train_search.sl):

    python train.py NNall_JJA_F00h --search --n-trials 1

Each search worker takes trials from one shared Optuna study and exits, so
Slurm decides how many run and where.  Trials write no checkpoints; only a
normal run saves params.pth.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
import copy
import numpy as np
import os
import sys
sys.path.append('/home/eastinev/ai')
sys.path.append('/home/eastinev/ai/incept')
import time
import json
from argparse import ArgumentParser
from datetime import datetime, timedelta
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
from OTPrecipDataset import OTPrecipDataset, collate_samples
# other
from loss import SqueezeNet, huber, mse, wt_mse, mae


# =================================================================================
# Configuration
# =================================================================================
DEFAULT_MODEL = 'NNall_JJA_F00h'
MCS = True
BATCH_SIZE = 16  # timesteps per batch; tune for GPU memory
D, H, W = 28, 81, 145
WARMUP = 8

# Loss functions that used to be sampled in the random-search block.
LOSS_FNS = {
    'huber': huber,
    'mse': mse,
    'wt_mse': wt_mse,
    'mae': mae,
}


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        if hasattr(model, 'module'):
            model = model.module
        self.updates += 1
        # Ramp the decay up during early training instead of using the full value immediately.
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))

        ema_params = dict(self.ema.named_parameters())
        for name, p in model.named_parameters():
            ema_params[name].mul_(decay).add_(p.detach(), alpha=1.0 - decay)

        ema_buffers = dict(self.ema.named_buffers())
        for name, b in model.named_buffers():
            ema_buffers[name].copy_(b.detach())


# =================================================================================
# Training / validation / setup helpers
# =================================================================================
def model_dir(model_name):
    return Path('/home', 'eastinev', 'ai', 'incept', 'models', model_name)


def drop_vars_for(model_name):
    """Variables left out of the input when the model name says so (e.g. noQW_JJA_F00h)."""
    if 'no' in model_name:
        drt = model_name.split('_')[0]
        idx = drt.find('no')
        drop_tmp = list(drt[idx:])[2:]
        return [s.replace('Q', 'QV').replace('W', 'OMEGA') for s in drop_tmp]
    return []


def setup_device():
    """Return the one GPU this process should use."""
    devices = [d for d in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if d]
    local_id = os.environ.get('SLURM_LOCALID')
    if local_id is not None and len(devices) > 1:
        # Several tasks share a node (srun --ntasks-per-node=4): each task sees all four
        # GPUs, so take the one matching this task's node-local index.
        os.environ['CUDA_VISIBLE_DEVICES'] = devices[int(local_id) % len(devices)]
    elif local_id is not None and not devices:
        os.environ['CUDA_VISIBLE_DEVICES'] = local_id
    return torch.device('cuda')


def _loss_value(loss_fn, out, target):
    loss = loss_fn(out, target)
    if isinstance(loss, (tuple, list)):
        loss = sum(loss)
    return loss


def train(model, device, train_loader, optimizer, loss_fn, ema=None):
    try:
        losses, Ns = [], []
        model.train()
        for i, (source, target, tt) in enumerate(train_loader):
            source, target = source.float().to(device, non_blocking=True), target.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(source)
            loss = _loss_value(loss_fn, out, target)
            losses.append(loss.item())
            Ns.append(source.shape[0])
            loss.backward()
            tot_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
        return torch.sum(torch.tensor(losses) * torch.tensor(Ns)), torch.sum(torch.tensor(Ns))
    except Exception as e:
        print(f'[ERROR]: Training on {device} @ {time.time()} -- {e}', flush=True)
        raise e
        return

def validate(model, device, val_loader, loss_fn):
    try:
        losses, Ns = [], []
        model.eval()  # think this is OK here but make sure.?
        with torch.no_grad():
            for i, (source, target, tt) in enumerate(val_loader):
                source, target = source.float().to(device, non_blocking=True), target.float().to(device, non_blocking=True)
                out = model(source)
                loss = _loss_value(loss_fn, out, target)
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

def prep_loaders(exp, model_name, drop_vars=[]):
    n_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    print(n_workers)
    prefetch = 1
    shuffle = True
    # Create datasets
    train_ds = OTPrecipDataset('train', exp, model_name, sel_mcs=MCS, drop_vars=drop_vars)
    val_ds = OTPrecipDataset('val', exp, model_name, sel_mcs=MCS, drop_vars=drop_vars)

    # Batch timesteps into fixed-size tensors (or concatenated xarray Datasets)
    # Create training loader
    # Workers batch-fetch timesteps directly from zarr (see __getitems__);
    # pin_memory enables async host->GPU copies for the non_blocking .to() in train/validate.
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=n_workers,
        collate_fn=collate_samples,
        prefetch_factor=prefetch if n_workers else None,
        drop_last=True,
        persistent_workers=bool(n_workers),
        pin_memory=True,
    )

    # Create validation loader
    # persistent_workers matters here: validation runs twice per epoch (model + EMA)
    # and respawning workers each time re-forks and re-opens the zarr stores.
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=n_workers,
        collate_fn=collate_samples,
        prefetch_factor=prefetch if n_workers else None,
        persistent_workers=bool(n_workers),
        pin_memory=True,
    )

    return train_loader, val_loader


# =================================================================================
# Hyperparameters
# =================================================================================
def suggest_hps(trial):
    """Sample every hyperparameter that used to live under `if search:`."""
    base = trial.suggest_categorical('base', [4, 8, 12])  #[6, 8, 12, 16, 24, 32])
    #lin_act = trial.suggest_categorical(
    #    'lin_act', [*np.linspace(0.05, 0.3, 10).tolist(), 1.0]
    #)
    lin_act = 0.1
    Na = trial.suggest_int('Na', 1, 5)
    Nb, Nc = 2 * Na, Na
    lr = trial.suggest_categorical('lr', np.logspace(-5, -1, 20).tolist())
    max_lr = lr * 50
    wd = trial.suggest_categorical(
        'wd',
        sorted(set(np.append(np.logspace(-3, -1, 10), np.linspace(0.0, 0.2, 2)).tolist())),
    )
    drop_p = 0.0  #trial.suggest_categorical('drop_p', np.linspace(0.0, 0.1, 3).tolist())
    bias = trial.suggest_categorical('bias', [True, False])
    #bias = True
    # `opt_type` used to be fixed to 'adamw' in the search block; now it is tunable too.
    opt_type = 'adamw'  #trial.suggest_categorical('optim', ['adamw', 'adam', 'sgd'])
    loss_name = 'SqueezeNet'  #trial.suggest_categorical('loss_fn', list(LOSS_FNS))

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


class TrialHelper(TrainHelper):
    """Search mode: same early stopping as TrainHelper, but writes nothing to models/<name>/.

    Every trial would otherwise overwrite hyperparams.json, including the one that
    belongs to a trained model.
    """

    def _save_hyperparams(self):
        pass


# =================================================================================
# Single training run (one Optuna trial, or one normal run)
# =================================================================================
def run_training(hps, train_loader, val_loader, device, model_name, C, n_epochs,
                 search, trial=None):
    base, lin_act = hps['base'], hps['lin_act']
    Na, Nb, Nc = hps['Na'], hps['Nb'], hps['Nc']
    lr, wd, drop_p, bias = hps['lr'], hps['wd'], hps['drop_p'], hps['bias']
    opt_type = hps['optim']
    loss_name = hps['loss_fn']
    loss_fn = LOSS_FNS[loss_name] if loss_name in LOSS_FNS else SqueezeNet(model_name).to(device).float()

    # Create model
    model = Simple(C, depth=D, Na=Na, Nb=Nb, Nc=Nc, base=base, bias=bias, drop_p=drop_p, lin_act=lin_act).to(device).float()

    # Dry-run for Lazy modules so every parameter is materialised before training
    model(torch.ones(1, C, D, H, W).to(device))
    model.init_conv_weights()

    # Create EMA model after dry-run so Lazy layers are fully materialised
    ema = ModelEMA(model, decay=0.999)

    # Create optimizer
    optimizer = prep_optimizer(model.parameters(), lr, wd, opt_type)

    # Create scheduler
    # plateau = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2, cooldown=0, threshold=1e-3, min_lr=1e-6)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - WARMUP, eta_min=1e-6)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[WARMUP])

    # Create TrainHelper to manage training progress (trials write no files to the model dir)
    helper = TrialHelper(model_name, hyperparams=hps) if search else TrainHelper(model_name, hyperparams=hps)

    best_val = float('inf')

    try:
        curr_lr = lr
        t1 = time.time()
        for epoch in range(1, n_epochs + 1):
            tx = time.time()

            # Train epoch
            l, n = train(model, device, train_loader, optimizer, loss_fn, ema=ema)

            # Collect training loss and validate
            train_loss = l / n
            if not torch.isfinite(train_loss).item():
                raise ValueError(f'Non-finite training loss at epoch {epoch}')
            raw_val = validate(model, device, val_loader, loss_fn)
            val_loss = validate(ema.ema, device, val_loader, loss_fn)
            print(f'Raw val: {float(raw_val):.5f} | EMA val: {float(val_loss):.5f}', flush=True)
            if not torch.isfinite(val_loss).item():
                raise ValueError(f'Non-finite EMA validation loss at epoch {epoch}')

            best_val = min(best_val, float(val_loss))

            # Optuna pruning (uses the validation loss reported for this epoch)
            if trial is not None:
                trial.report(float(val_loss), epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Step LR scheduler
            scheduler.step()
            # if epoch < WARMUP:
            #     warmup.step()
            # else:
            #     plateau.step(val_loss)
            #     tmp_lr = plateau.get_last_lr()[0]
            #     if tmp_lr != curr_lr:
            #         print(f'Learning rate update on plateau at epoch {epoch}: {curr_lr} -> {tmp_lr}', flush=True)
            #         curr_lr = tmp_lr

            # Checkpoint model
            helper.add(train_loss, val_loss)
            helper.print(epoch)
            stop_signal = helper.checkpoint(ema.ema, epoch, search)

            # Check for stop training signal
            if stop_signal.item() > 0:
                print(f'No improvement, stopping at epoch {epoch}', flush=True)
                break

            ty = time.time()
            print(f'Epoch {epoch} done in {ty - tx} seconds', flush=True)

        t2 = time.time()
        print(f'Run completed in {t2 - t1}', flush=True)

        return best_val

    finally:
        helper.finish(search)


# =================================================================================
# Optuna search
# =================================================================================
def make_storage(spec):
    """Journal file for a path, RDB (with heartbeat) for a database URL."""
    if '://' in spec:  # e.g. postgresql://user:pw@host/optuna
        return optuna.storages.RDBStorage(
            url=spec,
            heartbeat_interval=60,
            grace_period=180,
            heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=1),
        )
    return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(spec))


def fail_stale_trials(study, hours):
    """Mark RUNNING trials older than `hours` as failed.

    Journal storage has no heartbeat, so a trial whose Slurm task was killed stays RUNNING
    forever.  Pick `hours` larger than the Slurm --time so live trials are not marked too.
    """
    if not hours:
        return
    cutoff = datetime.now() - timedelta(hours=hours)
    stale = [t for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
             if t.datetime_start is not None and t.datetime_start < cutoff]
    for t in stale:
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)
        print(f'Marked stale running trial {t.number} as failed', flush=True)


def write_best_hyperparams(study, path):
    """Refresh the summary of the best completed trial.

    Many workers run independently, so there is no single "end of search"; each worker
    rewrites this after its trials.  Atomic replace keeps readers from seeing a half file.
    """
    try:
        best = dict(study.best_trial.params)
    except ValueError:  # no completed trials yet
        print('No completed trials to report.', flush=True)
        return
    if 'Na' in best:
        best['Nb'], best['Nc'] = 2 * best['Na'], best['Na']
    if 'lr' in best:
        best['max_lr'] = best['lr'] * 50
    print(f'Best trial value: {study.best_value}', flush=True)
    print(f'Best hyperparameters: {best}', flush=True)

    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump({'value': study.best_value, 'params': best}, f, indent=4)
    os.replace(tmp, path)


def run_search(args, device, drop_vars):
    C = 6 - len(drop_vars)
    model_path = model_dir(args.model_name)
    model_path.mkdir(parents=True, exist_ok=True)  # journal file needs the directory
    storage_spec = args.storage or str(model_path / 'optuna_journal.log')
    study = optuna.create_study(
        study_name=args.study_name or f'{args.model_name}_search',
        storage=make_storage(storage_spec),
        load_if_exists=True,  # join the study if another worker created it
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=args.seed, constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=WARMUP),
    )
    fail_stale_trials(study, args.stale_hours)
    print(f'Study {study.study_name} on {storage_spec}: {len(study.trials)} existing trials', flush=True)

    # Create DataLoaders once so every Optuna trial reuses the same workers/datasets
    train_loader, val_loader = prep_loaders(args.exp, args.model_name, drop_vars)

    def objective(trial):
        hps = suggest_hps(trial)
        print(f'Trial {trial.number} hyperparameters: {hps}', flush=True)
        return run_training(
            hps, train_loader, val_loader, device, args.model_name, C, args.n_epochs,
            search=True, trial=trial,
        )

    study.optimize(
        objective,
        n_trials=args.n_trials,
        catch=(ValueError, torch.cuda.OutOfMemoryError),
        gc_after_trial=True,
    )
    write_best_hyperparams(study, model_path / 'best_hyperparams.json')


# =================================================================================
# Main
# =================================================================================
def parse_args(argv=None):
    parser = ArgumentParser(description='Train, or run one Optuna search worker.')
    parser.add_argument('model_name', nargs='?', default=DEFAULT_MODEL,
                        help=f'model directory name (default: {DEFAULT_MODEL})')
    parser.add_argument('-e', '--exp', default='cus', help='experiment (default: cus)')
    parser.add_argument('--n-epochs', type=int, default=500, help='epoch cap (default: 500)')
    parser.add_argument('-s', '--search', action='store_true',
                        help='run as an Optuna worker against the shared study')
    parser.add_argument('--n-trials', type=int, default=1,
                        help='trials this worker process runs (default: 1)')
    parser.add_argument('--storage', default=None,
                        help='journal file path or database URL '
                             '(default: models/<model_name>/optuna_journal.log)')
    parser.add_argument('--study-name', default=None,
                        help='study name (default: <model_name>_search)')
    parser.add_argument('--seed', type=int, default=None,
                        help='TPE seed; leave unset when several workers run')
    parser.add_argument('--stale-hours', type=float, default=0,
                        help='mark RUNNING trials older than this as failed; 0 disables '
                             '(default: 0)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(f'Job ID: {os.environ.get("SLURM_JOBID", "none")}', flush=True)

    # Pick the GPU before anything touches CUDA
    device = setup_device()
    print(f'Using {device}, {torch.cuda.device_count()} visible device(s)', flush=True)

    drop_vars = drop_vars_for(args.model_name)
    print(f'Dropping {drop_vars}', flush=True)

    try:
        if args.search:
            if optuna is None:
                raise ImportError('Optuna is required for search mode. Install it with `pip install optuna`.')
            run_search(args, device, drop_vars)
        else:
            hps = fixed_hps()
            print(f'Hyperparameters: {hps}', flush=True)
            train_loader, val_loader = prep_loaders(args.exp, args.model_name, drop_vars)
            run_training(
                hps, train_loader, val_loader, device, args.model_name,
                6 - len(drop_vars), args.n_epochs, search=False,
            )

    except ValueError as e:
        print(f'[ERROR]: Loss is nan with message {e}, exiting...')
    except Exception as e:
        print(f'[ERROR]: Main on {device} @ {time.time()} -- {e}')
        raise e


if __name__ == '__main__':
    main()
