# REPO.md — session bootstrap guide

Quick orientation for AI sessions (and me). Everything here was established
empirically during the Dec 2026 rework on the `updates` branch; the numbers
quoted are measured, not aspirational. Read this before changing anything.

## 1. What this is

ML correction of the central-US **diurnal cycle of precipitation (DCP)**:
MERRA2 3-hourly instantaneous 3-D states -> observed MSWEPv3 3-h precip,
regressed as a **conditional distribution** (multi-quantile pinball), MCS-
filtered timesteps only. The model is a small 3D UNet (`Simple`) with a
monotone 7-channel quantile head. Verification is against a local-feature
probe ladder (`baselines.py`), not eyeballed loss curves.

## 2. Task & data (the hard facts)

- **Inputs**: 6 vars (U,V,OMEGA,H,T,QV) x 28 lev x 81x145 (CUS domain),
  standardized with **train-only** stats (`models/<name>/norm_vars.json`).
- **Target**: MSWEP 3-h accum, 53x65 ROI (lat 25-51, lon -110..-70), stored
  as standardized log1p; expm1 is monotone so quantiles transfer to mm.
- **Data**: zarrs on scratch — local `~/scratch/{cus,mswepv3}.zarr`,
  cluster `/scratch/eastinev/`. 11,431 MCS-filtered JJA timesteps 2004-2021.
- **Splits are year blocks** (train 2004-2019 / val 2020 / test 2021).
  `file_utils.write_t_strs` would generate *random* splits if ever rerun —
  don't. `models/` is **gitignored**: run `baselines.py` once per machine to
  (re)write `quantile_levels.json` before training (train.ipynb asserts).
- **Effective sample size ~274 storm episodes** (3h-contiguous runs; mean
  37 steps). 64% of target pixels are exactly 0; top-5% of pixels carry 78%
  of rain mass. **Test-2021 is the wettest year** — test numbers read worse
  for year reasons, not model reasons. These facts bound everything; no
  hyperparameter search changes them.
- Every config bottoms at **epoch ~9-14** regardless of schedule length;
  long schedules just drift. Run-to-run val noise is ~±0.001-0.002, so
  single-run deltas below that are meaningless (use 2-3 seeds to compare).

## 3. Current model & winning recipe

`Simple(base=4, Na=Nb=Nc=1, ~1.04M params, bias=True, lin_act=0.1)` with
`q_grid=[0.1,0.25,0.5,0.75,0.9,0.95,0.99]`. Head = `QuantileHead`
(anchor conv + cumulative softplus increments => monotone channels,
**zero-init weights + levels bias** => starts as per-quantile climatology;
call `init_quantile_levels` AFTER `init_conv_weights`).

**Best run (epoch-9 EMA, cluster)**: wd=0.05, drop_p=0, bs=16,
lr 5e-4 AdamW, episode-aware batches, warmup+cosine, EMA 0.999, clip 7.0,
`Q_WEIGHTS=[1,1,1,1,1,1,0.2]` (q99 downweighted to ~0.032 of the loss).
Every channel beats the MLP line (lq95 0.0831 vs 0.1077 = -23%; lq99 0.0291
vs 0.0359 = -19%); uniform val pinball ~0.0936 (~15% under the line);
mm-space `resid_mean` ~ 0; pcc 0.53; fig-2 exceedance peak 0.04-0.045 vs obs
0.05-0.055 (was 0.015 in the hedged run).

NOTE: the repo's `train.ipynb` still carries older defaults (wd=0.2,
drop_p=0.05, bs=32) — the winning values above were set on the cluster copy.
History of what mattered: **wd=0.2 was suppressing tail amplitude** and
**uniform q99 weight (1/7) poisoned the shared channels** (lq95 regressed
25% when q99 entered at equal weight); downweighting q99 + cutting wd fixed
the tail. The 6-grid/7-grid switch itself is a one-command
`baselines.py --grid ...` swap; checkpoints are grid-locked (strict load).

## 4. File map

**Live (used):**
- `simple.py` — `Simple` model; `init_conv_weights`, `init_quantile_levels`.
- `Components.py` — convs/Attn/`QuantileHead` (the monotone head).
- `loss.py` — `QUANTILE_GRID`, `multi_quantile(weights=...)`,
  `pinball_per_quantile`, `quantile_mean` (space matters, see §6).
- `OTPrecipDataset.py` — zarr loader + `split_episodes` +
  `EpisodeBatchSampler` (distinct episodes per batch; __len__ matches the
  old drop_last count so schedulers are unaffected). CESM support:
  `CESM_EXP='.CTRL'/'.4K'` -> `cesm_{run}_met/p.zarr` on scratch, vars
  aliased Z3->H, Q->QV, PRECT->precipitation.
- `baselines.py` — the scoreboard: writes `quantile_levels.json` (head init
  levels) + prints the ladder (global clim / pixel clim / linear-14 /
  MLP-14). `--grid`, `--n-train`, `--epochs`, `--seed` flags. Rerun per
  machine; rerun when the grid changes.
- `verification.py` — repo-side, locally testable scores for the quantile
  model: `ets` (explicit-threshold, per sample), `brier` (exceedance
  probability), `pinball_per_timestep`, `p_exceed_torch` (matches the
  analysis-notebook `p_exceed` bit-for-bit), `importance_stats` (NaN-aware
  mean/med/IQR/whiskers for box plots).
- `analysis_utils.py` — xarray helpers (`perturb`, `lat_wtd_mean`,
  `utc_to_lst`-adjacent plotting pieces, `build_exp_note`) + **`perturb_tensor`**:
  the torch-space mirror of `_perturb` ('shuffle' + 'scale'; linear types
  commute with the affine per-var standardization, so standardized-space
  perturbation is exact).
- `test_model.py` — `prep_model` (reads q_grid AND q_weights from
  hyperparams.json), `load_model` (strict), `MeanFieldAdapter`/
  `mean_field(net, norm_vars_pth, space=...)`, `quantile_predictions`
  (the quantile store; supports perturb_dict for shuffle experiments). The
  Gen-1 `run_feature_importance` CSV pipeline further down is superseded by
  the battery (below) and stays dead.
- `notebooks/train.ipynb` — **the live training path.** cell 2 config;
  cell 4 loads quantile_levels.json (asserts baselines ran); cell 5
  train/validate with per-quantile stats; cell 6 episode-aware loaders;
  cell 9 model + Q_WEIGHTS + level init; cell 11 loop.
- `notebooks/testing.ipynb` — products: `quantile_predictions` -> writes
  `MODEL_QUANT{NOTE}.nc` (vars `q10..q99` + `precip` = model mean field +
  `ref_precip` = observed, all mm/3h; attrs: grid/qvars/space/mode/exp/
  cesm_exp/population). The legacy `check_accuracy` + `MODEL_PRED` path is
  **retired** (pointer cell + git history). CESM runs: `CESM_EXP='.CTRL'/'.4K'`
  -> `MODEL_QUANT_CESM.{CTRL,4K}.nc`.
- `notebooks/precip_analysis.ipynb` — figures. cell 6 loads the stores and
  builds slim single-`precip` entries (obs = the store's `ref_precip`, the
  exact scored population); cells 17-21: `p_exceed`, `hov_mean`,
  `hov_exceedance`, `hov_pooled_percentile`, `plot_quant_hovmoller` + the
  four Hovmollers (mean pair / exceedance pair / observed band-p90 /
  conditional-q90 panel — read the currency notes in cell 17). LST
  machinery: `utc_to_lst`, `bin_3hourly`, `wrap_0hr`.
- `TrainHelper.py` — checkpoint-on-best-EMA-val (early stop is disabled).

**Stale / partial:**
- `notebooks/train.py` — cluster script version; still on the OLD loss path
  (SqueezeNet composite), no episode batching, no q_grid. Don't use for real
  runs without porting the notebook config.
- `train_model.py`, `test_model.py:main()` (wrong arg arity, dead),
  `notebooks/scaling.ipynb`, `notebooks/scratch.ipynb`, `scratch.py`,
  `simple2d.py`, `analysis.py`, `get_*.py` — older eras; untouched.

**Dead / legacy:**
- `Dummy.py` (output crop mismatch), loss.py's `SqueezeNet`/`neg_pen`/
  `wt_mae` (single-channel era; `wt_mae` references undefined MIN/MAX),
  `simple.py:main()` (defaults to a 75M-param config — not the real one),
  the `ATTN=False` fallback in `invS1` (would crash; ATTN=True is always on).
- Old checkpoints: any `params.pth` from before the quantile era (e.g. the
  Dec-24 local copy) won't load into current heads. Keep each checkpoint
  **paired with its `hyperparams.json`** (records q_grid + q_weights); the
  6-grid-era best is backed up on the cluster as a pair. Current model dir
  names (e.g. `ff_JJA_F00h`, `ffnoQW_JJA_F00h`) are runtime config set in
  the notebooks' first cells — `models/` is gitignored, so each machine
  carries its own checkpoints/stores.

## 5. Scoreboard (7-grid, val-2020, uniform scoring)

global clim 0.1518 | pixel clim 0.1477 | linear-14 0.1344 | **MLP-14 0.1104**
(6-grid MLP line: 0.1227). Best model: ~0.0936, every channel under the
line, margin grows with level (0% q10 -> -23% q95) = the spatial-context
signature. Product references, fig-2 peak P(>=5mm/3h): hedged run 0.015 |
local probe 0.034 | best model 0.04-0.045 | train-years hour-clim 0.047 |
observed test-2021 ~0.052 (val-2020: 0.067). Two-part head (P(wet) +
wet-intensity) was **measured at local-probe level to add nothing** to the
composed exceedance (0.032 vs 0.034) — don't build it for amplitude.

## 6. Product semantics — the rules that keep figures honest

1. Channels are **conditional quantiles of log1p(precip)**. NEVER average
   quantile values across time/pixels (mixture != conditional; "mean of the
   q90 channel" is not "observed p90"). Composite only in linear currencies:
   **probabilities** (`p_exceed`, threshold exceedance) and **conditional
   means** (the `mean` var). Both match observed composites by construction
   for a calibrated model (law of total expectation).
2. **Space matters for means**: trapezoid in log1p space -> geometric-type
   mean, reads ~45% low (Jensen). The store's `precip` (model mean) and
   `MeanFieldAdapter(space='mm')` compute the SAME field: unstandardize each
   channel FIRST, then trapezoid -> arithmetic E[Y|X], ~+5.7% high (trapezoid
   over convex tails; concentrates at composite peaks). Never integrate in
   log1p space and expm1; never double-unstandardize.
3. `p_exceed` edges: t <= q10 -> 0.9 (honest floor); t > q99 -> 0 (tail
   truncated). With `pool_pixels=False` (default) the pooled-percentile
   Hovmoller lat-band-means FIRST then percentiles over days — the classic
   envelope; the pooled-pixel version is degenerate in this zero-inflated
   field.
4. Weighted `Q_WEIGHTS` is a **training-only** knob; every scorer (lq*
   stats, baselines ladder, coverage) stays uniform. The `loss` stat is the
   weighted objective — don't compare across weighting schemes; compare
   per-channel lq values.

## 7. Workflows

- **Train** (cluster): run `baselines.py NNall_JJA_F00h` once (writes
  quantile_levels.json), set config in train.ipynb cell 2/9 (use the §3
  recipe), run cells 0-11. Expect the val bottom at epoch ~9-14; the EMA
  checkpoint at the val min is the artifact. `params.pth` +
  `hyperparams.json` are the pair to keep.
- **Test / products** (cluster): restart kernel; testing.ipynb cells 0-8:
  `quantile_predictions` -> `MODEL_QUANT{NOTE}.nc` (the only output path).
- **Per-level shuffle battery** (cluster): testing.ipynb cells 9-11.
  Cache the standardized test inputs ONCE via the fast loader
  (`ret_as_tnsr=True`, raw + standardize-in-torch -- perturbation types are
  linear so they commute with standardization), then per experiment:
  `perturb_tensor` + a batched forward + per-timestep scores.  Three score
  currencies: per-channel pinball (primary, importance vs intensity level),
  mean-field ETS at 1/5/10 mm/3h (legacy continuity), exceedance Brier.
  Conventions: pinball/Brier imp = pert-ctrl; ETS imp =
  (ctrl-pert)/(ctrl+eps).  Outputs: `PERTURB_SCORES{NOTE}.npz` (raw
  per-timestep arrays -- box plots/outliers from these),
  `perturb_importance{NOTE}.csv` (tidy stats), `{var}_shuffle{NOTE}.csv`
  (legacy schema, event = mean field >= 5 mm/3h -- `plot_importance` reads
  these unchanged).  Grid: 6 vars x 28 levels + whole-var reference rows,
  3 seeded realizations ~35 min on GPU.  Reading note: small single-level
  deltas with a large whole-var delta = importance distributed across
  levels (vertical correlation), not absent.
- **Figures**: precip_analysis.ipynb cell 6 loads `MODEL_QUANT.nc` (both
  models + obs from `ref_precip`); cells 18-21 build (1) observed band-p90
  Hovmoller, (2) model-vs-obs exceedance pair, (3) mean diurnal pair,
  (4) conditional-q90 panel. Threshold defaults to observed wet-p90
  (override `T_EXCEED`). The CESM section reads
  `MODEL_QUANT_CESM.{CTRL,4K}.nc` as slim single-`precip` views.
- **Cluster-only imports**: `metrics.py`, `analysis_utils.py` (perturb,
  cum_pcc/cum_ets, lat_wtd_mean) live in `/home/eastinev/ai`, not the repo.
  Local smoke tests stub them.

## 8. Environment & gotchas

- Conda env `cusnn` (AGENTS.md rules: no downloads without asking).
- Everything must run **from `notebooks/`** — paths resolve via
  `Path.cwd().parent` (dataset + model dir). `baselines.py` runs from repo
  root.
- Restart kernels after pulling — imported modules cache.
- Grid comparability: 6-grid vs 7-grid *totals* differ (MLP 0.1227 vs
  0.1104); compare per-channel lq or ladder-relative position.
- Local GPU is 7.6GB — smoke at bs<=32, base=4 fits (~3.2 GiB peak).

## 9. State of play & open items (Dec 2026)

Model is effectively **done for the paper**: every channel under the local
ladder, products recovered (fig-2 ~80-85% of observed peak, at climatology
parity; fig-3 mean diurnal ~observed with a small explainable peak excess).
Remaining before writeup, in order:

1. **Per-channel coverage (PICP)** on the epoch-9 checkpoint — the
   calibration certificate; ~30 lines, also decides whether fig-3's peak
   excess is the trapezoid convexity bias (annotate ~5-10%) or genuine tail
   over-dispersion (keep the EMA, stop earlier next time).
2. Fig-2 at a second threshold (e.g. 2 mm and/or 10 mm) — shows calibration
   holds across intensity, not just one level.
3. **Frozen test-2021 evaluation** with the full reporting set: fig-2 with
   the climatology line on the panel, per-channel pinball vs ladder table,
   coverage table, fig-3 annotated, q90-channel Hovmoller for propagation.
4. **Run the shuffle battery** (testing.ipynb cells 9-11) on the de-hedged
   checkpoint: `PERTURB_SCORES.npz` holds the raw per-timestep score arrays
   (box plots/outliers straight from these), the tidy CSV carries
   per-channel importance, and `plot_importance` reads the legacy
   `{var}_shuffle.csv` outputs unchanged. The new product is the
   importance-vs-intensity (per-channel pinball) view. Still parked: the
   old showcase cells further down (testing cells ~13-19) still target the
   retired `check_accuracy` path — rewire only if those specific
   ratio-Hovmoller figures are wanted.
5. Optional, only if the mechanism story is wanted: single-variable
   ablations (wd-only vs q99-weight-only) — the winning run changed four
   things at once (wd, dropout, q99 weight, batch size), which is fine for
   products but not for attributing which lever did what.

Known residual biases, all named: last ~15% of fig-2 peak (2021 year-shift +
small calibration residual); mean-field convexity overshoot at peak bins;
event-level conditional-mean blur (physics, not fixable). Do not chase these
with hyperparameters — they are at or below the noise floor where more
tuning helps.
