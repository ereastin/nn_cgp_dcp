#!/bin/bash
#SBATCH --job-name=opt_NNall
#SBATCH --output=/home/eastinev/ai/incept/_logs/%x_%A_%a.out
#SBATCH --error=/home/eastinev/ai/incept/_logs/%x_%A_%a.err
#SBATCH --array=0-49%16
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --chdir=/home/eastinev/ai/incept/notebooks
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=eastinev@bc.edu

# One worker per task, one trial per worker.  Every task joins the same Optuna
# study (models/<model_name>/optuna_journal.log), so the array range sets the
# number of trials and the %16 suffix caps how many run at once.
#
# Slurm does not allow trailing comments on #SBATCH lines, so the settings are
# explained here instead:
#   --array     50 trials, at most 16 running at once.
#   --partition 2-day limit; a slow trial can outlast `short` (12 h).
#   --time      wall-clock cap for the one trial this task runs.
#   --gres      gpu:a100:1 or gpu:l40s:1 skips the 16 GB V100s.
#   --cpus-per-task also the number of DataLoader workers.
#   --mem       56G, so four tasks fit on a 251G A100 node.
#
# Usage:
#   sbatch train_search.sl                   # 50 trials
#   sbatch --array=50-74%16 train_search.sl  # 25 more trials, same study

module load miniconda
conda activate cusnn

srun python train.py NNlimnoQW_JJA_F00h --search --n-trials 1 --stale-hours 1 --n-epochs 50
