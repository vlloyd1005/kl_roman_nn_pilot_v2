#!/bin/bash
#SBATCH --job-name=kl_shearfit
#SBATCH --array=0-49
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 2: maximum-posterior fit of every test galaxy with forward.py, started from N4's predictions.
# 2073 test galaxies / 50 tasks ≈ 42 per task; ≈5 CPU-min per galaxy -> ≈30 min per task on 8 cores.
# Output folder: $RUNS/$FITS_NAME (default "fits"). Random subset: set SUBSET (same rows in every task).
#   quick look:  sbatch --array=0-9 --export=ALL,FITS_NAME=fits_sub200,SUBSET=200,N_SHARDS=10 02_shearfit_array.sh
#   full test:   sbatch --export=ALL,FITS_NAME=fits_full 02_shearfit_array.sh
#   validation:  sbatch --export=ALL,FITS_NAME=fits_val,SPLIT=val 02_shearfit_array.sh   (calibrates the fit's errors)
#   redo shard 3 of a 50-shard run:  sbatch --array=3 --export=ALL,FITS_NAME=fits 02_shearfit_array.sh
# If the variables don't reach the job, pass them explicitly:  sbatch --export=ALL,FITS_NAME=...,SPLIT=... 
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
FITDIR="$RUNS/${FITS_NAME:-fits}"
SPLIT=${SPLIT:-test}
# number of shards the galaxies are split into: fixed (NOT the array size), so that
# --array=3 re-runs exactly shard 3 of 50.  Use N_SHARDS=10 with --array=0-9 for a 10-task run.
N_SHARDS=${N_SHARDS:-50}
echo "FITS_NAME=${FITS_NAME:-fits} SPLIT=$SPLIT SUBSET=${SUBSET:-all} shard $SLURM_ARRAY_TASK_ID of $N_SHARDS -> $FITDIR"
mkdir -p "$FITDIR"

python shearfit.py --data "$DATA" --split "$SPLIT" --psf_table "$PSF" \
    --init_pred "$RUNS/N4/aux_${SPLIT}.npz" \
    --procs "$SLURM_CPUS_PER_TASK" --max_nfev 200 ${SUBSET:+--subset $SUBSET} \
    --shard "$SLURM_ARRAY_TASK_ID" --n_shards "$N_SHARDS" \
    --out "$FITDIR/shard_${SLURM_ARRAY_TASK_ID}.npz"
