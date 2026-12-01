#!/bin/bash
#SBATCH --job-name=kl_recov
#SBATCH --array=0-49
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 5: recompute each fit's (g+, gx) covariance at its fitted parameters by central differences
# (no refitting; ~5 s per galaxy).  Needed for fits made before 2026-12-01 afternoon: least_squares'
# own Jacobian under-estimated the shear errors by up to ~100x for some galaxies.  New fits already
# do this, but running it again is harmless.
#   sbatch --export=ALL,FITS_NAME=fits     05_recov_array.sh      (test fits)
#   sbatch --export=ALL,FITS_NAME=fits_val 05_recov_array.sh      (val fits)
# Input: $RUNS/$FITS_NAME/pred_test.npz (written by 03; for val fits it holds the val galaxies).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
FITDIR="$RUNS/${FITS_NAME:-fits}"
N_SHARDS=${N_SHARDS:-50}
echo "recov: $FITDIR/pred_test.npz shard $SLURM_ARRAY_TASK_ID of $N_SHARDS"
mkdir -p "$FITDIR/recov"
python shearfit.py --data "$DATA" --psf_table "$PSF" --recov "$FITDIR/pred_test.npz" \
    --procs "$SLURM_CPUS_PER_TASK" --shard "$SLURM_ARRAY_TASK_ID" --n_shards "$N_SHARDS" \
    --out "$FITDIR/recov/shard_${SLURM_ARRAY_TASK_ID}.npz"
