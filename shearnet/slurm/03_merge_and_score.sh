#!/bin/bash
#SBATCH --job-name=kl_score
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 3: merge the fit shards and compare fit vs network on the same galaxies (paired bootstrap).
# Uses whatever shards exist in $RUNS/$FITS_NAME (missing/unfinished shards are simply left out).
#   FITS_NAME=fits_sub200 sbatch 03_merge_and_score.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env

FN=${FITS_NAME:-fits}
FITDIR="$RUNS/$FN"
python merge_fits.py "$FITDIR"/shard_*.npz --out "$FITDIR/pred_test.npz"
python score.py "$RUNS/N4/aux_test.npz" "$FITDIR/pred_test.npz" "$RUNS/E6/pred_test.npz" \
    --data "$DATA" --common_rows --out "$RUNS/score_${FN}_vs_net.json" | tee "$RUNS/score_${FN}_vs_net.txt"
