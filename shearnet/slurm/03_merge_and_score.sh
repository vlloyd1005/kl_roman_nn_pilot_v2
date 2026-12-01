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
#   sbatch --export=ALL,FITS_NAME=fits_val,SPLIT=val 03_merge_and_score.sh   (val fits: compare with N4 on val)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env

FN=${FITS_NAME:-fits}
SPLIT=${SPLIT:-test}
FITDIR="$RUNS/$FN"
python merge_fits.py "$FITDIR"/shard_*.npz --out "$FITDIR/pred_test.npz"
python score.py "$RUNS/N4/aux_${SPLIT}.npz" "$FITDIR/pred_test.npz" "$RUNS/E6/pred_${SPLIT}.npz" \
    --data "$DATA" --common_rows --out "$RUNS/score_${FN}_vs_net.json" | tee "$RUNS/score_${FN}_vs_net.txt"
