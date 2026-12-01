#!/bin/bash
#SBATCH --job-name=kl_score
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Step 3: merge the fit shards and compare fit vs network on the same galaxies (paired bootstrap).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env

python merge_fits.py "$RUNS"/fits/shard_*.npz --out "$RUNS/fits/pred_test.npz"
python score.py "$RUNS/N4/aux_test.npz" "$RUNS/fits/pred_test.npz" "$RUNS/E6/pred_test.npz" \
    --data "$DATA" --common_rows --out "$RUNS/score_fit_vs_net.json" | tee "$RUNS/score_fit_vs_net.txt"
