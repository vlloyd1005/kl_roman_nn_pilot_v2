#!/bin/bash
#SBATCH --job-name=kl_merge_bins
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 9c: route every val/test galaxy to its bin's model, write one pred_{val,test}.npz,
# score it against N4, and redo the likelihood / stacking plots with the binned model.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
TAG=${TAG:-NB}
python merge_bins.py --runs "$RUNS/$TAG"/bin* --out "$RUNS/$TAG"
python score.py "$RUNS/N4/aux_test.npz" "$RUNS/$TAG/pred_test.npz" --data "$DATA" | tee "$RUNS/score_$TAG.txt"
# Likelihood plots: the merged file carries the router's cos i, so the sin i < 0.7 cut uses it.
# (The own-angle sky panels need a deploy_frame.py file and are skipped here.)
python plot_lik.py --data "$DATA" --n4 "$RUNS/$TAG/pred_test.npz" --label "$TAG" --e6 "$RUNS/E6/pred_test.npz" \
    --fisher results_x10/fisher/fisher_test.npz --out "$RUNS/$TAG/figs_likelihood"
