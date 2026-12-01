#!/bin/bash
#SBATCH --job-name=kl_hybrid
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 6: merge the recomputed-covariance shards, build the fit/network hybrid, score everything.
#   sbatch --export=ALL,FITS_NAME=fits,SPLIT=test         06_hybrid_and_score.sh
#   sbatch --export=ALL,FITS_NAME=fits_val,SPLIT=val      06_hybrid_and_score.sh
# Hybrid: the fit is used unless flagged (chi2/dof > 1.10, disagreement with N4 D2 > 13.8, or
# N4's estimated cos i < FIT_COSI_MIN, default 0.3); flagged galaxies use N4.
# A small grid of settings is scored so the choice can be made on the VAL split.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
FN=${FITS_NAME:-fits}
SPLIT=${SPLIT:-test}
FITDIR="$RUNS/$FN"
NET="$RUNS/N4/aux_${SPLIT}.npz"

python merge_fits.py "$FITDIR"/recov/shard_*.npz --out "$FITDIR/pred_recov.npz"
mkdir -p "$FITDIR/hybrid"
for c in 0.0 0.2 0.3 0.4 0.5; do
    python hybrid.py --fit "$FITDIR/pred_recov.npz" --net "$NET" --fit_cosi_min $c \
        --out "$FITDIR/hybrid/cmin_${c}.npz"
done
python score.py "$NET" "$FITDIR/pred_recov.npz" "$FITDIR"/hybrid/cmin_{0.0,0.2,0.3,0.4,0.5}.npz \
    --data "$DATA" --common_rows --out "$RUNS/score_${FN}_hybrid.json" | tee "$RUNS/score_${FN}_hybrid.txt"
