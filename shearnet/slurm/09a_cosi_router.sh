#!/bin/bash
#SBATCH --job-name=kl_cosi_router
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 9a (inclination-binned NLL): predict cos i with the MSE model's auxiliary head for every
# real row (stored noisy stamps) and every simulation row (one seeded noise draw). These files
# decide which bin each galaxy is trained on and evaluated in.
#   Submit all three steps at once:
#   j=$(sbatch --parsable 09a_cosi_router.sh)
#   k=$(sbatch --parsable --dependency=afterok:$j 09b_train_nll_binned.sh)
#   sbatch --dependency=afterok:$k 09c_merge_bins.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ROUTER=${ROUTER:-models/shearnet_E6.pt}            # MSE model (git lfs pull if this is a pointer file)
COSI=$RUNS/cosi_$(basename "$ROUTER" .pt)
mkdir -p "$COSI"

python predict_cosi.py --ckpt "$ROUTER" --data "$DATA" --out "$COSI/data.npz" --threads "$SLURM_CPUS_PER_TASK"
for tag in a b c d; do
    [ -f "$REPO/data/simsNLL_$tag/table.parquet" ] || { echo "missing simsNLL_$tag (run 04 first)"; exit 1; }
    python predict_cosi.py --ckpt "$ROUTER" --sims "$REPO/data/simsNLL_$tag" --out "$COSI/simsNLL_$tag.npz" \
        --threads "$SLURM_CPUS_PER_TASK"
done
