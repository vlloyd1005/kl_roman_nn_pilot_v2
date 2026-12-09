#!/bin/bash
#SBATCH --job-name=kl_cosi_router
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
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

[ -f "$COSI/data.npz" ] || python predict_cosi.py --ckpt "$ROUTER" --data "$DATA" --out "$COSI/data.npz" \
    --threads "$SLURM_CPUS_PER_TASK"
# Simulation sets to train on (directories under $REPO/data). The simsNLL_* sets are generated
# here if missing (same seeds as step 04); any other name must already exist.
SIMS=${SIMS:-"simsNLL_a simsNLL_b simsNLL_c simsNLL_d"}
declare -A SEED=([simsNLL_a]=301 [simsNLL_b]=302 [simsNLL_c]=303 [simsNLL_d]=304)
for s in $SIMS; do
    d="$REPO/data/$s"
    if [ ! -f "$d/table.parquet" ]; then
        [ -n "${SEED[$s]:-}" ] || { echo "missing $d and no seed to generate it"; exit 1; }
        echo "generating $d (60k sims, seed ${SEED[$s]})"
        python gen_sims.py --data "$DATA" --out "$d" --n 60000 --seed "${SEED[$s]}" \
            --workers "$SLURM_CPUS_PER_TASK" --psf_table "$PSF"
    fi
    [ -f "$COSI/$s.npz" ] || python predict_cosi.py --ckpt "$ROUTER" --sims "$d" --out "$COSI/$s.npz" \
        --threads "$SLURM_CPUS_PER_TASK"
done
