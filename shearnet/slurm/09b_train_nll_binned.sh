#!/bin/bash
#SBATCH --job-name=kl_nll_binned
#SBATCH --array=0-2                # one task per cos i bin; match the number of bins in EDGES
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 9b: train the 2x2 NLL model (N4 recipe, warm-started from N4) on one bin of the MSE
# model's predicted cos i. Default bins: 0-0.45, 0.45-0.714, 0.714-1 (the last is the reporting
# cut, predicted sin i < 0.7). Training rows are taken with a +-MARGIN in cos i.
# Oracle comparison (bins on TRUE cos i): sbatch --export=ALL,ROUTE=true,TAG=NB_true 09b_train_nll_binned.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ROUTER=${ROUTER:-models/shearnet_E6.pt}
COSI=$RUNS/cosi_$(basename "$ROUTER" .pt)
EDGES=${EDGES:-0,0.45,0.71414,1}
MARGIN=${MARGIN:-0.05}
ROUTE=${ROUTE:-pred}
TAG=${TAG:-NB}
BIN=$SLURM_ARRAY_TASK_ID
SIMS=${SIMS:-"simsNLL_a simsNLL_b simsNLL_c simsNLL_d"}   # must match 09a
SIM_DIRS=(); SIM_COSI=()
for s in $SIMS; do SIM_DIRS+=("$REPO/data/$s"); SIM_COSI+=("$COSI/$s.npz"); done

python train3_binned.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "${SIM_DIRS[@]}" --sim_cosi_files "${SIM_COSI[@]}" \
    --cosi_ckpt "$ROUTER" --cosi_file "$COSI/data.npz" \
    --edges "$EDGES" --bin "$BIN" --margin "$MARGIN" --route "$ROUTE" \
    --real_frac 0.2 --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$RUNS/$TAG/bin$BIN"
