#!/bin/bash
#SBATCH --job-name=kl_fit_train
#SBATCH --array=0-49
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 7 (distillation, part 1): fit the TRAINING split with the fast fit settings, to make
# teacher labels for distill.py. 9352 galaxies / 50 tasks ≈ 190 per task.
# --fast ≈ 6x faster than the original settings (benchmark: results_x10/fastfit); ≈ 10-20 s CPU
# per galaxy -> roughly 5-10 min per task on 8 cores. Fits with N4 cos i < FIT_COSI_MIN are
# skipped by the hybrid anyway, so they are not fitted (--skip_cosi_below).
#   sbatch --export=ALL 07_shearfit_train_array.sh
#   then: sbatch --export=ALL 08_distill.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
FITDIR="$RUNS/fits_train"
N_SHARDS=${N_SHARDS:-50}
mkdir -p "$FITDIR"
# N4's auxiliary predictions on the training split (starting values + hybrid switch); made once
if [ ! -f "$RUNS/N4/aux_train.npz" ]; then
    if [ "$SLURM_ARRAY_TASK_ID" = "0" ]; then
        python dump_aux.py --ckpt models/shearnet_N4_nll.pth --data "$DATA" --split train --out "$RUNS/N4/aux_train.npz"
    else
        while [ ! -f "$RUNS/N4/aux_train.npz" ]; do sleep 20; done; sleep 10
    fi
fi
python shearfit.py --data "$DATA" --split train --psf_table "$PSF" --fast \
    --init_pred "$RUNS/N4/aux_train.npz" --skip_cosi_below "${FIT_COSI_MIN:-0.3}" \
    --procs "$SLURM_CPUS_PER_TASK" \
    --shard "$SLURM_ARRAY_TASK_ID" --n_shards "$N_SHARDS" \
    --out "$FITDIR/shard_${SLURM_ARRAY_TASK_ID}.npz"
