#!/bin/bash
#SBATCH --job-name=kl_canon_pred
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Realistic version of the axis test (10): retrain ONLY the top bin exactly like 09b, but rotate every
# stamp by the axis that the frozen N4 model PREDICTS from the observed stamps and scalars (no truth;
# recomputed on every noisy training stamp, and on the stored stamp at val/test).
# Compares image axis (NB), true axis (10, not observable) and predicted axis on the same cut galaxies.
# Sanity check: gx Fisher efficiency must stay <~ 1 (the true-axis run exceeded it via leaked information).
# Needs 09a/09b and 10 to have run.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ROUTER=${ROUTER:-models/shearnet_E6.pt}
COSI=$RUNS/cosi_$(basename "$ROUTER" .pt)
EDGES=${EDGES:-0,0.45,0.71414,1}      # same as 09b
MARGIN=${MARGIN:-0.05}
BIN=${BIN:-2}
SIMS=${SIMS:-"simsNLL_a simsNLL_b simsNLL_c simsNLL_d"}
SIM_DIRS=(); SIM_COSI=()
for s in $SIMS; do SIM_DIRS+=("$REPO/data/$s"); SIM_COSI+=("$COSI/$s.npz"); done
AXIS=${AXIS:-models/shearnet_N4_nll.pth}
OUT=$RUNS/NB_canon_pred

python train3_binned.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "${SIM_DIRS[@]}" --sim_cosi_files "${SIM_COSI[@]}" \
    --cosi_ckpt "$ROUTER" --cosi_file "$COSI/data.npz" \
    --edges "$EDGES" --bin "$BIN" --margin "$MARGIN" --canon_from "$AXIS" \
    --real_frac 0.2 --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$OUT/bin$BIN"

python canon_test_report.py --pred "$RUNS/NB/pred_test.npz" "$RUNS/NB_canon_true/bin$BIN/pred_test_all.npz" "$OUT/bin$BIN/pred_test_all.npz" \
    --names "NB top bin (image axis)" "NB top bin (TRUE axis, not observable)" "NB top bin (N4-predicted axis)" --data "$DATA" --out "$OUT"
python plot_pred_cosi.py --pred "$RUNS/NB/pred_test.npz" "$RUNS/NB_canon_true/bin$BIN/pred_test_all.npz" "$OUT/bin$BIN/pred_test_all.npz" \
    --names "image axis" "TRUE axis (not observable)" "N4-predicted axis" --out "$OUT/figs"
