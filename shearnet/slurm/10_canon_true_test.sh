#!/bin/bash
#SBATCH --job-name=kl_canon_true
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Diagnostic: is the measured photometric axis what limits g+?
# Retrains ONLY the top bin (predicted sin i < 0.7) exactly like 09b, except that every stamp is
# rotated by the TRUE intrinsic axis instead of the measured one (train and test; not usable on real
# data). Then compares it with the normal NB top-bin model on the same cut galaxies.
# Needs 09a/09b to have run (router files, sims, runs/NB).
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
OUT=$RUNS/NB_canon_true

python train3_binned.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "${SIM_DIRS[@]}" --sim_cosi_files "${SIM_COSI[@]}" \
    --cosi_ckpt "$ROUTER" --cosi_file "$COSI/data.npz" \
    --edges "$EDGES" --bin "$BIN" --margin "$MARGIN" --canon_true \
    --real_frac 0.2 --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$OUT/bin$BIN"

python canon_test_report.py --pred "$RUNS/NB/pred_test.npz" "$OUT/bin$BIN/pred_test_all.npz" \
    --names "NB top bin (measured axis)" "NB top bin (TRUE axis)" --data "$DATA" --out "$OUT"
python plot_pred_cosi.py --pred "$RUNS/NB/pred_test.npz" "$OUT/bin$BIN/pred_test_all.npz" \
    --names "measured axis" "TRUE axis" --out "$OUT/figs"
