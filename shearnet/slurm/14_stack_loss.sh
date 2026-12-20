#!/bin/bash
#SBATCH --job-name=kl_stack_loss
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Stacked-likelihood loss for the top bin (predicted sin i < 0.7): retrain exactly like 11 (stamps rotated
# by N4's predicted axis) with an extra loss term, the NLL of 4-galaxy likelihood stacks (nearest true shear
# within each batch), so a g+ bias shared within stacks is penalised. Then calibration v2 + stack-of-4
# (as 13) and a comparison with the step-11 model, before and after calibration.
# Needs 09a/09b, 11, 12 (runs/NB_canon_pred/pred_{val,test}.npz) and 13 (runs/NB_cal_v2).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ROUTER=${ROUTER:-models/shearnet_E6.pt}
COSI=$RUNS/cosi_$(basename "$ROUTER" .pt)
EDGES=${EDGES:-0,0.45,0.71414,1}
MARGIN=${MARGIN:-0.05}
BIN=${BIN:-2}
AXIS=${AXIS:-models/shearnet_N4_nll.pth}
W=${W:-1.0}                         # weight of the stacked loss (try 0.3 / 3 if 1 is inconclusive)
SEED=${SEED:-0}                     # training seed (batch order, noise draws); for ensembles
SIMS=${SIMS:-"simsNLL_a simsNLL_b simsNLL_c simsNLL_d"}
SIM_DIRS=(); SIM_COSI=()
for s in $SIMS; do SIM_DIRS+=("$REPO/data/$s"); SIM_COSI+=("$COSI/$s.npz"); done
OUT=$RUNS/NB_stack_w$W$([ "$SEED" = 0 ] || echo "_s$SEED")

[ -f "$OUT/bin$BIN/pred_test_all.npz" ] || \
python train3_binned.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "${SIM_DIRS[@]}" --sim_cosi_files "${SIM_COSI[@]}" \
    --cosi_ckpt "$ROUTER" --cosi_file "$COSI/data.npz" \
    --edges "$EDGES" --bin "$BIN" --margin "$MARGIN" --canon_from "$AXIS" \
    --stack_loss_w "$W" --stack_n 4 --seed "$SEED" \
    --real_frac 0.2 --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$OUT/bin$BIN"

for split in val test; do
    python replace_bin.py --base "$RUNS/NB/pred_$split.npz" --run "$OUT/bin$BIN" --split $split \
        --out "$OUT/pred_$split.npz"
done
python calibrate_response.py --fit "$OUT/pred_val.npz" --apply "$OUT/pred_test.npz" --data "$DATA" --stack 4 \
    --out "$OUT/pred_test_cal_axis_stack4.npz"
# final calibration: g+ and gx, no error-bar widening
python calibrate_response.py --fit "$OUT/pred_val.npz" --apply "$OUT/pred_test.npz" --data "$DATA" --stack 4 \
    --comp both --no_inflate --out "$OUT/pred_test_cal_both.npz"
# realistic sky frame: rotate with N4's predicted angle, propagate its error
[ -f "$RUNS/N4/aux_test.npz" ] && python deploy_frame.py apply --pred "$OUT/pred_test_cal_both.npz" --kind aux \
    --theta_from "$RUNS/N4/aux_test.npz" --model results_x10/deploy/theta_N4_val.json --data "$DATA" \
    --out "$OUT/pred_test_cal_both_own_theta.npz"

python canon_test_report.py --data "$DATA" --out "$OUT" \
    --pred "$RUNS/NB_canon_pred/pred_test.npz" "$OUT/pred_test.npz" \
           "$RUNS/NB_cal_v2/pred_test_cal_axis_stack4.npz" "$OUT/pred_test_cal_axis_stack4.npz" \
    --names "predicted axis (11)" "predicted axis + stacked loss" \
            "predicted axis, calibrated (13)" "predicted axis + stacked loss, calibrated"
python score.py "$RUNS/NB/pred_test.npz" "$RUNS/NB_canon_pred/pred_test.npz" "$OUT/pred_test.npz" \
    "$RUNS/NB_cal_v2/pred_test_cal_axis_stack4.npz" "$OUT/pred_test_cal_axis_stack4.npz" --data "$DATA" | tee "$OUT/score.txt"
for f in pred_test pred_test_cal_axis_stack4; do
    python plot_lik.py --data "$DATA" --n4 "$OUT/$f.npz" --label "stack loss ${f#pred_test}" \
        --e6 "$RUNS/E6/pred_test.npz" --out "$OUT/figs${f#pred_test}"
done
DEP=(); [ -f "$OUT/pred_test_cal_both_own_theta.npz" ] && DEP=(--n4_deployed "$OUT/pred_test_cal_both_own_theta.npz")
python plot_lik.py --data "$DATA" --n4 "$OUT/pred_test_cal_both.npz" "${DEP[@]}" --label "stack loss cal both" \
    --e6 "$RUNS/E6/pred_test.npz" --out "$OUT/figs_cal_both"
grep -h "sin i < 0.7 *N=  [14] " "$OUT"/figs*/stacking_bias_vs_N*.txt | grep -v E6 | tee "$OUT/stack_summary.txt"
