#!/bin/bash
#SBATCH --job-name=kl_ensemble
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Deep ensemble of top-bin models: average the members' posteriors galaxy by galaxy (mean of the means;
# mean covariance + spread of the means), on val and test, then calibrate (g+ and gx, stack-of-4),
# deploy with N4's predicted angle, and compare with the single model. No training.
# MEMBERS: run directories from 14 (each has pred_val.npz, pred_test.npz), e.g. the three seeds:
#   sbatch --export=ALL,MEMBERS="NB_stack_w1.0 NB_stack_w1.0_s1 NB_stack_w1.0_s2" 15_ensemble.sh
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
MEMBERS=${MEMBERS:-"NB_stack_w1.0 NB_stack_w1.0_s1 NB_stack_w1.0_s2"}
TAG=${TAG:-NB_stack_ens}
OUT=$RUNS/$TAG
mkdir -p "$OUT"

for split in val test; do
    FILES=(); for m in $MEMBERS; do FILES+=("$RUNS/$m/pred_$split.npz"); done
    python ensemble_preds.py --pred "${FILES[@]}" --out "$OUT/pred_$split.npz"
done
python calibrate_response.py --fit "$OUT/pred_val.npz" --apply "$OUT/pred_test.npz" --data "$DATA" --stack 4 \
    --comp both --no_inflate --out "$OUT/pred_test_cal_both.npz"
[ -f "$RUNS/N4/aux_test.npz" ] && python deploy_frame.py apply --pred "$OUT/pred_test_cal_both.npz" --kind aux \
    --theta_from "$RUNS/N4/aux_test.npz" --model results_x10/deploy/theta_N4_val.json --data "$DATA" \
    --out "$OUT/pred_test_cal_both_own_theta.npz"

FIRST=$(echo $MEMBERS | cut -d' ' -f1)
python canon_test_report.py --data "$DATA" --out "$OUT" \
    --pred "$RUNS/$FIRST/pred_test.npz" "$OUT/pred_test.npz" "$RUNS/$FIRST/pred_test_cal_both.npz" "$OUT/pred_test_cal_both.npz" \
    --names "single model ($FIRST)" "ensemble ($MEMBERS)" "single model, calibrated" "ensemble, calibrated"
python score.py "$RUNS/NB/pred_test.npz" "$RUNS/$FIRST/pred_test.npz" "$OUT/pred_test.npz" \
    "$RUNS/$FIRST/pred_test_cal_both.npz" "$OUT/pred_test_cal_both.npz" --data "$DATA" | tee "$OUT/score.txt"
DEP=(); [ -f "$OUT/pred_test_cal_both_own_theta.npz" ] && DEP=(--n4_deployed "$OUT/pred_test_cal_both_own_theta.npz")
python plot_lik.py --data "$DATA" --n4 "$OUT/pred_test_cal_both.npz" "${DEP[@]}" --label "ensemble cal both" \
    --e6 "$RUNS/E6/pred_test.npz" --out "$OUT/figs_cal_both"
grep -h "sin i < 0.7 *N=  [14] " "$OUT"/figs_cal_both/stacking_bias_vs_N*.txt | grep -v E6 | tee "$OUT/stack_summary.txt"
