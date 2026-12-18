#!/bin/bash
#SBATCH --job-name=kl_cal_v2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Calibration v2 for the predicted-axis top-bin model (no retraining): cells in image ellipticity x
# axis disagreement |PA_image - PA_N4| (both observed), fitted on VALIDATION, applied to TEST;
# once per galaxy, and once with an extra global factor that makes 4-galaxy stacks unbiased.
# Needs 12 (it wrote runs/NB_canon_pred/pred_{val,test}.npz).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
D=$RUNS/NB_canon_pred
OUT=$RUNS/NB_cal_v2
mkdir -p "$OUT"

python calibrate_response.py --fit "$D/pred_val.npz" --apply "$D/pred_test.npz" --data "$DATA" \
    --out "$OUT/pred_test_cal_axis.npz"
python calibrate_response.py --fit "$D/pred_val.npz" --apply "$D/pred_test.npz" --data "$DATA" --stack 4 \
    --out "$OUT/pred_test_cal_axis_stack4.npz"

python canon_test_report.py --data "$DATA" --out "$OUT" \
    --pred "$D/pred_test.npz" "$D/pred_test_cal.npz" "$OUT/pred_test_cal_axis.npz" "$OUT/pred_test_cal_axis_stack4.npz" \
    --names "predicted axis, uncalibrated" "calibration v1 (e x cos i)" "calibration v2 (e x axis disagreement)" \
            "calibration v2 + stack-4 factor"
python score.py "$RUNS/NB/pred_test.npz" "$D/pred_test.npz" "$D/pred_test_cal.npz" \
    "$OUT/pred_test_cal_axis.npz" "$OUT/pred_test_cal_axis_stack4.npz" --data "$DATA" | tee "$OUT/score.txt"
for f in pred_test_cal_axis pred_test_cal_axis_stack4; do
    python plot_lik.py --data "$DATA" --n4 "$OUT/$f.npz" --label "${f#pred_test_}" --e6 "$RUNS/E6/pred_test.npz" \
        --out "$OUT/figs_${f#pred_test_}"
done
# the numbers to read: g+ m at N=4 in figs_*/stacking_bias_vs_N.txt (sin i < 0.7 rows)
grep -h "sin i < 0.7 *N=  4" "$OUT"/figs_*/stacking_bias_vs_N.txt | tee "$OUT/stack4_summary.txt"
