#!/bin/bash
#SBATCH --job-name=kl_tf_cal
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Two g+ improvements for the top bin (predicted sin i < 0.7), observed data only:
#  (2) retrain the top bin like 11 (stamps rotated by N4's predicted axis) PLUS an observed
#      Tully-Fisher inclination input, log10(|velocity gradient| x line size) - log10(v_TF);
#  (4) response calibration: fit g_lik = (1+m) g_true + c on the VALIDATION split in cells of
#      (image ellipticity x predicted cos i), apply to TEST -- for both the step-11 model and this one.
# Then: comparison report (paired bootstrap) and likelihood/stacking plots.
# Needs 09a/09b (runs/NB) and 11 (runs/NB_canon_pred).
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
SIMS=${SIMS:-"simsNLL_a simsNLL_b simsNLL_c simsNLL_d"}
SIM_DIRS=(); SIM_COSI=()
for s in $SIMS; do SIM_DIRS+=("$REPO/data/$s"); SIM_COSI+=("$COSI/$s.npz"); done
OUT=$RUNS/NB_tf

# (2) train the top bin with the TF inclination input (skipped if already done)
[ -f "$OUT/bin$BIN/pred_test_all.npz" ] || \
python train3_binned.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "${SIM_DIRS[@]}" --sim_cosi_files "${SIM_COSI[@]}" \
    --cosi_ckpt "$ROUTER" --cosi_file "$COSI/data.npz" \
    --edges "$EDGES" --bin "$BIN" --margin "$MARGIN" --canon_from "$AXIS" --tf_feature \
    --real_frac 0.2 --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$OUT/bin$BIN"

# full val/test files: NB with the top bin swapped for each new model
for split in val test; do
    python replace_bin.py --base "$RUNS/NB/pred_$split.npz" --run "$RUNS/NB_canon_pred/bin$BIN" --split $split \
        --out "$RUNS/NB_canon_pred/pred_$split.npz"
    python replace_bin.py --base "$RUNS/NB/pred_$split.npz" --run "$OUT/bin$BIN" --split $split \
        --out "$OUT/pred_$split.npz"
done

# (4) response calibration: fit on val, apply to test
for D in "$RUNS/NB_canon_pred" "$OUT"; do
    python calibrate_response.py --fit "$D/pred_val.npz" --apply "$D/pred_test.npz" --data "$DATA" \
        --out "$D/pred_test_cal.npz"
done

python canon_test_report.py --data "$DATA" --out "$OUT" \
    --pred "$RUNS/NB_canon_pred/pred_test.npz" "$RUNS/NB_canon_pred/pred_test_cal.npz" "$OUT/pred_test.npz" "$OUT/pred_test_cal.npz" \
    --names "predicted axis (11)" "predicted axis + calibration" "predicted axis + TF input" "predicted axis + TF input + calibration"
python score.py "$RUNS/NB/pred_test.npz" "$RUNS/NB_canon_pred/pred_test.npz" "$RUNS/NB_canon_pred/pred_test_cal.npz" \
    "$OUT/pred_test.npz" "$OUT/pred_test_cal.npz" --data "$DATA" | tee "$OUT/score.txt"
for f in pred_test pred_test_cal; do
    python plot_lik.py --data "$DATA" --n4 "$OUT/$f.npz" --label "NB_tf ${f#pred_test}" --e6 "$RUNS/E6/pred_test.npz" \
        --out "$OUT/figs_likelihood${f#pred_test}"
done
python plot_lik.py --data "$DATA" --n4 "$RUNS/NB_canon_pred/pred_test_cal.npz" --label "NB_canon_pred _cal" \
    --e6 "$RUNS/E6/pred_test.npz" --out "$RUNS/NB_canon_pred/figs_likelihood_cal"
