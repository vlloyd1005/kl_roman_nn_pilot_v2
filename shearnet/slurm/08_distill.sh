#!/bin/bash
#SBATCH --job-name=kl_distill
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 8 (distillation, part 2): merge the training-split fits, build the hybrid on them (the
# teacher), fine-tune N4 with the extra KL(teacher || student) term, and score on test.
# A control run with the same fine-tuning but distill_w = 0 separates "more training" from
# "learning from the fit".
#   sbatch --export=ALL 08_distill.sh            (DISTILL_W=1 by default)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
FITDIR="$RUNS/fits_train"
SIMS=${SIMS:-$REPO/data/simsNLL_a}
[ -f "$SIMS/table.parquet" ] || python gen_sims.py --data "$DATA" --out "$SIMS" --n 60000 --seed 301 \
    --workers "$SLURM_CPUS_PER_TASK" --psf_table "$PSF"

python merge_fits.py "$FITDIR"/shard_*.npz --out "$FITDIR/pred.npz"
python hybrid.py --fit "$FITDIR/pred.npz" --net "$RUNS/N4/aux_train.npz" --fit_cosi_min "${FIT_COSI_MIN:-0.3}" --net_fallback \
    --out "$FITDIR/hyb_train.npz"

for w in 0 ${DISTILL_W:-1}; do
    python distill.py --data "$DATA" --sims "$SIMS" --init models/shearnet_N4_nll.pth \
        --teacher "$FITDIR/hyb_train.npz" --teacher_split train --distill_w $w \
        --epochs ${EPOCHS:-8} --steps_per_epoch 500 --lr 1e-4 --threads "$SLURM_CPUS_PER_TASK" \
        --out "$RUNS/distill_w$w"
done
python score.py "$RUNS/N4/aux_test.npz" "$RUNS/distill_w0/pred_test.npz" "$RUNS/distill_w${DISTILL_W:-1}/pred_test.npz" \
    --data "$DATA" --common_rows | tee "$RUNS/score_distill.txt"
