#!/bin/bash
#SBATCH --job-name=kl_train_nll
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00          # b40x4 max; use b40x4-long (48 h) for more
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Optional: more simulations and a longer NLL training (the N3/N4 recipe at larger scale).
# N3/N4 used 60k sims and overfit them after ~2k steps; E6 used 240k.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

for pair in a:301 b:302 c:303 d:304; do
    tag=${pair%%:*}; seed=${pair##*:}
    [ -f "$REPO/data/simsNLL_$tag/table.parquet" ] || \
        python gen_sims.py --data "$DATA" --out "$REPO/data/simsNLL_$tag" --n 60000 --seed $seed \
            --workers "$SLURM_CPUS_PER_TASK" --psf_table "$PSF"
done

python train3.py --data "$DATA" --init models/shearnet_N4_nll.pth --kin --crop 32 \
    --sims "$REPO"/data/simsNLL_{a,b,c,d} --real_frac 0.2 \
    --epochs 20 --steps_per_epoch 500 --lr 2e-4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$RUNS/N5_240k"
python score.py "$RUNS/N4/aux_test.npz" "$RUNS/N5_240k/pred_test.npz" --data "$DATA" | tee "$RUNS/score_N5.txt"
