#!/bin/bash
#SBATCH --job-name=kl_prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=b40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# Step 1: parquet -> arrays, then predictions + scores for the existing models (E6 MSE, N4 NLL).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"   # submit from shearnet/slurm
activate_env
mkdir -p "$RUNS"

[ -f "$DATA/noisy.npy" ] || python prep_data.py --parquet "$PARQUET" --outdir "$DATA"

# E6 (MSE baseline, train2 format)
python predict_split.py --ckpt models/shearnet_E6.pt --data "$DATA" --out "$RUNS/E6" --threads 4
# N4 (2x2 NLL); dump_aux also writes the auxiliary predictions used to start shearfit
python dump_aux.py --ckpt models/shearnet_N4_nll.pth --data "$DATA" --split test --out "$RUNS/N4/aux_test.npz"
python dump_aux.py --ckpt models/shearnet_N4_nll.pth --data "$DATA" --split val  --out "$RUNS/N4/aux_val.npz"

python score.py "$RUNS/E6/pred_test.npz" "$RUNS/N4/aux_test.npz" --data "$DATA" \
    --out "$RUNS/score_baseline.json" | tee "$RUNS/score_baseline.txt"
