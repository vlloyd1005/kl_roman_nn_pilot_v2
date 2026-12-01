# Edit these once for your cluster; every script in this folder sources this file.
# Paths are relative to the repo root unless absolute.

export REPO=/lustre/nvwulf/projects/MirandaGroup-nvwulf/victoria/kl_roman_nn_pilot_v2              # where you cloned this branch
export DATA=$REPO/data/v3x10                         # prep_data.py output (≈1 GB)
export RUNS=$REPO/runs                               # predictions, fits, scores
export PSF=$REPO/shearnet/models/psf_os5.npz
export PARQUET=$REPO/kl_roman_nn_v3_lsnr10x/kl_roman_nn_v3_lsnr10x.parquet
export CONDA_ENV=vic_kl
export CONDA_BASE=/lustre/nvwulf/projects/MirandaGroup-nvwulf/victoria/miniforge
# SLURM settings used by the sbatch scripts (edit or override on the sbatch command line)
export SBATCH_PARTITION=${SBATCH_PARTITION:-b40x4}        # e.g. "short"; empty = cluster default
# export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-}

activate_env() {
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per fit worker
    cd "$REPO/shearnet"
}
