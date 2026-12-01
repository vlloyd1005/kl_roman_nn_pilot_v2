# Edit these once for your cluster; every script in this folder sources this file.
# Paths are relative to the repo root unless absolute.

export REPO=$HOME/kl_roman_nn_pilot_v2              # where you cloned this branch
export DATA=$REPO/data/v3x10                         # prep_data.py output (≈1 GB)
export RUNS=$REPO/runs                               # predictions, fits, scores
export PSF=$REPO/shearnet/models/psf_os5.npz
export PARQUET=$REPO/kl_roman_nn_v3_lsnr10x/kl_roman_nn_v3_lsnr10x.parquet
export CONDA_ENV=klpipe

# Partition / node settings live in the #SBATCH headers of each script (b40x4 by default).

activate_env() {
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per fit worker
    cd "$REPO/shearnet"
}
