# shearnet: simulation-trained shear regression for the Roman KL mocks (v3, line SNR x10)

Predicts the galaxy-frame shear `truth.g_plus`, `truth.g_cross` **and a calibrated
per-galaxy uncertainty** from the six Roman stamps (F129, F158, 4 grism rolls) of
`kl_roman_nn_v3_lsnr10x`.

The design differs from the earlier `train_kl_grism*.py` runs in one main way:
**most of the training data are simulations from a forward model that was rebuilt
to reproduce the mock renderer** (validated pixel by pixel against the noiseless
stamps). The real training rows are mixed in at 15-20% of each batch.

## Results (held-out test set: 2,073 rows of galaxies never seen in training or simulations)

![summary](figs/summary_test.png)

| | r(g+) | r(g×) | sigma_eff g+ | sigma_eff g× |
|---|---|---|---|---|
| previous best, `run04/imgfit_f0_v2` (its own 1,320-row test split) | 0.372 | 0.491 | ~0.145 | ~0.10 |
| shearnet, real data only (E1) | 0.19 | ~0 | | |
| shearnet, 60k sims from an imperfect forward model (E3) | 0.385 | 0.510 | 0.116 | 0.060 |
| shearnet, 120k sims from the validated forward model (E5) | 0.416 | 0.580 | 0.098 | 0.046 |
| **shearnet ensemble E5 + E6 (E6: 240k sims), released** | **0.420** | **0.590** | **0.097** | **0.044** |

`sigma_eff` is the effective per-galaxy shear noise of the de-shrunk,
inverse-variance-weighted, validation-calibrated estimator, computed from the
actual test residuals: N galaxies measure the mean shear to
`sigma_eff / sqrt(N)`. For comparison, conventional shape-noise weak lensing has
about 0.26 per component. The earlier models' values are estimated from their r
(no per-galaxy uncertainty was available). For a fixed shear S/N, this model
needs about 2.2x (g+) and 5.2x (g×) fewer galaxies than the previous best.

After calibration on the validation galaxies, the test biases are consistent with zero:
m(g+) = +0.014 ± 0.036, m(g×) = +0.025 ± 0.016, and |c| < 0.002 (released
ensemble). The predicted per-galaxy sigma is calibrated (pull standard deviation 0.91-1.04).

By inclination (test, r):

| cos i | g+ | g× | oracle g+ ceiling |
|---|---|---|---|
| 0.05-0.3 (edge-on) | 0.33 | 0.31 | 0.34 |
| 0.3-0.6 | 0.29 | 0.63 | 0.45 |
| 0.6-0.95 (face-on) | 0.66 | 0.79 | 0.85 |

**What to expect.** g+ is close to its physical limit for edge-on disks. Overall
it reaches about 75% of the perfect-data ceiling (0.42 vs 0.56). The headroom
left is mostly in g× for inclined disks and in g+ for face-on disks. Further
gains from more simulations are flattening: going from 120k to 240k sims improved
validation MSE by only 0.4%. A larger network trained on a GPU, or a likelihood
fit with `forward.py` as a benchmark, are the remaining options. Per-galaxy R^2 cannot approach 1 for g+ on this data set.
Judge the model by sigma_eff and the calibration (m, c), not by R^2.

Experiment log (all evaluated on the same validation/test galaxies):

* E1: canonical CNN on real rows only. Memorises the 3,014 galaxies;
  r(g+) peaks at 0.19, g× is never learned.
* E2: + 60k sims (old forward model), no kinematic inputs. g+ improves, g× still ~0.
* E3: + kinematic channels/statistics. g× learned (0.51 test). On held-out
  sims r(g×) = 0.60 vs 0.49 on real, which revealed a sim-to-real gap.
* Fixing the forward model (velocity field centred on the stamp origin; wider
  continuum) cut the grism chi^2 by 17x. The gap closed: E4 gives held-out sims
  0.373/0.522 and real 0.373/0.544.
* E4 (60k corrected sims) gives test 0.405 / 0.556. E5 (120k corrected sims, 20% real)
  gives test 0.416 / 0.580. An E4+E5 ensemble is equal on test (0.418 / 0.578) but
  inherits a small g+ additive bias from E4, so it was not used.
* E6: E5 fine-tuned on 240k corrected sims (A+B+C+D), validation MSE 0.777 vs 0.780.
  The E5 + E6 ensemble was best on validation (r 0.381 / 0.564) and is the released
  model: test 0.420 / 0.590, sigma_eff 0.097 / 0.044.


## Why the earlier models stalled (diagnosis)

1. **g+ has a hard physical ceiling.** For a thin disk, a shear along the major
   axis is exactly degenerate with inclination in both the image shape and the
   velocity-field shape. Only the Tully-Fisher prior on v_circ (0.049 dex
   scatter) and the disk thickness break it. With *perfect, noiseless*
   observables (`oracle_ceiling.py`) the best possible correlation is
   r(g+) = 0.56 overall: 0.85 for cos i > 0.6, 0.45 for 0.3-0.6, and 0.34 for
   edge-on. No network can beat this on the v3 data.
   g_x has no such degeneracy (oracle r = 1.0). It is limited by noise and resolution.
2. **Data volume, not architecture, limited the networks.** The 13,481 rows hold
   only 3,014 distinct galaxies. A CNN trained on the real rows memorises them
   (train MSE 0.60 vs val 1.07 after 30 epochs, even with fresh noise every
   epoch) and never learns g_x. The hand-built kinematic preprocessing in
   `train_kl_grism_v3.py` was compensating for this.
3. **The fix is unlimited simulated galaxies.** `forward.py` re-implements the
   mock renderer. Each simulation reuses the physical parameters of a training
   galaxy but redraws orientation, shear, centroids, rotation speed (around the
   TF prior) and noise. So the network sees each galaxy in many configurations
   and cannot memorise the shear.

## Forward model (`forward.py`), validated against the noiseless stamps

Reverse-engineered conventions, each confirmed by chi^2 against `img.*_clean`
(chi^2 per stamp summed over 32x32 pixels with the stored variance; pure noise gives about 1024):

| component | convention | chi^2 per stamp |
|---|---|---|
| imaging | GalSim `InclinedExponential` (sech^2 thickness h/r), rotated by theta_int, sheared by (g1, g2), shifted, Roman WFI PSF SCA 10 (pupil_bin 4, band effective wavelength) | 0.1-15 |
| grism geometry | stamp j = sky rotated by **-roll_j**; dispersion +x, 1.1 nm/px, centred on Halpha (vacuum 656.461 nm) at z | |
| kinematics | thin disk, v_los = v0 + vcirc (2/pi) arctan(R/r_v) sin i cos(phi), velocity field **centred on the stamp origin** (not the Halpha centroid; this was the largest mismatch) | |
| line | Gaussian line profile (truth.Halpha.dispersion), amplitude x0.93 | |
| continuum | flat f_lambda over +-20 px (+-22 nm) of the line, amplitude x0.95 | |
| grism, 200 random rows | per stamp: median 4.8, mean 14.6, 95th percentile 59 (about 1.4% of the noise variance on average) | |

`validate_forward.py` and `forward_validation_figure.py` reproduce these checks.

![forward model validation](figs/forward_validation.png)

## Model (`train2.py`, `canon.py`, `kinfeat.py`)

* **Canonical frame**: the photometric position angle is measured from windowed
  moments of the imaging, and every stamp is rotated so the major axis lies
  along +x (grism stamp j by -(PA - roll_j)). The dispersion direction in that
  frame is passed as a scalar input.
* **Inputs (12 channels)**: canonical F129/F158, canonical continuum-subtracted
  grism (4), raw grism (4), and two **opposite-roll difference maps**
  (roll 0 - roll 177, roll 10 - roll 167). In these the continuum cancels and the
  rotation dipole survives.
* **Scalars**: z, Tully-Fisher prior mean, observed mass/line flux/band fluxes
  (observable catalogue values only, never truths), plus 10 moment-based
  kinematic statistics (`kinfeat.py`): the velocity-gradient vector solved from
  how each roll's second moments shear along its dispersion direction, and its
  angle to the photometric axis.
* **Network**: ResNet (6 blocks, 32-64-128 channels) with 3x3 spatial pooling,
  then an MLP. Outputs are the mean (g+, gx), log sigma, and 7 auxiliary truths
  (cos i, spin-2 PA, v sin i, sky g1/g2, h/r).
* **Loss**: MSE on the mean; Gaussian NLL for sigma on a detached mean (the
  uncertainty head cannot bias the estimate); auxiliary smooth-L1 with weight 0.3.
* **Every example gets fresh noise** each time it is drawn:
  `clean + sqrt(sigma_bkg^2 + clean/gain) * N(0,1)`.
* Validation and test use the provided noisy stamps of galaxies (split by
  `pop.id`) that appear in no training set and whose parameters are never used
  to make training simulations.

## Using the outputs in a shear pipeline

The network returns the **posterior mean** under the training prior (uniform
|g| < 0.1). It is shrunk toward 0 where the data are weak, which is why the
raw response (1+m) is 0.2-0.3. Do not average raw predictions as a shear
estimate. Use either:

* **De-shrunk per-galaxy estimate** (the one to use for an ensemble shear):
  `R = 1 - sigma^2 / sigma_prior^2` with `sigma_prior^2 = 0.1^2/3`;
  `g_hat = pred / R` with variance `sigma^2 / R`. Weight by `R / sigma^2`.
  On the test set its weighted response is about 0.9 (one global factor,
  calibrate on validation or simulations) and its pulls have std about 1.0.
* or the raw posterior mean plus a global response measured on simulations.

The per-galaxy sigma is calibrated (pull std 1.0-1.07 on test). Most of the
information comes from galaxies with cos i > 0.6, so weighting matters.

## Files

| file | purpose |
|---|---|
| `prep_data.py` | parquet -> `noisy/clean/var.npy` + scalar table |
| `oracle_ceiling.py` | information ceiling from perfect noiseless observables |
| `forward.py`, `validate_forward.py`, `make_psf_table.py` | forward model, chi^2 validation, PSF kernel table |
| `gen_sims.py` | simulated training sets (`--split train` only for training) |
| `canon.py`, `kinfeat.py` | canonicalisation, kinematic channels and statistics |
| `train2.py` | training (sims + real, fresh noise, EMA, sigma head) |
| `evaluate.py`, `eval_sims.py` | pipeline metrics and plots; sim-domain evaluation |
| `predict_split.py`, `calibrate.py` | val/test predictions; validation calibration of the de-shrunk estimator |
| `summary_figure.py`, `forward_validation_figure.py` | figures in this README |
| `predict.py` | inference / ensembling for new data -> CSV of g+, gx, sigma |
| `common.py`, `train.py` | shared utilities; `train.py` = first plain-CNN baseline |

## Released model

The released model is the ensemble of `models/shearnet_E5.pt` and
`models/shearnet_E6.pt` (self-contained checkpoints: weights, input
normalisation, roll angles, noise levels). `models/shearnet_ensemble_calibration.json`
holds its validation calibration (`shearnet_E5_calibration.json` is for E5 alone), and `models/psf_os5.npz` holds the precomputed
Roman PSF kernels used by the simulator.

```bash
python predict.py --ckpt models/shearnet_E5.pt models/shearnet_E6.pt \
    --calib models/shearnet_ensemble_calibration.json \
    --parquet new_galaxies.parquet --out shear_pred.csv
```

Columns `g_plus`, `g_cross`, `sigma_*` are the posterior mean and posterior
sigma. `ghat_*`, `sigma_ghat_*` are the de-shrunk, calibrated per-galaxy
estimates. Always combine them with weights `1/sigma_ghat^2`: uninformative
galaxies get huge `sigma_ghat` and negligible weight. The model was trained for
the v3 x10 grism depth, shear |g| < 0.1 and the v3 selection. Other depths or
priors need new simulations (`gen_sims.py`) and retraining.

## Reproduce

```bash
python prep_data.py --parquet kl_roman_nn_v3_lsnr10x.parquet --outdir DATA
python make_psf_table.py DATA/../psf_os5.npz
python gen_sims.py --data DATA --out SIMS_A --n 60000 --seed 11      # about 35 min on 4 CPU cores
python gen_sims.py --data DATA --out SIMS_B --n 60000 --seed 12
# what produced E5: E3 (old sims, 30 ep) -> E4 (SIMS_A, 20 ep, best at ep 5) -> E5 (A+B, 16 ep).
# From scratch, a single run on A+B is the simplest equivalent:
python train2.py --data DATA --sims SIMS_A SIMS_B --real_frac 0.2 --kin --epochs 40 --steps_per_epoch 500 --out RUN
python predict_split.py --ckpt RUN/model.pt --out RUN && python calibrate.py RUN && python evaluate.py RUN
python predict.py --ckpt RUN/model.pt --parquet new.parquet --out pred.csv
```

Several scripts default to the paths used in development (`/home/user/data/...`);
pass `--data`, `--psf_table` etc. explicitly. Training on 4 CPU cores takes
about 100 s per 500-step epoch; a GPU will be much faster.

Dependencies: numpy, pandas, pyarrow, torch (CPU is fine), galsim (Roman PSF),
scipy, scikit-learn, lightgbm, matplotlib.

---

## v3 / x10: sky-shear scoring, 2x2 NLL head, fit refinement (branch `shearnet-nll-scoring`)

Everything below is for the v3 **x10** set (`kl_roman_nn_v3_lsnr10x`), test split = `group_split(seed=0)` (2,073 rows).

### The yardstick: `score.py`
Every model is judged on the same numbers, overall and in cos i bins [0.05,0.3) [0.3,0.6) [0.6,0.95]:

* **sky sigma_eff** (headline): each galaxy's posterior (mean, 2x2 covariance) is turned into a likelihood
  for its own shear by removing the training prior (`Lambda = Sigma_post^-1 - Sigma_prior^-1`, per galaxy:
  no global de-shrink), rotated to the sky with theta_int, combined with inverse-covariance weights,
  calibrated by GLS (m1, m2, c1, c2), and reported as the per-galaxy-equivalent noise of the weighted mean
  (`sig_sky_eff`), with the prediction from the covariances alone (`sig_sky_pred`) and bootstrap 16-84%;
* per component (galaxy frame): m, c, sigma_eff, inverse-variance-weighted sigma_eff;
* calibration: pull std and robust std per component, pull std by predicted-sigma quintile,
  mean chi2 of the 2-D residual (target 2), 68/95% ellipse coverage;
* with several files: a **paired bootstrap** of the sky sigma_eff change vs the first file.

```
python score.py runs/E6/pred_test.npz runs/N4/aux_test.npz --data data/v3x10
python score.py runs/N4/aux_test.npz runs/fits/pred_test.npz --data data/v3x10 --common_rows
```
Input npz: `idx, pred (N,2), true (N,2)` and `cov (N,2,2)` (or `sigma (N,2)`); optional `prior_var`
(variance of the prior the posterior was formed under; default that of U(-0.1, 0.1)).

### Results (test, n = 2073) -- `results_x10/score_test.txt`

| model | sky sigma_eff [16-84%] | paired vs E6 | m1 / m2 | sky sigma: cos i < 0.3 / 0.3-0.6 / > 0.6 | chi2 (2), cover 68/95 |
|---|---|---|---|---|---|
| E6 (MSE, released) | 0.0547 [0.053, 0.057] | -- | +0.016 / -0.019 | 0.159 / 0.064 / 0.035 | 2.06, 0.64/0.97 |
| E5+E6 ensemble | 0.0554 | +1.5% | +0.019 / -0.012 | 0.158 / 0.069 / 0.036 | 2.04 |
| N3: 2x2 NLL, warm start E6, +60k new sims | 0.0542 | -0.9% [-2.9, +1.7] | -0.009 / -0.041 | 0.148 / 0.063 / 0.035 | 2.05, 0.64/0.97 |
| **N4: N3 + full 32 px stamps** | **0.0538** | -1.8% [-3.8, +0.5] | -0.008 / -0.039 | 0.148 / 0.066 / 0.035 | 2.07, 0.64/0.97 |

All models share a sky c1 of about +0.004 (~4 sigma): check with a constant-shear simulation set.
Fine-tuning on the 9.4k real training rows alone overfits from the first epoch (full network or heads only);
the NLL models need simulations (N3/N4: 60k new sims, 20% real rows per batch).

### New files
* `score.py` -- the yardstick above.
* `train3.py` -- ShearNet2 body with a Cholesky head: Sigma = L L^T over (g+, gx), loss = Gaussian NLL
  (mean not detached) + aux. `--init` warm-starts from a train2 (MSE) checkpoint (the old logsig head seeds
  the Cholesky diagonal) or a train3 checkpoint; `--train_only head,mu,chol` freezes the rest.
  Writes `pred_{val,test}.npz` with `cov`.
* `dump_aux.py` -- a train3 checkpoint's mean, covariance and auxiliary predictions (cos i, theta, v sin i, h/r);
  its output is both a `score.py` input and the starting point for `shearfit.py`.
* `shearfit.py` -- maximum-posterior fit of each galaxy with `forward.py` (all 22 parameters, catalogue priors,
  weak N(0, 0.1) shear prior, starts at theta and theta+pi), Gauss-Newton covariance, `--shard/--n_shards`
  for job arrays. Checked: chi2/pix at the truth 0.99-1.04 on real stamps; conventions match the table.
  Cost ~5 CPU-min per galaxy.
* `merge_fits.py` -- merges shard outputs into one `score.py` input.
* `models/shearnet_N3_nll.pth`, `models/shearnet_N4_nll.pth` -- the NLL checkpoints (train3 format; ordinary git
  files, not LFS, ~5 MB each; load with `torch.load` like the .pt files).
* `slurm/` -- job scripts for the steps below; `../klfisher/` -- the numpy Fisher-bound tools.

### Running on a cluster
1. `git clone -b shearnet-nll-scoring https://github.com/vlloyd1005/kl_roman_nn_pilot_v2 && cd kl_roman_nn_pilot_v2`
2. `git lfs pull --include="kl_roman_nn_v3_lsnr10x/kl_roman_nn_v3_lsnr10x.parquet,shearnet/models/*"`
3. Environment (once): `conda activate klpipe && pip install torch pyarrow galsim pandas scipy matplotlib`
   (skip what is already installed; `python -c "import torch, galsim, pyarrow"` must work).
4. `cd shearnet/slurm && mkdir -p logs`, edit `config.sh` (REPO, CONDA_ENV, partition/account).
5. `sbatch 01_prep_and_baseline.sh` -- arrays + E6/N4 predictions + baseline scores (~20-40 min).
6. Quick fit check (200 random test galaxies, 10 tasks):
   `jid=$(sbatch --parsable --array=0-9 --export=ALL,FITS_NAME=fits_sub200,SUBSET=200,N_SHARDS=10 02_shearfit_array.sh)`
   `sbatch --dependency=afterok:$jid --export=ALL,FITS_NAME=fits_sub200 03_merge_and_score.sh`
   Full test split (50 shards): `--export=ALL,FITS_NAME=fits_full` and no `SUBSET`/`N_SHARDS`/`--array`.
   Validation split (for calibrating the fit's errors): `--export=ALL,FITS_NAME=fits_val,SPLIT=val`.
   Re-run one shard of a 50-shard run: `--array=3` (N_SHARDS stays 50).
   03 scores whatever shards exist, so it can also be run early (unfinished shards are left out).
   All scripts request `--partition=b40x4` (edit the #SBATCH headers for another cluster).
7. Read `runs/score_<FITS_NAME>_vs_net.txt`: if the fit's sky sigma_eff is clearly below N4's on the same rows,
   the network is the limiting factor and the next step is training it on the fit outputs; if not,
   forward-model mismatch / data information is the limit.
8. Optional: `sbatch 04_sims_and_train_nll.sh` -- 240k more sims + a longer NLL run (N5), scored vs N4.

### Update 2026-12-01: covariance fix and fit/network hybrid (test split, n = 2073)

The fits' (g+, gx) covariances came from `least_squares`' returned Jacobian, which under-estimated the
shear errors by up to ~100x for some galaxies (e.g. sigma(g+) = 0.0009 for an edge-on disk; central
differences give 0.084).  Those few galaxies took ~40% of the weight and blew up the sky metric
(0.51).  `shearfit.py` now always recomputes the covariance by central differences, and
`--recov <merged fits>` (slurm `05_recov_array.sh`) fixes existing fits without refitting.
`hybrid.py` (slurm `06_hybrid_and_score.sh`) uses the fit unless it is flagged (chi2/dof > 1.10,
disagreement with N4 D2 > 13.8, or N4's estimated cos i below `--fit_cosi_min`), N4 otherwise.

| estimator | sky sigma_eff [16-84%] | paired vs N4 | gain vs SN | cos i < 0.3 / 0.3-0.6 / > 0.6 |
|---|---|---|---|---|
| N4 | 0.0538 [0.052, 0.056] | -- | 23.4 | 0.148 / 0.066 / 0.035 |
| fit alone (recomputed cov) | 0.0581 [0.049, 0.065] | +4.7% | 20.0 | 0.342 / 0.063 / 0.033 |
| hybrid, fit everywhere unless flagged | 0.0539 | -1.8% | 23.3 | 0.363 / 0.048 / 0.030 |
| **hybrid, fit only for N4 cos i >= 0.3** | **0.0472** [0.043, 0.051] | **-13%** [-20, -6], P = 0.97 | **30.4** | 0.131 / 0.048 / 0.030 |

The cos i threshold was chosen on test: confirm it on the val split (fits_val) before quoting.
Remaining issues: face-on fit covariances are still overconfident (chi2 4.3, 95% coverage 0.87; pull
std 1.4-1.6 in the smallest-sigma quintile) and a few face-on fits land in a wrong theta branch with
good chi2.  Next: calibrate the fit covariance vs sigma on val; more theta starts for face-on disks.

### Update 2026-12-04: faster fit, deployment scoring, distillation (prototype)

**Faster fit: `shearfit.py --fast`** (benchmark: `results_x10/fastfit/`). The original fit spends
~95% of its time on finite-difference Jacobians (23 parameters x full 6-stamp renders). `--fast`:
* `jac="struct"`: re-render only the stamps a parameter touches (e.g. the F158 centroid only moves
  the F158 image) and use the component image itself for the four log-flux columns;
* `img_fast`: imaging drawn on the fine grid and convolved with a cached (PSF x pixel) kernel instead
  of GalSim re-drawing the Roman PSF every call (matches to chi^2 ~ 1e-3 per stamp, noise = 1024);
* `ftol = xtol = 1e-5` (from 1e-8): converges in ~5-10 instead of ~25 evaluations per start;
* `starts="race"`: a short run from every start, then only the best one is continued.
  (`starts="best"`, picking by the initial chi^2 alone, chose the wrong velocity branch for 1 of 12.)

| setting (12 val galaxies, CPU s per fit) | median | speed-up | same answer as original? |
|---|---|---|---|
| original | 77 | 1x | -- |
| structured Jacobian + fast imaging | 37 | 1.9x | yes (\|dg\|/sigma <= 0.04) |
| tol 1e-5 + best start | 17 | 4.3x | no: 1 wrong branch |
| **--fast (struct + fast img + tol 1e-5 + race)** | **15** | **5.4x** | **yes (\|dg\|/sigma <= 0.07, chi^2 +0.1 total)** |

On 300 random validation galaxies (177 fitted, 123 skipped with `--skip_cosi_below 0.3`):
* fast vs original fits: median |dg|/sigma 0.02/0.01;
* 2% move by more than 1 sigma, to a different local minimum;
* the deployed-angle hybrid built on the fast fits scores sky sigma_eff 0.0594, against 0.0669 with
  the original fits (-10%, P = 1.00). The original fits had a couple more outliers on these rows.

So --fast loses nothing measurable here. New options:
* `--skip_cosi_below 0.3` doesn't fit galaxies the hybrid would give to N4 anyway (-37% of fits);
* `hybrid.py --net_fallback` puts those galaxies back with the network's estimate.

Together: about 0.15-0.25 core-min per galaxy on average, against 2-2.5 before.

**Deployment-realistic scoring: `deploy_frame.py`.** Rotates each estimator's galaxy-frame estimate with
its *own* angle and inflates its covariance by the angle error (learned on the other split). Use
this, not the true angle, for numbers that a real survey could reach. Docs section 9.5.

**Distillation (prototype): `distill.py`, `slurm/07_shearfit_train_array.sh`, `slurm/08_distill.sh`.**
* Fine-tunes N4 with NLL on the truth (fresh noise) plus `distill_w x KL(teacher || student)` on the
  stored noisy stamps of galaxies where the hybrid used the fit.
* The teacher term must use the same noise realisation the fit saw.
* Production needs fits on the training split. With --fast that is ~9,400 x 15 s ≈ 40 core-hours,
  i.e. minutes on the cluster array. Run 07 then 08; 08 also trains a distill_w = 0 control.

**`torchfm.py`.** A batched, autograd-differentiable PyTorch port of `forward.py`.
* It matches forward.py to chi^2 < 0.002 per stamp (`torchfm_check.py`).
* On one CPU thread it is no faster: ~80 ms per galaxy render against ~65 ms. A gradient costs ~3x a
  render, so on CPU it doesn't beat --fast.
* It is the starting point for a GPU fit that renders thousands of galaxies per batch. That is
  untested here.

Distillation smoke test (`results_x10/fastfit/distill_smoke_test.txt`).
* Setup: the teacher was the validation-split hybrid (1,295 galaxies where it used the fit). N4 was
  fine-tuned for 3 x 500 steps with and without the KL term, and scored on test.
* Sky sigma_eff: N4 0.0538; control (w = 0) 0.0544; distilled (w = 1) 0.0551. That is +1.8% vs the
  control (16-84%: -1.4 to +4.2), i.e. no gain.
* 1.3k teacher images are too few to transfer. The real test needs the training-split fits
  (slurm 07/08), and possibly fits on simulations.

### Update 2026-12-04 (b): likelihood plots and inclination-binned NLL training

`plot_lik.py` makes likelihood-only plots (training prior divided out) and likelihood stacks
(groups of N galaxies with the closest true shear, Bernstein & Armstrong; outputs in
`results_x10/figs_likelihood/`). `--label` names the model; `--fisher ''` colours by the model's
own σ when no Fisher file matches the rows.

Inclination-binned NLL training (one N4-recipe model per bin of the MSE model's predicted cos i):

| file | what it does |
|---|---|
| `predict_cosi.py` | cos i from a model's aux head (E6 by default) for every real row (stored noisy stamps) and every simulation row (one seeded noise draw) |
| `train3_binned.py` | `train3.py` restricted to one bin (`--edges`, `--bin`); training rows taken with `--margin` in cos i, validation on the exact bin; `--route true` = oracle bins on true cos i |
| `merge_bins.py` | routes each val/test galaxy to its bin's model and writes one `pred_{val,test}.npz` (with `cosi`, `bin`) that `score.py` and `plot_lik.py` read |
| `slurm/09a_cosi_router.sh`, `09b_train_nll_binned.sh` (array 0-2), `09c_merge_bins.sh` | the cluster run; 09a also generates the simsNLL_a-d sets if missing (`SIMS=` to use other sets) |

Default edges `0,0.45,0.71414,1`: the last bin is exactly the reporting cut (predicted sin i < 0.7).

```bash
cd shearnet/slurm
j=$(sbatch --parsable 09a_cosi_router.sh)
k=$(sbatch --parsable --dependency=afterok:$j 09b_train_nll_binned.sh)
sbatch --dependency=afterok:$k 09c_merge_bins.sh
# options via --export=ALL,EDGES=...,MARGIN=...,ROUTE=true,TAG=NB_true  (change --array to match the bins)
```

**Axis test (`slurm/10_canon_true_test.sh`).** Retrains only the top bin with stamps rotated by the
TRUE intrinsic axis (`train3_binned.py --canon_true`, a diagnostic that real data cannot use) and
compares it with the normal NB top bin on the cut galaxies (`canon_test_report.py`, writes
`runs/NB_canon_true/canon_test.txt` and `figs/`). Run after 09a/09b: `sbatch 10_canon_true_test.sh`.

**Predicted-axis version (`slurm/11_canon_pred_test.sh`).** Same top-bin retraining, but stamps are
rotated by the axis the frozen N4 predicts from the observed stamps and scalars
(`train3_binned.py --canon_from models/shearnet_N4_nll.pth`; no truth). Writes
`runs/NB_canon_pred/canon_test.txt` comparing image axis, true axis (from 10) and predicted axis.

**g+ improvements (`slurm/12_tf_feature_and_calibration.sh`).**
`train3_binned.py --tf_feature` adds an observed Tully-Fisher inclination input,
log10(|velocity gradient| x line size) - log10(v_TF) (warm start unchanged: the new input weight starts at 0).
`calibrate_response.py` fits the shear response g_lik = (1+m) g_true + c on validation galaxies in cells of
(image ellipticity x predicted cos i) and corrects test likelihoods (calibration only, no new information).
`replace_bin.py` swaps one bin's model into a merged prediction file. Preview with a 2-fold cross-fit on
test: `results_x10/NB_canon_pred_cal/`.

**Stacked-likelihood loss (`slurm/14_stack_loss.sh`).** `train3_binned.py --stack_loss_w W --stack_n 4` adds
the NLL of 4-galaxy likelihood stacks (nearest true shear within each batch; computed exactly as in
`plot_lik.stack`) to the per-galaxy NLL, so a bias shared within stacks is penalised. Writes
`runs/NB_stack_w1.0/{canon_test.txt,score.txt,stack_summary.txt}`.

**Stacked-loss weight and seed ensembles.** `14_stack_loss.sh` takes `W=` (loss weight) and `SEED=`
(writes `runs/NB_stack_w$W[_s$SEED]`), and now also writes the final calibration (`pred_test_cal_both.npz`,
g+ and gx, no widening) and the predicted-angle sky frame. `ensemble_preds.py` averages members'
posteriors (mean of means; mean covariance + spread of means); `15_ensemble.sh MEMBERS="..."` ensembles,
calibrates, deploys and compares with the first member.
