# klfisher: Fisher / Cramer-Rao bounds for the v3 Roman KL mocks

numpy-only re-implementation of shearnet/forward.py conventions (Gaussian PSF approximation),
used to bound the per-galaxy shear precision and check it with Monte-Carlo fits.

- klmodel.py      forward model (imaging F129/F158 + 4 grism rolls, line + continuum)
- fisher.py       per-galaxy unit-SNR Fisher matrices; `python fisher.py <test_predictions.csv> N SEED out.npz`
- analyze.py      priors (match the mocks) and marginalised (g+, gx) covariance at any SNR
- population.py   depth scan and variants -> results.json, covs_x*.npy
- mle.py          maximum-posterior fits of noisy sims vs the Fisher sigma -> mle_*.json
Population (z, cos i, v_circ) taken from kl_grism_runs_v3_lsnr10x/run04/imgfit_f0_v2/test_predictions.csv.
PSF_K env var sets the Gaussian PSF FWHM in lambda/D (default 1.1; psfwide.npz used 1.43).
