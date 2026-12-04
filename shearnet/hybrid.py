#!/usr/bin/env python3
"""hybrid.py -- per-galaxy combination of the forward-model fit and the network (N4).

For each galaxy both estimates are turned into likelihoods for its own shear
(posterior / prior, as in score.py).  The fit is used unless it is flagged:
  * chi2/dof of the fit above --chi2_max (did not converge / wrong model branch), or
  * disagreement with the network: D2 = d^T (C_fit + C_net)^-1 d > --d2_max,
    d = g_fit - g_net in likelihood space, C = likelihood covariances
    (the network is an independent estimate, so a large D2 flags a fit that landed in a
     wrong, nearly-as-good solution -- e.g. face-on disks with theta off by 20-50 deg).
Flagged galaxies use the network.  --mode best uses, per galaxy, whichever unflagged
estimate has the larger predicted information (det of the likelihood precision).
Optional --inflate scales the fit covariance (to be calibrated on the val split).

Output (score.py format): posterior mean and covariance under the default U(-0.1, 0.1)
prior variance, plus 'source' (0 = network, 1 = fit) and the flags.

    python hybrid.py --fit runs/fits/pred_test.npz --net runs/N4/aux_test.npz --out runs/hybrid/pred_test.npz
    python score.py runs/N4/aux_test.npz runs/hybrid/pred_test.npz --data data/v3x10 --common_rows
"""
import argparse
from pathlib import Path

import numpy as np

import score as S


def lik(pred, cov, prior_var):
    g, Lam = S.likelihoods(pred, cov, prior_var)
    return g, Lam


def pinv_psd(Lam):
    ev, V = np.linalg.eigh(Lam)
    inv = np.where(ev > 1e-8, 1 / np.where(ev > 1e-8, ev, 1), 1e8)   # no information -> huge variance
    return np.einsum("nij,nj,nkj->nik", V, inv, V)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chi2_max", type=float, default=1.10)
    ap.add_argument("--d2_max", type=float, default=13.8, help="13.8 = 99.9%% for 2 dof")
    ap.add_argument("--inflate", type=float, default=1.0, help="multiply the fit sigmas by this")
    ap.add_argument("--mode", default="fit_unless_flagged", choices=["fit_unless_flagged", "best"])
    ap.add_argument("--fit_cosi_min", type=float, default=0.0,
                    help="use the fit only where the NETWORK's estimated cos i exceeds this (edge-on -> network)")
    ap.add_argument("--sig_floor", type=float, default=0.0,
                    help="add this in quadrature to the fit's shear sigmas (regularises overconfident fits)")
    ap.add_argument("--net_fallback", action="store_true",
                    help="galaxies with no fit (e.g. skipped by shearfit --skip_cosi_below) use the network "
                         "instead of being dropped")
    a = ap.parse_args()

    F, N = np.load(a.fit), np.load(a.net)
    common = np.intersect1d(F["idx"], N["idx"])
    fi = np.searchsorted(F["idx"], common) if np.all(np.diff(F["idx"]) > 0) else \
        np.array([np.where(F["idx"] == i)[0][0] for i in common])
    ni = np.array([np.where(N["idx"] == i)[0][0] for i in common])
    pv_f = float(F["prior_var"]) if "prior_var" in F.files else S.G_PRIOR_VAR
    pv_n = float(N["prior_var"]) if "prior_var" in N.files else S.G_PRIOR_VAR

    cf = F["cov"][fi] * a.inflate ** 2 + a.sig_floor ** 2 * np.eye(2)[None]
    gf, Lf = lik(F["pred"][fi], cf, pv_f)
    gn, Ln = lik(N["pred"][ni], N["cov"][ni], pv_n)
    Cf, Cn = pinv_psd(Lf), pinv_psd(Ln)
    d = gf - gn
    D2 = np.einsum("ni,nij,nj->n", d, np.linalg.inv(Cf + Cn), d)
    chi2 = F["chi2"][fi] if "chi2" in F.files else np.ones(len(common))
    bad_fit = (chi2 > a.chi2_max) | (D2 > a.d2_max) | ~np.isfinite(cf).all((1, 2))
    if a.fit_cosi_min > 0:
        if "cosi" not in N.files:
            raise SystemExit("--fit_cosi_min needs the network file from dump_aux.py (has 'cosi')")
        bad_fit = bad_fit | (N["cosi"][ni] < a.fit_cosi_min)
    if a.mode == "fit_unless_flagged":
        use_fit = ~bad_fit
    else:
        use_fit = ~bad_fit & (np.linalg.det(Lf) > np.linalg.det(Ln))
    g = np.where(use_fit[:, None], gf, gn)
    Lam = np.where(use_fit[:, None, None], Lf, Ln)
    # back to a posterior under the default prior, for score.py
    P = Lam + np.eye(2)[None] / S.G_PRIOR_VAR
    cov = np.linalg.inv(P)
    pred = np.einsum("nij,njk,nk->ni", cov, Lam, g)
    true = N["true"][ni]
    flag_c, flag_d = chi2 > a.chi2_max, D2 > a.d2_max
    if a.net_fallback:                      # add the network-only galaxies (no fit available)
        miss = np.where(~np.isin(N["idx"], common))[0]
        if len(miss):
            P_m = np.linalg.inv(N["cov"][miss])
            gm, Lm = lik(N["pred"][miss], N["cov"][miss], pv_n)
            cov_m = np.linalg.inv(Lm + np.eye(2)[None] / S.G_PRIOR_VAR)
            pred_m = np.einsum("nij,njk,nk->ni", cov_m, Lm, gm)
            order = np.argsort(np.concatenate([common, N["idx"][miss]]))
            cat = lambda u, v: np.concatenate([u, v])[order]
            common, pred, cov, true = (cat(common, N["idx"][miss]), cat(pred, pred_m), cat(cov, cov_m),
                                       cat(true, N["true"][miss]))
            z = np.zeros(len(miss), bool)
            use_fit, flag_c, flag_d, D2 = (cat(use_fit, z), cat(flag_c, z), cat(flag_d, z),
                                           cat(D2, np.full(len(miss), np.nan)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, idx=common, pred=pred, cov=cov, true=true, prior_var=S.G_PRIOR_VAR,
             source=use_fit.astype(int), flag_chi2=flag_c, flag_d2=flag_d, D2=D2)
    print(f"{len(common)} galaxies: fit used for {use_fit.sum()} ({use_fit.mean():.1%}); flagged chi2 "
          f"{flag_c.sum()}, disagreement {flag_d.sum()} -> {a.out}")


if __name__ == "__main__":
    main()
