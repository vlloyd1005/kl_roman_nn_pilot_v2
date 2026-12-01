#!/usr/bin/env python3
"""score.py -- the yardstick every shearnet variant is judged on (x10 test split).

Input: one or more prediction files (npz) with
    idx   (N,)       row indices into table.parquet
    pred  (N, 2)     predicted (g+, gx)  -- posterior mean (what the network outputs)
    cov   (N, 2, 2)  predicted posterior covariance of (g+, gx)   [or]
    sigma (N, 2)     predicted posterior sigmas (diagonal covariance)
    true  (N, 2)     true (g+, gx)

Reported, overall and in cos i bins [0.05,0.3) [0.3,0.6) [0.6,0.95]:

 A. Per component (galaxy frame), as in common.calib_metrics:
      m, c            linear response of pred on truth (pred = (1+m) g + c)
      sig_eff         std of response-corrected residual  (unweighted)
      sig_eff_w       inverse-variance-weighted version with the predicted sigma
 B. SKY SHEAR (the headline).  Each galaxy's estimate is turned into a likelihood
    for its own shear by removing the training prior (per galaxy, using its
    predicted covariance -- no global de-shrink):
        Lambda_lik = Sigma_post^-1 - Sigma_prior^-1   (eigenvalues clipped at 0)
        g_lik      = Lambda_lik^-1 Sigma_post^-1 g_post      (prior mean 0)
    rotated to the sky with the galaxy angle (truth.theta_int; see note), and
    combined with weights Lambda_lik.  We report
      m1, m2, c1, c2   bias of the weighted ensemble (fit of g_lik on truth, sky frame)
      sig_sky_eff      per-galaxy-equivalent noise of the weighted ensemble mean,
                       sqrt(N * Var(mean)), using the EMPIRICAL residuals
      sig_sky_pred     the same from the predicted Lambda alone, sqrt(2 / mean tr Lambda)
                       (agrees with sig_sky_eff only if the sigmas are calibrated)
      gain_vs_SN       (0.26 / sig_sky_eff)^2
    and, for continuity with earlier numbers, sig_sky_eff_globalR: the same with
    the old global-response de-shrink (unweighted).
 C. CALIBRATION of the predicted uncertainties:
      pull = (pred - true) / sigma_post per component: std and robust (1.4826 MAD) std,
      in cos i bins and in quintiles of predicted sigma;
      chi2_2d = mean of r^T Sigma_post^-1 r (target 2);
      fraction of truths inside the 68% / 95% predicted ellipses (targets 0.68 / 0.95).
 Bootstrap (resampling galaxies) 16-84% intervals on sig_sky_eff and m.

Note on the rotation: (g+, gx) are defined in the true galaxy frame, so the sky
estimate uses truth.theta_int.  This scores the shear information; a deployed
estimator also needs the estimated angle (or should output sky shear directly).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

G_PRIOR_VAR = 0.1 ** 2 / 3          # variance of U(-0.1, 0.1)
SHAPE_NOISE = 0.26
BINS = [(0.05, 0.3), (0.3, 0.6), (0.6, 0.95)]


def load_pred(path):
    """returns idx, pred, cov, true, prior_var (variance of the prior the posterior was formed under)."""
    z = np.load(path)
    pv = float(z["prior_var"]) if "prior_var" in z.files else G_PRIOR_VAR
    pred, true, idx = z["pred"].astype(float), z["true"].astype(float), z["idx"]
    if "cov" in z.files:
        cov = z["cov"].astype(float)
    else:
        s = z["sigma"].astype(float)
        cov = np.zeros((len(s), 2, 2))
        cov[:, 0, 0], cov[:, 1, 1] = s[:, 0] ** 2, s[:, 1] ** 2
    return idx, pred, cov, true, pv


def lin_fit(x, y, w=None):
    w = np.ones_like(x) if w is None else w
    A = np.column_stack([x, np.ones_like(x)]) * np.sqrt(w)[:, None]
    (a, b), *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return a, b


def comp_metrics(p, g, s):
    a, b = lin_fit(g, p)
    res = p - a * g - b
    w = 1 / s ** 2
    aw, bw = lin_fit(g, p, w)
    resw = p - aw * g - bw
    sw = math.sqrt(np.sum(w ** 2 * resw ** 2) / np.sum(w) ** 2 * len(g)) / aw
    return dict(m=a - 1, c=b, sig_eff=res.std() / a if a > 0 else np.inf, sig_eff_w=sw,
                r=float(np.corrcoef(p, g)[0, 1]))


def likelihoods(pred, cov, prior_var=G_PRIOR_VAR):
    """posterior (mean, cov) under the N(0, G_PRIOR_VAR) prior -> likelihood (mean, precision)."""
    Pinv = np.linalg.inv(cov)
    Lam = Pinv - np.eye(2)[None] / prior_var
    ev, V = np.linalg.eigh(Lam)
    ev = np.clip(ev, 0, None)
    Lam = np.einsum("nij,nj,nkj->nik", V, ev, V)
    rhs = np.einsum("nij,nj->ni", Pinv, pred)
    # pseudo-inverse in the eigenbasis (zero-information directions get g_lik = 0, weight 0)
    inv_ev = np.where(ev > 1e-8, 1 / np.where(ev > 1e-8, ev, 1), 0)
    g_lik = np.einsum("nij,nj,nkj,nk->ni", V, inv_ev, V, rhs)
    return g_lik, Lam


def rot2(theta):
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    R = np.empty((len(theta), 2, 2))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1] = c, -s, s, c
    return R


def sky_metrics(pred, cov, true, theta, prior_var=G_PRIOR_VAR):
    g_lik, Lam = likelihoods(pred, cov, prior_var)
    R = rot2(theta)
    gs = np.einsum("nij,nj->ni", R, g_lik)
    ts = np.einsum("nij,nj->ni", R, true)
    W = np.einsum("nij,njk,nlk->nil", R, Lam, R)            # R Lam R^T
    N = len(pred)
    # calibration by generalised least squares with the full precision matrices:
    #   g_sky = diag(1+m1, 1+m2) g_true + (c1, c2),  chi2 = sum r^T W r
    # (only W g_lik enters, which stays bounded when a galaxy has a near-zero-information direction)
    X = np.zeros((N, 2, 4))
    X[:, 0, 0], X[:, 1, 1], X[:, 0, 2], X[:, 1, 3] = ts[:, 0], ts[:, 1], 1, 1
    XtW = np.einsum("nji,njk->nik", X, W)
    A = XtW @ X
    A = A.sum(0)
    bvec = np.einsum("nik,nk->i", XtW, gs)
    if np.linalg.cond(A) > 1e12:
        return None
    a1, a2, c1, c2 = np.linalg.solve(A, bvec)
    out = {"m1": a1 - 1, "m2": a2 - 1, "c1": c1, "c2": c2}
    corr = np.stack([(gs[:, 0] - c1) / a1, (gs[:, 1] - c2) / a2], 1)
    res = corr - ts
    Ws = W.sum(0)
    Wi = np.linalg.inv(Ws)
    Wr = np.einsum("nij,nj->ni", W, res)
    V = Wi @ (Wr.T @ Wr) @ Wi                                # covariance of the weighted mean
    out["sig_sky_eff"] = float(math.sqrt(N * np.trace(V) / 2))
    out["sig_sky_pred"] = float(math.sqrt(2 / np.mean(np.trace(W, axis1=1, axis2=2))))
    out["gain_vs_SN"] = (SHAPE_NOISE / out["sig_sky_eff"]) ** 2
    # old-style: global response per component, unweighted, then rotate
    gr = pred.copy()
    for k in range(2):
        a, b = lin_fit(true[:, k], pred[:, k])
        gr[:, k] = (pred[:, k] - b) / a
    rs = np.einsum("nij,nj->ni", R, gr - true)
    out["sig_sky_eff_globalR"] = float(math.sqrt(np.mean(np.sum(rs ** 2, 1)) / 2))
    # weight concentration: share of total precision in the top 1% / 5% of galaxies
    tw = np.trace(W, axis1=1, axis2=2)
    o = np.sort(tw)[::-1]
    out["w_top1pct"] = float(o[:max(1, N // 100)].sum() / max(o.sum(), 1e-30))
    out["w_top5pct"] = float(o[:max(1, N // 20)].sum() / max(o.sum(), 1e-30))
    return out


def calib(pred, cov, true):
    s = np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1))
    pull = (pred - true) / s
    r = pred - true
    chi2 = np.einsum("ni,nij,nj->n", r, np.linalg.inv(cov), r)
    return dict(pull_std_gp=float(pull[:, 0].std()), pull_std_gx=float(pull[:, 1].std()),
                pull_rstd_gp=float(1.4826 * np.median(np.abs(pull[:, 0] - np.median(pull[:, 0])))),
                pull_rstd_gx=float(1.4826 * np.median(np.abs(pull[:, 1] - np.median(pull[:, 1])))),
                chi2_2d=float(chi2.mean()), cover68=float(np.mean(chi2 < 2.2789)),
                cover95=float(np.mean(chi2 < 5.9915)))


def score(pred, cov, true, cosi, theta, nboot=200, seed=0, prior_var=G_PRIOR_VAR):
    res = {}
    sel = {"all": np.ones(len(pred), bool)}
    for lo, hi in BINS:
        sel[f"cosi_{lo}-{hi}"] = (cosi >= lo) & (cosi < hi)
    s = np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1))
    for name, m in sel.items():
        r = {"n": int(m.sum())}
        for k, comp in enumerate(["gp", "gx"]):
            r[comp] = comp_metrics(pred[m, k], true[m, k], s[m, k])
        r["sky"] = sky_metrics(pred[m], cov[m], true[m], theta[m], prior_var)
        r["calib"] = calib(pred[m], cov[m], true[m])
        res[name] = r
    # calibration vs predicted sigma (quintiles, per component)
    q = {}
    for k, comp in enumerate(["gp", "gx"]):
        edges = np.quantile(s[:, k], np.linspace(0, 1, 6))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = (s[:, k] >= lo) & (s[:, k] <= hi)
            pl = (pred[mm, k] - true[mm, k]) / s[mm, k]
            rows.append(dict(sig_lo=float(lo), sig_hi=float(hi), n=int(mm.sum()), pull_std=float(pl.std()),
                             rms_err=float(np.sqrt(np.mean((pred[mm, k] - true[mm, k]) ** 2))),
                             rms_sig=float(np.sqrt(np.mean(s[mm, k] ** 2)))))
        q[comp] = rows
    res["calib_vs_sigma"] = q
    # bootstrap
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(pred), len(pred))
        sm = sky_metrics(pred[i], cov[i], true[i], theta[i], prior_var)
        bs.append([sm["sig_sky_eff"], sm["m1"], sm["m2"]])
    bs = np.array(bs)
    res["all"]["sky_boot16_84"] = dict(sig_sky_eff=np.percentile(bs[:, 0], [16, 84]).tolist(),
                                       m1=np.percentile(bs[:, 1], [16, 84]).tolist(),
                                       m2=np.percentile(bs[:, 2], [16, 84]).tolist())
    return res


def show(name, r):
    a = r["all"]
    sk = a["sky"]
    b = a["sky_boot16_84"]
    print(f"\n=== {name}  (n={a['n']})")
    print(f" SKY  sig_eff={sk['sig_sky_eff']:.4f} [{b['sig_sky_eff'][0]:.4f},{b['sig_sky_eff'][1]:.4f}]  "
          f"pred={sk['sig_sky_pred']:.4f}  gain_vs_SN={sk['gain_vs_SN']:.1f}  "
          f"m1={sk['m1']:+.3f} m2={sk['m2']:+.3f} c1={sk['c1']:+.4f} c2={sk['c2']:+.4f}  "
          f"weight in top 1%/5%: {sk['w_top1pct']:.2f}/{sk['w_top5pct']:.2f}")
    print(f" SKY (old global-response de-shrink, unweighted) = {sk['sig_sky_eff_globalR']:.4f}")
    print(f" {'bin':16s} {'n':>5s} | {'g+ m':>6s} {'c':>7s} {'sig':>6s} {'sig_w':>6s} | {'gx m':>6s} {'c':>7s} {'sig':>6s} {'sig_w':>6s} | "
          f"{'sky':>6s} {'m1':>6s} {'m2':>6s} | {'pull+':>5s} {'pullx':>5s} {'chi2':>5s} {'c68':>5s} {'c95':>5s}")
    for k, v in r.items():
        if not isinstance(v, dict) or "sky" not in v:
            continue
        gp, gx, sk, cb = v["gp"], v["gx"], v["sky"], v["calib"]
        print(f" {k:16s} {v['n']:5d} | {gp['m']:+6.3f} {gp['c']:+7.4f} {gp['sig_eff']:6.3f} {gp['sig_eff_w']:6.3f} | "
              f"{gx['m']:+6.3f} {gx['c']:+7.4f} {gx['sig_eff']:6.3f} {gx['sig_eff_w']:6.3f} | "
              f"{sk['sig_sky_eff']:6.4f} {sk['m1']:+6.3f} {sk['m2']:+6.3f} | "
              f"{cb['pull_std_gp']:5.2f} {cb['pull_std_gx']:5.2f} {cb['chi2_2d']:5.2f} {cb['cover68']:5.2f} {cb['cover95']:5.2f}")
    for comp in ("gp", "gx"):
        print(f" pull std vs predicted sigma ({comp}, quintiles): " +
              "  ".join(f"[{x['sig_lo']:.3f}-{x['sig_hi']:.3f}] {x['pull_std']:.2f}" for x in r["calib_vs_sigma"][comp]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--data", default="data/v3", help="directory written by prep_data.py")
    ap.add_argument("--common_rows", action="store_true",
                    help="restrict every file to the rows present in all files (e.g. a fit on a subset)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t = pd.read_parquet(Path(a.data) / "table.parquet", columns=["truth.cosi", "truth.theta_int"])
    allres = {}
    keep = None
    if a.common_rows:
        keep = set(np.load(a.preds[0])["idx"].tolist())
        for p in a.preds[1:]:
            keep &= set(np.load(p)["idx"].tolist())
    def get(p):
        idx, pred, cov, true, pv = load_pred(p)
        _, first = np.unique(idx, return_index=True)
        if len(first) < len(idx):
            print(f"WARNING: {p}: {len(idx) - len(first)} duplicate rows dropped")
            idx, pred, cov, true = idx[first], pred[first], cov[first], true[first]
        if keep is not None:
            m = np.isin(idx, list(keep))
            o = np.argsort(idx[m])
            idx, pred, cov, true = idx[m][o], pred[m][o], cov[m][o], true[m][o]
        return idx, pred, cov, true, pv

    for p in a.preds:
        idx, pred, cov, true, pv = get(p)
        r = score(pred, cov, true, t["truth.cosi"].to_numpy()[idx], t["truth.theta_int"].to_numpy()[idx],
                  prior_var=pv)
        show(p, r)
        allres[p] = r
    # paired bootstrap of the sky sigma_eff difference vs the FIRST file (same rows)
    if len(a.preds) > 1:
        base = get(a.preds[0])
        th = t["truth.theta_int"].to_numpy()
        rng = np.random.default_rng(1)
        boots = [rng.integers(0, len(base[0]), len(base[0])) for _ in range(300)]
        print(f"\npaired bootstrap, sky sig_eff relative to {a.preds[0]} (negative = better):")
        for p in a.preds[1:]:
            other = get(p)
            if not np.array_equal(other[0], base[0]):
                print(f"  {p}: different rows, skipped")
                continue
            d = []
            for i in boots:
                s0 = sky_metrics(base[1][i], base[2][i], base[3][i], th[base[0][i]], base[4])["sig_sky_eff"]
                s1 = sky_metrics(other[1][i], other[2][i], other[3][i], th[other[0][i]], other[4])["sig_sky_eff"]
                d.append(s1 / s0 - 1)
            d = np.array(d)
            print(f"  {p}: {np.median(d) * 100:+.1f}%  [16-84%: {np.percentile(d, 16) * 100:+.1f}, {np.percentile(d, 84) * 100:+.1f}]  "
                  f"P(better)={np.mean(d < 0):.2f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(allres, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
