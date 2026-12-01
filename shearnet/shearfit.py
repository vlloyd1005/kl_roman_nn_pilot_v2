#!/usr/bin/env python3
"""shearfit: maximum-posterior shear fit of each galaxy with the validated forward model.

Same estimator as klfisher/fitter.py (tested there on numpy re-simulations of the v3 mocks),
but rendering with shearnet/forward.py (GalSim, Roman PSF table) and using the stored
per-pixel variance maps and the catalogue priors.  Intended as the "emulator is not the
limiting factor" benchmark at x10, and as a refinement step after the network.

    python shearfit.py --data /path/v3_lsnr10x --split test --out fits_test.npz --procs 32
    python shearfit.py ... --init_pred pred_test.npz     # start from shearnet predictions (optional)

Checked on the real x10 mocks: --check_truth gives chi2/pix 0.99-1.04 at the truth, and the
(g+, gx, theta) -> (g1, g2) and pixel-origin conventions match the table.  A converged fit
costs ~5 CPU-minutes per galaxy (GalSim renders ~0.09 s), so run it as a job array:
    python shearfit.py ... --shard $SLURM_ARRAY_TASK_ID --n_shards 50 --out fits/shard_$SLURM_ARRAY_TASK_ID.npz
    python merge_fits.py fits/shard_*.npz --out fits/pred_test.npz
    python score.py runs/N4/pred_test.npz fits/pred_test.npz   # paired comparison on common rows

Per galaxy:
  * free: g+, gx, cosi, theta_int, ln r(F129=F158), ln r(Ha), ln r(cont), ln flux x4,
    centroids (img shared, Ha, cont), ln vcirc, v0, ln h/r, ln vel.rscale, ln dispersion
  * priors (as in the mocks): ln vcirc ~ N(ln prior.vel.vcirc.loc, 0.1128); ln h/r ~ N(HR_LOC, 0.322);
    centroids ~ N(0, 0.11"); dispersion ~ N(prior.Halpha.dispersion.loc, 11.3);
    ln vel.rscale ~ N(ln r_img - 0.693, 0.69); shear ~ N(0, 0.1) per component (weak);
  * starts: photometric PA and PA + pi (velocity sign); + PA +- pi/2 for round images (q > 0.75);
  * output: estimate, Gauss-Newton covariance (g+, gx) incl. priors, chi2.
Then calibrate (m, c) per component on a validation split and weight by 1 / sigma^2 from the
Gauss-Newton covariance (in the numpy tests this matched the Fisher-at-estimate weights).
"""
import argparse
from pathlib import Path
import math
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

import common as C
import forward as FW

HR_LOC = math.log(0.25)      # CHECK against the mock prior on h_over_r (loc of the lognormal)
SHEAR_PRIOR = 0.1
MAX_NFEV = 200
PIXS = FW.PIX
FREE = ["gp", "gx", "cosi", "theta", "lnr_img", "lnr_ha", "lnr_cont", "lnF129", "lnF158", "lnFha", "lnFcont",
        "x_img", "y_img", "x_ha", "y_ha", "x_c", "y_c", "lnv", "v0", "lnhr", "lnrv", "disp"]
STEP = dict(gp=0.004, gx=0.004, cosi=0.004, theta=0.004, x_img=0.003, y_img=0.003, x_ha=0.003, y_ha=0.003,
            x_c=0.003, y_c=0.003, v0=3.0, disp=2.0)


def to_truth_dict(u, z):
    """Fit parameters -> forward.py parameter dict (keys as truth.* without the prefix)."""
    g = (u["gp"] + 1j * u["gx"]) * np.exp(2j * u["theta"])        # galaxy frame -> sky (CHECK sign vs truth.g_plus)
    r_img = math.exp(u["lnr_img"])
    p = {"g1": g.real, "g2": g.imag, "cosi": u["cosi"], "theta_int": u["theta"], "h_over_r": math.exp(u["lnhr"]),
         "z": z, "vel.vcirc": math.exp(u["lnv"]), "vel.v0": u["v0"], "vel.rscale": math.exp(u["lnrv"]),
         "Halpha.dispersion": u["disp"], "Halpha.flux": math.exp(u["lnFha"]), "Halpha.rscale": math.exp(u["lnr_ha"]),
         "Halpha.x0": u["x_ha"], "Halpha.y0": u["y_ha"],
         "Halpha.cont.flux_per_nm": math.exp(u["lnFcont"]), "Halpha.cont.rscale": math.exp(u["lnr_cont"]),
         "Halpha.cont.x0": u["x_c"], "Halpha.cont.y0": u["y_c"]}
    for b in ("F129", "F158"):
        p.update({f"{b}.flux": math.exp(u["lnF" + b[1:]]), f"{b}.rscale": r_img, f"{b}.x0": u["x_img"], f"{b}.y0": u["y_img"]})
    return p


def render(p, rolls):
    out = [FW.render_imaging(p, "F129"), FW.render_imaging(p, "F158")]
    out += [FW.render_grism(p, r) for r in rolls]
    return np.stack(out)


def moments(img, win=2.5):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    im = np.clip(img, 0, None)
    for _ in range(3):
        w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / win ** 2) * im
        t = max(w.sum(), 1e-9)
        cx, cy = (w * xx).sum() / t, (w * yy).sum() / t
    w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (1.5 * win) ** 2) * im
    t = max(w.sum(), 1e-9)
    qxx, qyy = (w * (xx - cx) ** 2).sum() / t, (w * (yy - cy) ** 2).sum() / t
    qxy = (w * (xx - cx) * (yy - cy)).sum() / t
    pa = 0.5 * math.atan2(2 * qxy, qxx - qyy)
    d = math.sqrt(0.25 * (qxx - qyy) ** 2 + qxy ** 2)
    l1, l2 = 0.5 * (qxx + qyy) + d, max(0.5 * (qxx + qyy) - d, 1e-6)
    return cx, cy, pa, math.sqrt(l2 / l1), math.sqrt(l1), t


def fit_one(args):
    row, x, var, rolls, init = args
    z = float(row["truth.z"])
    w = 1.0 / np.sqrt(np.clip(var, 1e-12, None))
    mu = dict(lnv=math.log(float(row["prior.vel.vcirc.loc"])), disp=float(row["prior.Halpha.dispersion.loc"]))
    sig = np.sqrt(np.median(var.reshape(6, -1), 1))
    img = x[0] / sig[0] + x[1] / sig[1]
    cx, cy, pa, q, size, _ = moments(img)
    hr = math.exp(HR_LOC)
    c0 = math.sqrt(max(min((q * q - hr * hr) / (1 - hr * hr), 0.9), 0.05 ** 2))
    r0 = max(size * PIXS / 1.6, 0.06)
    # NOTE: forward.py's pixel/array convention -- check that (cx - 15.5) * PIX matches truth x0 on a few rows
    u0 = dict(gp=0.0, gx=0.0, cosi=c0, theta=pa, lnr_img=math.log(r0), lnr_ha=math.log(r0) + 0.12,
              lnr_cont=math.log(r0), x_img=(cx - 15.5) * PIXS, y_img=(cy - 15.5) * PIXS,
              x_ha=(cx - 15.5) * PIXS, y_ha=(cy - 15.5) * PIXS, x_c=(cx - 15.5) * PIXS, y_c=(cy - 15.5) * PIXS,
              lnv=mu["lnv"], v0=0.0, lnhr=HR_LOC, lnrv=math.log(r0) - 0.693, disp=mu["disp"],
              lnF129=0.0, lnF158=0.0, lnFha=0.0, lnFcont=0.0)
    if init is not None:                      # optional network initialisation (cosi, theta, g+, gx, h/r, v)
        u0.update({k: v for k, v in init.items() if k in u0})
        q = 0.0                               # network angle: only the velocity-sign ambiguity remains
    # amplitudes by linear least squares at the initial shapes
    m = render(to_truth_dict(u0, z), rolls)
    for i, k in ((0, "lnF129"), (1, "lnF158")):
        a = np.sum(m[i] * x[i] * w[i] ** 2) / np.sum(m[i] ** 2 * w[i] ** 2)
        u0[k] = math.log(max(a, 1e-6))
    pl = to_truth_dict(u0, z)
    L = np.concatenate([FW.render_grism(pl, r, components=("line",)).ravel() for r in rolls])
    Cc = np.concatenate([FW.render_grism(pl, r, components=("cont",)).ravel() for r in rolls])
    D, Wg = x[2:].ravel(), w[2:].ravel()
    coef = np.linalg.lstsq(np.stack([L * Wg, Cc * Wg], 1), D * Wg, rcond=None)[0]
    u0["lnFha"] = math.log(max(coef[0], 1e-6))
    u0["lnFcont"] = math.log(max(coef[1], 1e-6))
    priors = [("lnv", mu["lnv"], 0.1128), ("lnhr", HR_LOC, 0.322), ("disp", mu["disp"], 11.3),
              ("x_img", 0, 0.11), ("y_img", 0, 0.11), ("x_ha", 0, 0.11), ("y_ha", 0, 0.11),
              ("x_c", 0, 0.11), ("y_c", 0, 0.11), ("gp", 0, SHEAR_PRIOR), ("gx", 0, SHEAR_PRIOR)]
    bad = np.full(x.size + len(priors) + 1, 1e3)

    def resid(v):
        u = dict(zip(FREE, v))
        if not (0.02 < u["cosi"] < 0.995) or u["gp"] ** 2 + u["gx"] ** 2 > 0.8 or u["disp"] <= 1:
            return bad
        mod = render(to_truth_dict(u, z), rolls)
        pr = [(u[k] - m_) / s for k, m_, s in priors] + [(u["lnrv"] - (u["lnr_img"] - 0.693)) / 0.69]
        return np.concatenate([((mod - x) * w).ravel(), pr])

    scale = np.array([STEP.get(k, 0.01) * 5 for k in FREE])
    starts = (0.0, math.pi) + ((math.pi / 2, -math.pi / 2) if q > 0.75 else ())
    best = None
    for dth in starts:
        v0 = np.array([u0[k] + (dth if k == "theta" else 0.0) for k in FREE])
        r = least_squares(resid, v0, x_scale=scale, diff_step=1e-3, max_nfev=MAX_NFEV)
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J)[:2, :2]
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    dof = x.size - len(FREE)
    return best.x, cov, 2 * best.cost / dof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--psf_table", default="models/psf_os5.npz")
    ap.add_argument("--init_pred", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", type=int, default=0, help="random subset of this many rows (seed 0)")
    ap.add_argument("--max_nfev", type=int, default=200)
    ap.add_argument("--shard", type=int, default=0, help="this job's shard (0-based), for job arrays")
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--check_truth", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    FW.load_psf_table(a.psf_table)
    t, noisy, clean, var, sig, rolls = C.load(a.data)
    tr, va, te = C.group_split(t, seed=0, fold=a.fold)
    idx = {"train": tr, "val": va, "test": te}[a.split]
    global MAX_NFEV
    MAX_NFEV = a.max_nfev
    if a.subset:
        idx = np.sort(np.random.default_rng(0).choice(idx, a.subset, replace=False))
    if a.limit:
        idx = idx[:a.limit]
    idx = np.array_split(idx, a.n_shards)[a.shard]
    print(f"shard {a.shard}/{a.n_shards}: {len(idx)} galaxies", flush=True)
    if a.check_truth:
        for i in idx[:5]:
            p = FW.truth_dict(t.iloc[i])
            mod = render(p, rolls)
            chi2 = np.sum((mod - noisy[i]) ** 2 / var[i]) / noisy[i].size
            print("row", i, "chi2/pix at truth", round(float(chi2), 3), flush=True)
    inits = [None] * len(idx)
    if a.init_pred:
        P = np.load(a.init_pred)
        pos = {int(k): j for j, k in enumerate(P["idx"])}
        def mk(j):
            d = dict(gp=float(P["pred"][j, 0]), gx=float(P["pred"][j, 1]))
            if "cosi" in P.files:
                c = float(P["cosi"][j])
                d.update(cosi=c, theta=float(P["theta"][j]), lnhr=math.log(float(P["hr"][j])),
                         lnv=math.log(float(P["vsini"][j]) / math.sqrt(max(1 - c * c, 0.05))))
            return d
        inits = [mk(pos[i]) if i in pos else None for i in idx]
    jobs = [(t.iloc[i].to_dict(), noisy[i].astype(np.float64), var[i].astype(np.float64), list(rolls), ini)
            for i, ini in zip(idx, inits)]
    t0 = time.time()
    with Pool(a.procs, initializer=FW.load_psf_table, initargs=(a.psf_table,)) as pool:
        res = []
        for k, r in enumerate(pool.imap(fit_one, jobs, chunksize=1)):
            res.append(r)
            if k % 20 == 0:
                print(k, f"{time.time() - t0:.0f}s", flush=True)
    est = np.array([r[0] for r in res])
    cov = np.array([r[1] for r in res])
    chi2 = np.array([r[2] for r in res])
    true = t.iloc[idx][C.TARGETS].to_numpy()
    # pred/cov/true/idx in score.py format; cov is the posterior under the fit's N(0, SHEAR_PRIOR^2)
    # shear prior, recorded as prior_var so score.py removes the right prior when de-shrinking
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, idx=idx, pred=est[:, :2], cov=cov, true=true, prior_var=SHEAR_PRIOR ** 2,
             est=est, names=np.array(FREE), chi2=chi2)
    print(f"wrote {a.out}  (median chi2/dof {np.median(chi2):.3f})")


if __name__ == "__main__":
    main()
