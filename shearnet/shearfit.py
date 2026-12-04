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
costs ~5 CPU-minutes per galaxy (GalSim renders ~0.09 s; with the fixes of 2026-12-01 fits reach chi2/dof at or below the
truth value), so run it as a job array:
    python shearfit.py ... --shard $SLURM_ARRAY_TASK_ID --n_shards 50 --out fits/shard_$SLURM_ARRAY_TASK_ID.npz
    python merge_fits.py fits/shard_*.npz --out fits/pred_test.npz
    python score.py runs/N4/pred_test.npz fits/pred_test.npz   # paired comparison on common rows

Per galaxy:
  * free: g+, gx, cosi, theta_int, ln r(F129=F158=cont), ln r(Ha), ln flux x4,
    centroids (F129, F158, Ha, cont: independent, as in the mocks), ln vcirc, v0, ln h/r, ln vel.rscale, ln dispersion
  * priors (as in the mocks): ln vcirc ~ N(prior.vel.vcirc.loc [already ln], 0.1128); ln h/r ~ N(HR_LOC, 0.322);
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

import warnings

import galsim
import numpy as np
from scipy.optimize import least_squares

import common as C
import forward as FW

HR_LOC = math.log(0.25)      # CHECK against the mock prior on h_over_r (loc of the lognormal)
SHEAR_PRIOR = 0.1
MAX_NFEV = 200
PIXS = FW.PIX
FREE = ["gp", "gx", "cosi", "theta", "lnr_img", "lnr_ha", "lnF129", "lnF158", "lnFha", "lnFcont",
        "x_img", "y_img", "x_158", "y_158", "x_ha", "y_ha", "x_c", "y_c", "lnv", "v0", "lnhr", "lnrv", "disp"]
# Hard bounds (from the v3 mock priors: radii <= 3", cos i in [0.05, 0.95], dispersion in [5, 150]).
# Without them the fit can wander to huge radii (the faint continuum is barely constrained), where
# GalSim asks for 10^4-10^5-pixel FFTs (GB of memory).  Unlisted parameters are unbounded.
BOUNDS = dict(gp=(-0.6, 0.6), gx=(-0.6, 0.6), cosi=(0.04, 0.96),
              lnr_img=(math.log(0.01), math.log(3.0)), lnr_ha=(math.log(0.01), math.log(3.0)),
              lnrv=(math.log(0.003), math.log(4.0)),
              lnhr=(math.log(0.03), math.log(1.5)), lnv=(math.log(15.0), math.log(800.0)),
              v0=(-600.0, 600.0), disp=(5.0, 150.0),
              x_img=(-0.6, 0.6), y_img=(-0.6, 0.6), x_158=(-0.6, 0.6), y_158=(-0.6, 0.6), x_ha=(-0.6, 0.6), y_ha=(-0.6, 0.6),
              x_c=(-0.6, 0.6), y_c=(-0.6, 0.6))
STEP = dict(gp=0.004, gx=0.004, cosi=0.004, theta=0.004, x_img=0.003, y_img=0.003, x_158=0.003, y_158=0.003, x_ha=0.003, y_ha=0.003,
            x_c=0.003, y_c=0.003, v0=3.0, disp=2.0)


def to_truth_dict(u, z):
    """Fit parameters -> forward.py parameter dict (keys as truth.* without the prefix)."""
    g = (u["gp"] + 1j * u["gx"]) * np.exp(2j * u["theta"])        # galaxy frame -> sky (CHECK sign vs truth.g_plus)
    r_img = math.exp(u["lnr_img"])
    p = {"g1": g.real, "g2": g.imag, "cosi": u["cosi"], "theta_int": u["theta"], "h_over_r": math.exp(u["lnhr"]),
         "z": z, "vel.vcirc": math.exp(u["lnv"]), "vel.v0": u["v0"], "vel.rscale": math.exp(u["lnrv"]),
         "Halpha.dispersion": u["disp"], "Halpha.flux": math.exp(u["lnFha"]), "Halpha.rscale": math.exp(u["lnr_ha"]),
         "Halpha.x0": u["x_ha"], "Halpha.y0": u["y_ha"],
         "Halpha.cont.flux_per_nm": math.exp(u["lnFcont"]), "Halpha.cont.rscale": r_img,
         "Halpha.cont.x0": u["x_c"], "Halpha.cont.y0": u["y_c"]}
    # F129 and F158 share size and shape but have independent centroids (as in the mocks)
    p.update({"F129.flux": math.exp(u["lnF129"]), "F129.rscale": r_img, "F129.x0": u["x_img"], "F129.y0": u["y_img"],
              "F158.flux": math.exp(u["lnF158"]), "F158.rscale": r_img, "F158.x0": u["x_158"], "F158.y0": u["y_158"]})
    return p


def render(p, rolls):
    out = [FW.render_imaging(p, "F129"), FW.render_imaging(p, "F158")]
    out += [FW.render_grism(p, r) for r in rolls]
    return np.stack(out)


# Which rendered components each parameter touches.  The model is block-sparse: e.g. the F158
# centroid only changes the F158 image, the rotation curve only changes the H-alpha line.
# Flux parameters enter linearly, so their derivative is the component image itself (no render).
COMPONENTS = ("F129", "F158", "line", "cont")
TOUCH = dict(gp=COMPONENTS, gx=COMPONENTS, cosi=COMPONENTS, theta=COMPONENTS, lnhr=COMPONENTS,
             lnr_img=("F129", "F158", "cont"), lnr_ha=("line",),
             x_img=("F129",), y_img=("F129",), x_158=("F158",), y_158=("F158",),
             x_ha=("line",), y_ha=("line",), lnv=("line",), v0=("line",), lnrv=("line",), disp=("line",),
             x_c=("cont",), y_c=("cont",))
LINEAR = dict(lnF129="F129", lnF158="F158", lnFha="line", lnFcont="cont")


def render_components(p, rolls, which=COMPONENTS):
    out = {}
    if "F129" in which:
        out["F129"] = FW.render_imaging(p, "F129")
    if "F158" in which:
        out["F158"] = FW.render_imaging(p, "F158")
    if "line" in which:
        out["line"] = np.stack([FW.render_grism(p, r, components=("line",)) for r in rolls])
    if "cont" in which:
        out["cont"] = np.stack([FW.render_grism(p, r, components=("cont",)) for r in rolls])
    return out


def _assemble(c):
    return np.concatenate([c["F129"][None], c["F158"][None], c["line"] + c["cont"]])


def make_struct_jac(z, rolls, w, prior_fn, lo, hi, rel_step):
    """Forward-difference Jacobian of the weighted residual that re-renders only the components a
    parameter touches, and uses the component image itself for (log-)flux parameters."""
    def jac(v, *args):
        u = dict(zip(FREE, v))
        base = render_components(to_truth_dict(u, z), rolls)
        m0 = _assemble(base)
        pr0 = prior_fn(u)
        npix = m0.size
        J = np.zeros((npix + pr0.size, len(FREE)))
        for j, k in enumerate(FREE):
            if k in LINEAR:                      # d model / d lnF = component image
                comp = LINEAR[k]
                dm = {c: np.zeros_like(base[c]) for c in COMPONENTS}
                dm[comp] = base[comp]
                J[:npix, j] = (_assemble(dm) * w).ravel()
                continue                          # no prior on fluxes
            h = rel_step * max(1.0, abs(v[j]))
            if v[j] + h > hi[j]:
                h = -h
            vv = v.copy()
            vv[j] += h
            uu = dict(zip(FREE, vv))
            try:
                new = render_components(to_truth_dict(uu, z), rolls, which=TOUCH[k])
            except (galsim.errors.GalSimFFTSizeWarning, galsim.errors.GalSimError, MemoryError, ValueError):
                continue                          # leave the column at zero for this step
            c = dict(base)
            c.update(new)
            J[:npix, j] = ((_assemble(c) - m0) * w).ravel() / h
            J[npix:, j] = (prior_fn(uu) - pr0) / h
        return J
    return jac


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


def _worker_init(psf_table, opts=None, conv=None):
    warnings.simplefilter("error", galsim.errors.GalSimFFTSizeWarning)
    if opts:                    # pass speed options explicitly (workers may be spawned, not forked)
        OPTS.update(opts)
    if conv:
        FW.CONV.update(conv)
    FW.load_psf_table(psf_table)


COV_STEP = dict(gp=0.01, gx=0.01, cosi=0.01, theta=0.01, v0=5.0, disp=2.0)   # central-difference steps


def make_resid(row, x, var, rolls):
    """weighted residual vector (pixels + priors) as a function of the FREE parameter vector."""
    z = float(row["truth.z"])
    w = 1.0 / np.sqrt(np.clip(var, 1e-12, None))
    mu = dict(lnv=float(row["prior.vel.vcirc.loc"]), disp=float(row["prior.Halpha.dispersion.loc"]))
    priors = [("lnv", mu["lnv"], 0.1128), ("lnhr", HR_LOC, 0.322), ("disp", mu["disp"], 11.3),
              ("x_img", 0, 0.11), ("y_img", 0, 0.11), ("x_158", 0, 0.11), ("y_158", 0, 0.11), ("x_ha", 0, 0.11), ("y_ha", 0, 0.11),
              ("x_c", 0, 0.11), ("y_c", 0, 0.11), ("gp", 0, SHEAR_PRIOR), ("gx", 0, SHEAR_PRIOR)]
    bad = np.full(x.size + len(priors) + 1, 1e3)

    def resid(v):
        u = dict(zip(FREE, v))
        if u["gp"] ** 2 + u["gx"] ** 2 > 0.8:
            return bad
        try:
            mod = render(to_truth_dict(u, z), rolls)
        except (galsim.errors.GalSimFFTSizeWarning, galsim.errors.GalSimError, MemoryError, ValueError):
            return bad                      # oversized FFT or invalid profile: reject this step
        pr = [(u[k] - m_) / s for k, m_, s in priors] + [(u["lnrv"] - (u["lnr_img"] - 0.693)) / 0.69]
        return np.concatenate([((mod - x) * w).ravel(), pr])
    return resid, mu, w


def shear_cov(resid, v):
    """(g+, gx) covariance from a central-difference Gauss-Newton Hessian at v (incl. priors).
    least_squares' own returned Jacobian under-estimated the shear errors by up to ~100x for
    some galaxies, so the covariance is always recomputed here."""
    J = []
    for j, k in enumerate(FREE):
        h = COV_STEP.get(k, 0.02 if k.startswith("ln") else 0.005)
        lo_, hi_ = BOUNDS.get(k, (-np.inf, np.inf))
        a, b = min(v[j] + h, hi_), max(v[j] - h, lo_)          # stay inside the bounds
        e1, e2 = v.copy(), v.copy()
        e1[j], e2[j] = a, b
        J.append((resid(e1) - resid(e2)) / (a - b))
    J = np.array(J).T
    try:
        return np.linalg.inv(J.T @ J)[:2, :2]
    except np.linalg.LinAlgError:
        return np.full((2, 2), np.nan)


def recov_one(args):
    """recompute the covariance of an existing fit (no refitting)."""
    warnings.simplefilter("error", galsim.errors.GalSimFFTSizeWarning)
    row, x, var, rolls, est = args
    resid, _, _ = make_resid(row, x, var, rolls)
    return shear_cov(resid, np.asarray(est, float))


OPTS = dict(ftol=1e-8, xtol=1e-8, max_nfev=None, starts="all", diff_step=1e-3, jac="2-point")
# jac: "2-point" = scipy forward differences re-rendering everything (original);
#      "struct"  = same forward differences, but only the touched components are re-rendered and the
#                  flux columns are exact (make_struct_jac): about 2-3x fewer render-seconds per Jacobian
# starts: "all"  = optimise from every start (default);
#         "best" = only optimise the start with the lowest initial chi2 (fast, but picked the wrong
#                  velocity branch for 1 of 12 benchmark galaxies -- not recommended);
#         "race" = a short run (race_nfev evaluations) from every start, then continue the best one.


def fit_one(args):
    warnings.simplefilter("error", galsim.errors.GalSimFFTSizeWarning)
    row, x, var, rolls, init = args
    z = float(row["truth.z"])
    w = 1.0 / np.sqrt(np.clip(var, 1e-12, None))
    # prior.vel.vcirc.loc is already ln(v_circ / km s^-1) (TF mean); dispersion loc is in km/s
    mu = dict(lnv=float(row["prior.vel.vcirc.loc"]), disp=float(row["prior.Halpha.dispersion.loc"]))
    sig = np.sqrt(np.median(var.reshape(6, -1), 1))
    img = x[0] / sig[0] + x[1] / sig[1]
    cx, cy, pa, q, size, _ = moments(img)
    cx129, cy129 = moments(x[0] / sig[0])[:2]
    cx158, cy158 = moments(x[1] / sig[1])[:2]
    hr = math.exp(HR_LOC)
    c0 = math.sqrt(max(min((q * q - hr * hr) / (1 - hr * hr), 0.9), 0.05 ** 2))
    r0 = max(size * PIXS / 1.6, 0.06)
    # NOTE: forward.py's pixel/array convention -- check that (cx - 15.5) * PIX matches truth x0 on a few rows
    u0 = dict(gp=0.0, gx=0.0, cosi=c0, theta=pa, lnr_img=math.log(r0), lnr_ha=math.log(r0) + 0.12,
              x_img=(cx129 - 15.5) * PIXS, y_img=(cy129 - 15.5) * PIXS,
              x_158=(cx158 - 15.5) * PIXS, y_158=(cy158 - 15.5) * PIXS,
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
              ("x_img", 0, 0.11), ("y_img", 0, 0.11), ("x_158", 0, 0.11), ("y_158", 0, 0.11), ("x_ha", 0, 0.11), ("y_ha", 0, 0.11),
              ("x_c", 0, 0.11), ("y_c", 0, 0.11), ("gp", 0, SHEAR_PRIOR), ("gx", 0, SHEAR_PRIOR)]
    bad = np.full(x.size + len(priors) + 1, 1e3)

    def resid(v):
        u = dict(zip(FREE, v))
        if u["gp"] ** 2 + u["gx"] ** 2 > 0.8:
            return bad
        try:
            mod = render(to_truth_dict(u, z), rolls)
        except (galsim.errors.GalSimFFTSizeWarning, galsim.errors.GalSimError, MemoryError, ValueError):
            return bad                      # oversized FFT or invalid profile: reject this step
        pr = [(u[k] - m_) / s for k, m_, s in priors] + [(u["lnrv"] - (u["lnr_img"] - 0.693)) / 0.69]
        return np.concatenate([((mod - x) * w).ravel(), pr])

    def prior_fn(u):
        return np.array([(u[k] - m_) / s for k, m_, s in priors] + [(u["lnrv"] - (u["lnr_img"] - 0.693)) / 0.69])

    scale = np.array([STEP.get(k, 0.01) * 5 for k in FREE])
    lo = np.array([BOUNDS.get(k, (-np.inf, np.inf))[0] for k in FREE])
    hi = np.array([BOUNDS.get(k, (-np.inf, np.inf))[1] for k in FREE])
    pad = np.where(np.isfinite(hi - lo), 1e-3 * (hi - lo), 0.0)
    starts = (0.0, math.pi) + ((math.pi / 2, -math.pi / 2) if q > 0.75 else ())
    v0s = [np.clip(np.array([u0[k] + (dth if k == "theta" else 0.0) for k in FREE]), lo + pad, hi - pad)
           for dth in starts]
    if OPTS["starts"] == "best" and len(v0s) > 1:
        c0s = [np.sum(resid(v) ** 2) for v in v0s]
        v0s = [v0s[int(np.argmin(c0s))]]
    elif OPTS["starts"] == "race" and len(v0s) > 1:
        # short run from every start, then continue only the best one to convergence
        jac0 = (make_struct_jac(z, rolls, w, prior_fn, lo, hi, OPTS["diff_step"])
                if OPTS.get("jac") == "struct" else "2-point")
        short = [least_squares(resid, v, jac=jac0, bounds=(lo, hi), x_scale=scale, diff_step=OPTS["diff_step"],
                               max_nfev=OPTS.get("race_nfev", 4), ftol=OPTS["ftol"], xtol=OPTS["xtol"]) for v in v0s]
        v0s = [np.clip(min(short, key=lambda r_: r_.cost).x, lo + pad, hi - pad)]
    best = None
    nfev = njev = 0
    for v0 in v0s:
        jac = (make_struct_jac(z, rolls, w, prior_fn, lo, hi, OPTS["diff_step"])
               if OPTS.get("jac") == "struct" else "2-point")
        r = least_squares(resid, v0, jac=jac, bounds=(lo, hi), x_scale=scale, diff_step=OPTS["diff_step"],
                          max_nfev=OPTS["max_nfev"] or MAX_NFEV, ftol=OPTS["ftol"], xtol=OPTS["xtol"])
        nfev += r.nfev
        njev += (r.njev or 0)
        if best is None or r.cost < best.cost:
            best = r
    fit_one.last_counts = (nfev, njev)
    cov = shear_cov(resid, best.x)          # central differences; see shear_cov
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
    ap.add_argument("--recov", default=None,
                    help="existing merged fit file: only recompute each galaxy's covariance at its fitted "
                         "parameters (central differences, ~5 s/galaxy) and write --out; no refitting")
    ap.add_argument("--shard", type=int, default=0, help="this job's shard (0-based), for job arrays")
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--check_truth", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="speed preset: structured Jacobian, fast imaging renders, tol 1e-5, and 'race' starts "
                         "(a short run from every start, then only the best is continued): about 5x faster "
                         "with the same answers (benchmark in results_x10/fastfit)")
    ap.add_argument("--jac", choices=["2-point", "struct"], default=None)
    ap.add_argument("--tol", type=float, default=None, help="ftol = xtol for least_squares (default 1e-8)")
    ap.add_argument("--starts", choices=["all", "best", "race"], default=None)
    ap.add_argument("--img_fast", action="store_true")
    ap.add_argument("--skip_cosi_below", type=float, default=0.0,
                    help="don't fit galaxies whose --init_pred cos i is below this: the hybrid uses the network "
                         "for them anyway (run hybrid.py with --net_fallback)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.fast:
        OPTS.update(jac="struct", ftol=1e-5, xtol=1e-5, starts="race")
        FW.CONV["img_fast"] = True
    if a.jac:
        OPTS["jac"] = a.jac
    if a.tol:
        OPTS.update(ftol=a.tol, xtol=a.tol)
    if a.starts:
        OPTS["starts"] = a.starts
    if a.img_fast:
        FW.CONV["img_fast"] = True
    FW.load_psf_table(a.psf_table)
    t, noisy, clean, var, sig, rolls = C.load(a.data)
    if a.recov:
        R = dict(np.load(a.recov))
        sel = np.array_split(np.arange(len(R["idx"])), a.n_shards)[a.shard]
        jobs = [(t.iloc[int(R["idx"][k])].to_dict(), noisy[int(R["idx"][k])].astype(np.float64),
                 var[int(R["idx"][k])].astype(np.float64), list(rolls), R["est"][k]) for k in sel]
        t0 = time.time()
        with Pool(a.procs, initializer=_worker_init, initargs=(a.psf_table, dict(OPTS), dict(FW.CONV))) as pool:
            covs = []
            for k, c in enumerate(pool.imap(recov_one, jobs, chunksize=1)):
                covs.append(c)
                if k % 50 == 0:
                    print(k, f"{time.time() - t0:.0f}s", flush=True)
        out = {k: v[sel] for k, v in R.items() if k not in ("prior_var", "names")}
        out["cov"] = np.array(covs)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, prior_var=R["prior_var"], names=R["names"], **out)
        print(f"wrote {a.out}: recomputed covariances for {len(sel)} fits")
        return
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
    if a.skip_cosi_below > 0:
        keep = [k for k, ini in enumerate(inits) if ini is None or ini.get("cosi", 1.0) >= a.skip_cosi_below]
        print(f"skipping {len(idx) - len(keep)} of {len(idx)} galaxies with network cos i < {a.skip_cosi_below}",
              flush=True)
        idx, inits = idx[keep], [inits[k] for k in keep]
    jobs = [(t.iloc[i].to_dict(), noisy[i].astype(np.float64), var[i].astype(np.float64), list(rolls), ini)
            for i, ini in zip(idx, inits)]
    t0 = time.time()
    with Pool(a.procs, initializer=_worker_init, initargs=(a.psf_table, dict(OPTS), dict(FW.CONV))) as pool:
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
