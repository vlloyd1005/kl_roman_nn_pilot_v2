#!/usr/bin/env python3
"""Shear-response calibration of likelihoods, as a function of OBSERVED quantities.

For galaxies passing the reporting cut (predicted sin i < 0.7), fit on a calibration set
    g_lik = (1 + m) g_true + c        (weighted by 1/sigma^2, per component)
in cells of (image ellipticity e measured from the noisy stamp) x (router's predicted cos i),
then correct every likelihood in an application set:
    g_cal = (g_lik - c) / (1 + m),    Lambda_cal = R Lambda R,   R = diag(1 + m).
The output is written back in posterior form (training prior re-applied) so score.py, plot_lik.py
and plot_pred_cosi.py read it unchanged; galaxies outside the cut are copied through.

This adds no information: it removes the average response bias, assuming the simulations
(here: the validation split) respond like real galaxies.  Fit on the VALIDATION predictions and
apply to TEST:

    python calibrate_response.py --fit $RUNS/X/pred_val_all.npz --apply $RUNS/X/pred_test_all.npz \
        --data $DATA --out $RUNS/X/pred_test_cal.npz

With no validation file, --fit == --apply and --crossfit K fits each galaxy's correction on the
other folds (grouped by galaxy row), which is honest but noisier.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import common as C
from canon import moments_pa
from plot_lik import lik_set, marg_sigma
from score import load_pred


def image_e(data, idx, sig_ckpt):
    t, noisy, *_ = C.load(data)
    sig = torch.tensor(np.asarray(torch.load(sig_ckpt, weights_only=False, map_location="cpu")["sig"],
                                  np.float32)).view(1, 6, 1, 1)
    e = []
    for i in range(0, len(idx), 512):
        x = torch.from_numpy(np.asarray(noisy[idx[i:i + 512]])) / sig
        e.append(moments_pa((x[:, 0] + x[:, 1]).clamp_min(0))[1].numpy())
    return np.concatenate(e)


def cells(e, c, e_edges, c_edges):
    ie = np.clip(np.searchsorted(e_edges, e, side="right") - 1, 0, len(e_edges) - 2)
    ic = np.clip(np.searchsorted(c_edges, c, side="right") - 1, 0, len(c_edges) - 2)
    return ie * (len(c_edges) - 1) + ic


def fit_cells(g, true, Lam, cell, n_cells, comps, min_n=20, min_resp=0.3):
    s = marg_sigma(Lam)
    m = np.zeros((n_cells, 2))
    c = np.zeros((n_cells, 2))
    n = np.bincount(cell, minlength=n_cells)
    for k in range(n_cells):
        sel = cell == k
        if sel.sum() < min_n:
            sel = np.ones(len(cell), bool)          # too few: fall back to the pooled fit
        for j in comps:
            w = np.where(np.isfinite(s[sel, j]), 1 / s[sel, j] ** 2, 0)
            A = np.vstack([true[sel, j], np.ones(sel.sum())]).T
            sw = np.sqrt(w)
            (slope, icpt), *_ = np.linalg.lstsq(A * sw[:, None], g[sel, j] * sw, rcond=None)
            m[k, j] = max(slope, min_resp) - 1
            c[k, j] = icpt
    return m, c, n


def apply_cal(g, Lam, m, c):
    R = 1 + m                                    # (n,2)
    g_cal = (g - c) / R
    Lam_cal = Lam * R[:, :, None] * R[:, None, :]
    return g_cal, Lam_cal


def to_posterior(g, Lam, prior_var):
    P = Lam + np.eye(2)[None] / prior_var
    cov = np.linalg.inv(P)
    pred = np.einsum("nij,njk,nk->ni", cov, Lam, g)
    return pred, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="calibration predictions (validation split, full split file)")
    ap.add_argument("--apply", required=True, help="predictions to correct (test split, full split file)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sig_ckpt", default="models/shearnet_N4_nll.pth", help="any checkpoint, for sigma_bkg")
    ap.add_argument("--sini_cut", type=float, default=0.7)
    ap.add_argument("--ne", type=int, default=3, help="cells in image ellipticity (quantiles of the fit set)")
    ap.add_argument("--nc", type=int, default=2, help="cells in predicted cos i (quantiles of the fit set)")
    ap.add_argument("--comp", choices=["gp", "both"], default="gp", help="calibrate g+ only (default) or g+ and gx")
    ap.add_argument("--crossfit", type=int, default=0, help="K folds when --fit is the same file as --apply")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    comps = [0] if a.comp == "gp" else [0, 1]

    F, A = lik_set(a.fit), lik_set(a.apply)
    rawF, rawA = np.load(a.fit), np.load(a.apply)
    pv = load_pred(a.apply)[4]
    cutF = np.sqrt(1 - np.clip(rawF["cosi"], 0, 1) ** 2) < a.sini_cut
    cutA = np.sqrt(1 - np.clip(rawA["cosi"], 0, 1) ** 2) < a.sini_cut
    eF = image_e(a.data, F["idx"], a.sig_ckpt)
    eA = eF if a.fit == a.apply else image_e(a.data, A["idx"], a.sig_ckpt)
    cF, cA = np.clip(rawF["cosi"], 0, 1), np.clip(rawA["cosi"], 0, 1)
    e_edges = np.quantile(eF[cutF], np.linspace(0, 1, a.ne + 1)); e_edges[[0, -1]] = -np.inf, np.inf
    c_edges = np.quantile(cF[cutF], np.linspace(0, 1, a.nc + 1)); c_edges[[0, -1]] = -np.inf, np.inf
    nC = a.ne * a.nc
    cellF, cellA = cells(eF, cF, e_edges, c_edges), cells(eA, cA, e_edges, c_edges)

    m_gal = np.zeros((len(A["idx"]), 2))
    c_gal = np.zeros((len(A["idx"]), 2))
    rows = np.flatnonzero(cutA)
    if a.crossfit:
        assert a.fit == a.apply, "--crossfit needs --fit == --apply"
        fold = np.random.default_rng(a.seed).integers(0, a.crossfit, len(A["idx"]))
        for k in range(a.crossfit):
            tr = cutF & (fold != k)
            m, c, _ = fit_cells(F["g"][tr], F["true"][tr], F["Lam"][tr], cellF[tr], nC, comps)
            r = rows[fold[rows] == k]
            m_gal[r], c_gal[r] = m[cellA[r]], c[cellA[r]]
        m, c, n = fit_cells(F["g"][cutF], F["true"][cutF], F["Lam"][cutF], cellF[cutF], nC, comps)  # for the report
    else:
        m, c, n = fit_cells(F["g"][cutF], F["true"][cutF], F["Lam"][cutF], cellF[cutF], nC, comps)
        m_gal[rows], c_gal[rows] = m[cellA[rows]], c[cellA[rows]]

    g_cal, Lam_cal = apply_cal(A["g"], A["Lam"], m_gal, c_gal)
    pred, cov = to_posterior(g_cal, Lam_cal, pv)
    keep = ~cutA                                  # outside the cut: copy the original posterior through
    pred[keep], cov[keep] = rawA["pred"][keep], rawA["cov"][keep]
    out = {k: rawA[k] for k in rawA.files}
    out.update(pred=pred, cov=cov, sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)),
               calibrated=cutA, m_applied=m_gal, c_applied=c_gal)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)

    report = dict(fit=a.fit, apply=a.apply, crossfit=a.crossfit, comp=a.comp,
                  e_edges=e_edges[1:-1].tolist(), cosi_edges=c_edges[1:-1].tolist(),
                  cells=[dict(cell=k, n_fit=int(n[k]), m_gp=round(float(m[k, 0]), 4), c_gp=round(float(c[k, 0]), 5),
                              m_gx=round(float(m[k, 1]), 4)) for k in range(nC)])
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(f"calibrated {cutA.sum()} of {len(cutA)} galaxies (predicted sin i < {a.sini_cut}); cells "
          f"(image e x predicted cos i), fitted on {cutF.sum()}:")
    for d in report["cells"]:
        print(f"  cell {d['cell']}: n {d['n_fit']:3d}  g+ m {d['m_gp']:+.3f} c {d['c_gp']:+.4f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
