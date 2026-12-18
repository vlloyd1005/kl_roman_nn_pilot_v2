#!/usr/bin/env python3
"""Shear-response calibration of likelihoods, as a function of OBSERVED quantities.

For galaxies passing the reporting cut (predicted sin i < 0.7), fit on a calibration set
    g_lik = (1 + m) g_true + c        (weighted by 1/sigma^2, per component)
in cells of three OBSERVED quantities (quantile cells of the calibration set):
    image ellipticity e (moments of the noisy stamp)                    --ne
    the router's predicted cos i                                         --nc
    axis disagreement |PA_image - PA_predicted| (PA_predicted from the
    frozen --axis_ckpt, e.g. N4, run on the observed stamps + scalars)   --na
then correct every likelihood in an application set:
    g_cal = (g_lik - c) / (1 + m),    Lambda_cal = R Lambda R,   R = diag(1 + m).
With --stack N, the error bars of the calibrated galaxies are also widened by one global factor so that
N-stacks have whitened pull std 1 (measured out-of-fold: the cells are fitted on half of the calibration
set and applied to the other half, twice); --no_inflate turns this off.  Single galaxies then come out
somewhat conservative (pull < 1), because the excess scatter only appears once galaxies are stacked.
With --stack N, a final global factor is fitted so that stacks of N galaxies (grouped by nearest true
shear, averaged over --stack_reps regroupings of the calibration set) are unbiased after the per-cell
correction: per-galaxy calibration alone over-corrects stacks, because stacking already removes part
of the bias.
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
from plot_lik import lik_set, marg_sigma, groups_by_truth, stack, lin_fit, pull_std
from predict_cosi import load_model
from score import load_pred


def image_and_axis(data, idx, sig_ckpt, axis_ckpt):
    """Image ellipticity, image PA and (if axis_ckpt) the frozen model's predicted PA, all from the
    stored noisy stamps and observed scalars.  Returns e, |PA_image - PA_pred| in degrees (or None)."""
    t, noisy, *_ = C.load(data)
    sig = torch.tensor(np.asarray(torch.load(sig_ckpt, weights_only=False, map_location="cpu")["sig"],
                                  np.float32)).view(1, 6, 1, 1)
    if axis_ckpt:
        m0, pre0, sm0, ss0 = load_model(axis_ckpt)
        S = ((C.scalars(t) - sm0) / ss0).astype(np.float32)
    e, dpa = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            b = idx[i:i + 512]
            x = torch.from_numpy(np.asarray(noisy[b]))
            pa, ee, _, _ = moments_pa(((x / sig)[:, 0] + (x / sig)[:, 1]).clamp_min(0))
            e.append(ee.numpy())
            if axis_ckpt:
                xin, ang = pre0(x)
                _, _, aux = m0(xin, torch.cat([torch.from_numpy(S[b]), ang], 1))
                th = 0.5 * torch.atan2(aux[:, 2], aux[:, 1])
                dpa.append(np.degrees(np.abs(0.5 * np.angle(np.exp(2j * (pa - th).numpy())))))
    return np.concatenate(e), (np.concatenate(dpa) if axis_ckpt else None)


def quantile_edges(v, n):
    q = np.quantile(v, np.linspace(0, 1, n + 1))
    q[[0, -1]] = -np.inf, np.inf
    return q


def cells(vals, edges):
    """Flattened cell index over several variables, each binned by its own edges."""
    k = np.zeros(len(vals[0]), int)
    for v, ed in zip(vals, edges):
        k = k * (len(ed) - 1) + np.clip(np.searchsorted(ed, v, side="right") - 1, 0, len(ed) - 2)
    return k


def stack_pull(g, Lam, true, post, N, reps, seed):
    """Whitened pull std of N-galaxy stacks (should be 1), pooled over `reps` regroupings."""
    rng = np.random.default_rng(seed + 1)
    d = dict(g=g, Lam=Lam, true=true, post=post)
    est, ref, L = [], [], []
    for _ in range(reps):
        gs, Ls, rf, _ = stack(d, groups_by_truth(true, N, rng))
        est.append(gs); ref.append(rf); L.append(Ls)
    return pull_std(np.concatenate(est), np.concatenate(L), np.concatenate(ref))[0]


def stack_factor(g, Lam, true, post, N, reps, comps, seed):
    """Residual (m, c) of N-galaxy stacks, pooled over `reps` regroupings."""
    rng = np.random.default_rng(seed)
    d = dict(g=g, Lam=Lam, true=true, post=post)
    est, ref, w = [], [], []
    for _ in range(reps):
        gs, Ls, rf, _ = stack(d, groups_by_truth(true, N, rng))
        Ci = np.linalg.pinv(Ls, hermitian=True)
        est.append(gs); ref.append(rf); w.append(1 / np.stack([Ci[:, 0, 0], Ci[:, 1, 1]], 1))
    m, c = lin_fit(np.concatenate(est), np.concatenate(ref), np.concatenate(w))
    keep = np.isin(np.arange(2), comps)
    return np.where(keep, m, 0.0), np.where(keep, c, 0.0)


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
    ap.add_argument("--nc", type=int, default=1, help="cells in predicted cos i (quantiles of the fit set)")
    ap.add_argument("--na", type=int, default=3, help="cells in axis disagreement |PA_image - PA_pred| (0 = off)")
    ap.add_argument("--axis_ckpt", default="models/shearnet_N4_nll.pth", help="frozen model whose aux head predicts PA")
    ap.add_argument("--stack", type=int, default=0, help="also make N-galaxy stacks unbiased (e.g. 4); 0 = off")
    ap.add_argument("--stack_reps", type=int, default=50)
    ap.add_argument("--no_inflate", action="store_true", help="with --stack: do not widen error bars to stack pull 1")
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
    axis = a.axis_ckpt if a.na else None
    eF, dF = image_and_axis(a.data, F["idx"], a.sig_ckpt, axis)
    eA, dA = (eF, dF) if a.fit == a.apply else image_and_axis(a.data, A["idx"], a.sig_ckpt, axis)
    cF, cA = np.clip(rawF["cosi"], 0, 1), np.clip(rawA["cosi"], 0, 1)
    names, vF, vA, ns = ["image e", "pred. cos i"], [eF, cF], [eA, cA], [a.ne, a.nc]
    if axis:
        names.append("axis disagreement"); vF.append(dF); vA.append(dA); ns.append(a.na)
    edges = [quantile_edges(v[cutF], n) for v, n in zip(vF, ns)]
    nC = int(np.prod(ns))
    cellF, cellA = cells(vF, edges), cells(vA, edges)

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
    ms, cs = np.zeros(2), np.zeros(2)
    if a.stack:
        # residual bias of N-stacks of the calibrated FIT set -> one global extra correction
        gF, LF = apply_cal(F["g"][cutF], F["Lam"][cutF], m[cellF[cutF]], c[cellF[cutF]])
        ms, cs = stack_factor(gF, LF, F["true"][cutF], F["post"][cutF], a.stack, a.stack_reps, comps, a.seed)
        # g2 = ((g - c)/(1+m) - cs)/(1+ms) = (g - [c + cs(1+m)]) / [(1+m)(1+ms)]
        c_gal[rows] = c_gal[rows] + cs * (1 + m_gal[rows])
        m_gal[rows] = (1 + m_gal[rows]) * (1 + ms) - 1
        g_cal, Lam_cal = apply_cal(A["g"], A["Lam"], m_gal, c_gal)
        print(f"stack-{a.stack} residual after per-cell calibration (fit set): m {ms.round(4).tolist()}, "
              f"c {cs.round(5).tolist()} -> folded into the correction")
        if not a.no_inflate:
            # out-of-fold calibrated fit-set galaxies (2 folds), then the pull of their N-stacks
            rF = np.flatnonzero(cutF)
            fold = np.random.default_rng(a.seed + 7).integers(0, 2, len(rF))
            gO, LO = np.empty((len(rF), 2)), np.empty((len(rF), 2, 2))
            for k in range(2):
                tr, te_ = rF[fold != k], fold == k
                mk, ck, _ = fit_cells(F["g"][tr], F["true"][tr], F["Lam"][tr], cellF[tr], nC, comps)
                rr = rF[te_]
                M = (1 + mk[cellF[rr]]) * (1 + ms) - 1
                Cc = ck[cellF[rr]] + cs * (1 + mk[cellF[rr]])
                gO[te_], LO[te_] = apply_cal(F["g"][rr], F["Lam"][rr], M, Cc)
            infl = max(stack_pull(gO, LO, F["true"][rF], F["post"][rF], a.stack, a.stack_reps, a.seed), 1.0)
            Lam_cal[rows] = Lam_cal[rows] / infl ** 2
            print(f"stack-{a.stack} pull (out-of-fold, fit set) {infl:.3f} -> calibrated error bars x {infl:.3f}")
    pred, cov = to_posterior(g_cal, Lam_cal, pv)
    keep = ~cutA                                  # outside the cut: copy the original posterior through
    pred[keep], cov[keep] = rawA["pred"][keep], rawA["cov"][keep]
    out = {k: rawA[k] for k in rawA.files}
    out.update(pred=pred, cov=cov, sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)),
               calibrated=cutA, m_applied=m_gal, c_applied=c_gal)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)

    report = dict(fit=a.fit, apply=a.apply, crossfit=a.crossfit, comp=a.comp, stack=a.stack,
                  error_inflation=(float(infl) if a.stack and not a.no_inflate else 1.0),
                  stack_m=ms.tolist(), stack_c=cs.tolist(),
                  variables=names, edges=[ed[1:-1].tolist() for ed in edges],
                  cells=[dict(cell=k, n_fit=int(n[k]), m_gp=round(float(m[k, 0]), 4), c_gp=round(float(c[k, 0]), 5),
                              m_gx=round(float(m[k, 1]), 4)) for k in range(nC)])
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(f"calibrated {cutA.sum()} of {len(cutA)} galaxies (predicted sin i < {a.sini_cut}); cells "
          f"({' x '.join(f'{n} [{k}]' for n, k in zip(names, ns))}), fitted on {cutF.sum()}:")
    for d in report["cells"]:
        print(f"  cell {d['cell']}: n {d['n_fit']:3d}  g+ m {d['m_gp']:+.3f} c {d['c_gp']:+.4f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
