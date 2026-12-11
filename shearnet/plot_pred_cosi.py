#!/usr/bin/env python3
"""Predicted vs true shear (likelihood, prior divided out) for g+ and gx, coloured by inclination.

Rows: one per model (e.g. N4 and the cos i-binned NB); columns: g+, gx.
By default only galaxies passing the reporting cut (predicted sin i < 0.7) are plotted:
  pred_vs_true_cosi_true_sini_cut.png   coloured by TRUE cos i
  pred_vs_true_cosi_pred_sini_cut.png   coloured by PREDICTED cos i (what real data has)
--all adds the same two figures for every test galaxy (pred_vs_true_cosi_{true,pred}_all.png).
The cut and the predicted cos i come from --cosi_from (default: the first file that has a 'cosi'
field; the NB file carries E6's), so every row shows the same galaxies.

    python plot_pred_cosi.py --pred runs/N4/aux_test.npz runs/NB/pred_test.npz --names N4 NB \
        --out results_x10/NB/figs
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from plot_lik import lik_set, subset, marg_sigma, lin_fit, pull_std, LAB


def panel(ax, x, y, s, col, lim, norm, emax=0.15, cmap="plasma"):
    cm = plt.get_cmap(cmap)
    o = np.argsort(col)                          # face-on (high cos i) drawn last, on top
    for i in o:
        if np.isfinite(s[i]) and s[i] < emax:
            ax.errorbar(x[i], np.clip(y[i], -lim, lim), yerr=s[i], fmt="none", ecolor=cm(norm(col[i])),
                        alpha=0.3, lw=0.6, zorder=1)
    sc = ax.scatter(x[o], np.clip(y[o], -lim, lim), c=col[o], cmap=cmap, norm=norm, s=9, lw=0, zorder=2)
    ax.plot([-lim, lim], [-lim, lim], color="0.4", ls="--", lw=0.8, zorder=0)
    ax.set_xlim(-0.11, 0.11)
    ax.set_ylim(-lim, lim)
    return sc


def figure(sets, names, col, col_label, out, title, lim=0.3):
    norm = Normalize(np.floor(np.min(col) * 20) / 20, 1)      # colour range = the plotted galaxies
    fig, axs = plt.subplots(len(sets), 2, figsize=(10, 4.3 * len(sets)), squeeze=False,
                            gridspec_kw=dict(hspace=0.35))
    for r, (d, nm) in enumerate(zip(sets, names)):
        s = marg_sigma(d["Lam"])
        w = np.where(np.isfinite(s), 1 / s ** 2, 0)
        m, c = lin_fit(d["g"], d["true"], w)
        pull = pull_std(d["g"], d["Lam"], d["true"])[0]
        for k in range(2):
            ax = axs[r, k]
            sc = panel(ax, d["true"][:, k], d["g"][:, k], s[:, k], col, lim, norm)
            ax.set_xlabel(f"true {LAB[k]}")
            ax.set_ylabel(f"likelihood {LAB[k]} estimate")
            ax.set_title(f"{nm}: {LAB[k]}", loc="left", fontweight="bold")
            ax.text(0.03, 0.97, f"n = {len(s)}\nweighted fit: m = {m[k]:+.3f}, c = {c[k]:+.4f}\n"
                    f"median σ = {np.nanmedian(s[:, k]):.3f}" + (f"\nwhitened pull std = {pull:.2f}" if k == 0 else ""),
                    transform=ax.transAxes, va="top", fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8))
    fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.02).set_label(col_label)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.005, "Likelihoods only (training prior divided out, never added back). Galaxy frame. "
             "Error bars where σ < 0.15; points beyond the axes pinned to the edge. m: est − true = m·true + c, "
             "weighted by 1/σ².", fontsize=8, color="0.35")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="prediction files (same test rows)")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--cosi_from", default=None, help="file whose 'cosi' gives the predicted cos i (default: last with one)")
    ap.add_argument("--data", default=None, help="data dir for the true cos i if no file has 'cosi_true'")
    ap.add_argument("--sini_cut", type=float, default=0.7)
    ap.add_argument("--all", action="store_true", help="also plot every test galaxy (no inclination cut)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = [dict(np.load(p)) for p in a.pred]
    sets = [lik_set(p) for p in a.pred]
    idx = sets[0]["idx"]
    for d in sets[1:]:
        assert np.array_equal(d["idx"], idx), "files cover different rows / order"
    src = np.load(a.cosi_from) if a.cosi_from else next(r for r in reversed(raw) if "cosi" in r)
    cosi_pred = np.clip(src["cosi"], 0, 1)
    ct = next((r["cosi_true"] for r in raw if "cosi_true" in r), None)
    if ct is None:
        import common as C
        ct = C.load(a.data)[0]["truth.cosi"].to_numpy()[idx]
    cut = np.sqrt(1 - cosi_pred ** 2) < a.sini_cut
    print(f"{len(idx)} galaxies; predicted sin i < {a.sini_cut}: {cut.sum()} ({cut.mean():.0%})")

    cases = [("sini_cut", cut, f"predicted sin i < {a.sini_cut} ({cut.sum()} galaxies)")]
    if a.all:
        cases.append(("all", np.ones(len(idx), bool), f"all {len(idx)} test galaxies"))
    for tag, m, what in cases:
        sub = [subset(d, m) for d in sets]
        figure(sub, a.names, ct[m], "true cos i  (1 = face-on)", out / f"pred_vs_true_cosi_true_{tag}.png",
               f"Likelihood shear estimate vs truth, {what}, coloured by TRUE inclination")
        figure(sub, a.names, cosi_pred[m], "predicted cos i (router)", out / f"pred_vs_true_cosi_pred_{tag}.png",
               f"Likelihood shear estimate vs truth, {what}, coloured by PREDICTED inclination")
    print("wrote", out)


if __name__ == "__main__":
    main()
