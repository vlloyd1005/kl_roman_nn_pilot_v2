"""Performance figures for the x10 shear estimators.

    python plot_perf.py --net runs/N4/aux_test.npz --hyb runs/hybrid/pred_test.npz \
        --fisher runs/fisher/fisher_test.npz --data data/v3 --out figs/test

Inputs are prediction files in the score.py format (idx, pred, cov, true[, prior_var]) and a
per-galaxy Fisher file (idx, cov) from fisher_rows.py.  Every estimate is first converted from
a posterior to a likelihood (score.likelihoods), i.e. the prior is removed, so points scatter
around the 1:1 line and the error bars are the information each galaxy actually carries.
Sky frame uses the TRUE position angle, like score.py (see the deployment caveat in the docs).
"""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from score import load_pred, likelihoods, rot2, sky_metrics

SN = 0.26
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


POSTERIOR = False          # --posterior: plot the raw posterior means/covariances instead
SKY_NOTE = "rotated with the true θ"


def lik(path, prior_var=None):
    idx, pred, cov, true, pv = load_pred(path)
    if POSTERIOR:
        g, Lam = pred.copy(), np.linalg.inv(cov)
    else:
        g, Lam = likelihoods(pred, cov, pv if prior_var is None else prior_var)
    # marginal likelihood sigma per component (inf where a direction carries no information)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.linalg.pinv(Lam, hermitian=True)
        info = np.trace(Lam, axis1=1, axis2=2)
        s = np.sqrt(np.stack([C[:, 0, 0], C[:, 1, 1]], 1))
        s[np.linalg.det(Lam) < 1e-12] = np.inf
    return dict(idx=idx, g=g, Lam=Lam, sig=s, true=true, info=info, pred=pred, cov=cov, pv=np.full(len(idx), pv))


def align(*ds):
    common = ds[0]["idx"]
    for d in ds[1:]:
        common = np.intersect1d(common, d["idx"])
    out = []
    for d in ds:
        pos = {v: i for i, v in enumerate(d["idx"])}
        sel = np.array([pos[v] for v in common])
        out.append({k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(d["idx"]) else v) for k, v in d.items()})
    return out


def binned(x, y, w, nb=8):
    q = np.quantile(x, np.linspace(0, 1, nb + 1))
    xs, ys, es = [], [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (x >= lo) & (x <= hi) & np.isfinite(w) & (w > 0)
        if m.sum() < 10:
            continue
        ww = w[m]
        mu = np.sum(ww * y[m]) / ww.sum()
        # error of the weighted mean from the actual scatter
        e = math.sqrt(np.sum(ww ** 2 * (y[m] - mu) ** 2)) / ww.sum()
        xs.append(np.mean(x[m])); ys.append(mu); es.append(e)
    return np.array(xs), np.array(ys), np.array(es)


def scatter_panel(ax, true, est, sig, col, norm, lim, label, cmap="viridis", emax=0.1):
    o = np.argsort(-col)                         # least informative first, best on top
    fin = np.isfinite(sig)
    for i in o:
        if not fin[i] or sig[i] > emax:
            continue
        ax.errorbar(true[i], np.clip(est[i], -lim, lim), yerr=min(sig[i], 2 * lim), fmt="none",
                    ecolor=plt.get_cmap(cmap)(norm(col[i])), alpha=0.25, lw=0.6, zorder=1)
    sc = ax.scatter(true[o][fin[o]], np.clip(est[o], -lim, lim)[fin[o]], c=col[o][fin[o]], cmap=cmap,
                    norm=norm, s=7, lw=0, zorder=2)
    w = np.where(fin, 1 / sig ** 2, 0)
    bx, by, be = binned(true, est, w)
    ax.errorbar(bx, by, yerr=be, fmt="o", color="k", ms=4, lw=1.2, zorder=3, label="inverse-variance\nweighted mean")
    ax.plot([-lim, lim], [-lim, lim], color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(-lim * 0.6, lim * 0.6); ax.set_ylim(-lim, lim)
    ax.set_xlabel(f"true {label}"); ax.set_ylabel(f"estimated {label}")
    return sc


def fig_pred_true(ests, names, fis, frame, theta, out, lim=0.25):
    """rows = estimators, cols = 2 components; colour = Fisher sigma of that component."""
    labels = ("g+", "g×") if frame == "gal" else ("g₁", "g₂")
    if frame == "sky":
        R = rot2(theta)
        CF = R @ fis["cov"] @ R.transpose(0, 2, 1)
    else:
        CF = fis["cov"]
    sF = np.sqrt(np.stack([CF[:, 0, 0], CF[:, 1, 1]], 1))
    norm = LogNorm(vmin=np.percentile(sF, 2), vmax=np.percentile(sF, 98))
    fig, axs = plt.subplots(len(ests), 2, figsize=(10, 4.6 * len(ests)), squeeze=False,
                            gridspec_kw=dict(hspace=0.35))
    for r, (d, nm) in enumerate(zip(ests, names)):
        g, t, Lam = d["g"], d["true"], d["Lam"]
        if frame == "sky":
            g = np.einsum("nij,nj->ni", R, g); t = np.einsum("nij,nj->ni", R, t)
            Lam = R @ Lam @ R.transpose(0, 2, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            C = np.linalg.pinv(Lam, hermitian=True)
            s = np.sqrt(np.stack([C[:, 0, 0], C[:, 1, 1]], 1))
            s[np.linalg.det(Lam) < 1e-12] = np.inf
        for k in range(2):
            sc = scatter_panel(axs[r, k], t[:, k], g[:, k], s[:, k], sF[:, k], norm, lim, labels[k])
            axs[r, k].set_title(f"{nm}: {labels[k]}", loc="left", fontweight="bold")
        axs[r, 0].legend(loc="upper left", fontsize=8, frameon=False)
    cb = fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.02)
    cb.set_label("Fisher (best possible) σ of this component\n(darker = more information in the pixels)")
    fig.text(0.02, 0.005, "Error bars drawn only where the estimator's σ < 0.1 (otherwise they span the panel); "
             "estimates beyond the axes are pinned to the edge.", fontsize=8, color="0.35")
    fig.suptitle(("Galaxy frame" if frame == "gal" else f"Sky frame ({SKY_NOTE})")
                 + (": posterior means (prior included) with 1σ error bars" if POSTERIOR else
                    ": likelihood estimates (prior removed) with 1σ error bars"), x=0.02, ha="left", fontsize=12)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_efficiency(ests, names, fis, cosi, out):
    """claimed and realised sigma vs the Fisher bound, per galaxy and binned."""
    CFinv = np.linalg.inv(fis["cov"])
    sF = np.sqrt(2 / np.trace(CFinv, axis1=1, axis2=2))           # per-galaxy information sigma
    fig, axs = plt.subplots(1, len(ests) + 1, figsize=(4.4 * (len(ests) + 1), 4.2))
    lo, hi = np.percentile(sF, 0.5) / 1.5, 0.6
    for ax, d, nm in zip(axs, ests, names):
        s_claim = np.sqrt(2 / np.maximum(d["info"], 1e-30))
        sc = ax.scatter(sF, s_claim, c=cosi, cmap="coolwarm", vmin=0, vmax=1, s=6, lw=0)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="at the Fisher bound")
        ax.plot([lo, hi], [2 * lo, 2 * hi], color="0.6", lw=0.8, ls=":", label="2× the bound")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, 1.5)
        ax.set_xlabel("Fisher σ per galaxy (sky)")
        ax.set_ylabel("estimator's claimed σ")
        ax.set_title(nm, loc="left", fontweight="bold")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.colorbar(sc, ax=axs[:-1], shrink=0.8, pad=0.01).set_label("true cos i (0 = edge-on)")
    # binned realised efficiency: (Fisher sigma / realised rms error)^2 in Fisher-sigma bins
    ax = axs[-1]
    q = np.quantile(sF, np.linspace(0, 1, 9))
    evF, VF = np.linalg.eigh(fis["cov"])
    for d, nm, c in zip(ests, names, ["C0", "C3", "C2"]):
        xs, y_typ, y_w = [], [], []
        r_all = d["g"] - d["true"]
        zF = np.einsum("nji,nj->ni", VF, r_all) / np.sqrt(evF)        # residual in units of the Fisher sigma
        for a, b in zip(q[:-1], q[1:]):
            m = (sF >= a) & (sF <= b) & np.all(np.isfinite(r_all), 1)
            # (1) typical galaxy: robust spread of the residual in Fisher units -> 1/rstd^2
            zz = zF[m].ravel()
            rstd = 1.4826 * np.median(np.abs(zz - np.median(zz)))
            # (2) what the weighted average actually achieves with the estimator's own weights
            W = d["Lam"][m]; r = r_all[m]
            Wi = np.linalg.pinv(W.sum(0)); Wr = np.einsum("nij,nj->ni", W, r)
            V = Wi @ (Wr.T @ Wr) @ Wi
            s_real = math.sqrt(m.sum() * np.trace(V) / 2)
            s_fis = math.sqrt(2 / np.mean(np.trace(CFinv[m], axis1=1, axis2=2)))
            xs.append(np.median(sF[m])); y_typ.append(1 / rstd ** 2); y_w.append((s_fis / s_real) ** 2)
        ax.plot(xs, y_typ, "o-", color=c, ms=5, lw=1.6, label=nm)
        ax.plot(xs, y_w, "s:", color=c, ms=3.5, lw=1)
    ax.plot([], [], "ko-", ms=4, lw=1.6, label="typical galaxy (robust)")
    ax.plot([], [], "ks:", ms=3, lw=1, label="weighted average actually achieved")
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_ylim(0, 1.6)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.set_xlabel("Fisher σ per galaxy (bin median)")
    ax.set_ylabel("fraction of available information used\n(Fisher σ / realised σ)²")
    ax.set_title("Realised efficiency (8 bins of about 260)", loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_sky(ests, names, fis, theta, out, nshow=49, seed=1):
    R = rot2(theta)
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    # (a,b) whiskers: true vs estimated sky shear for the most informative and random galaxies
    d = ests[-1]
    g = np.einsum("nij,nj->ni", R, d["g"]); t = np.einsum("nij,nj->ni", R, d["true"])
    W = R @ d["Lam"] @ R.transpose(0, 2, 1)
    info = np.trace(W, axis1=1, axis2=2)
    rng = np.random.default_rng(seed)
    picks = [(np.argsort(-info)[:nshow], f"{names[-1]}: the {nshow} most informative galaxies"),
             (rng.choice(len(g), nshow, replace=False), f"{names[-1]}: {nshow} random galaxies")]
    k = int(math.sqrt(nshow))
    scale = 4.0                                   # stick length per unit shear, in grid cells
    for j, (sel, ttl) in enumerate(picks):
        ax = fig.add_subplot(gs[0, j])
        for n, i in enumerate(sel):
            x0, y0 = n % k, n // k
            for gg, col, lw in ((t[i], "0.55", 4.0), (g[i], "C3", 1.6)):
                amp = min(math.hypot(*gg), 0.2); ph = 0.5 * math.atan2(gg[1], gg[0])
                dx, dy = 0.5 * scale * amp * math.cos(ph), 0.5 * scale * amp * math.sin(ph)
                ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], color=col, lw=lw, solid_capstyle="round")
            ax.text(x0, y0 - 0.42, f"{math.sqrt(2 / info[i]):.3f}", ha="center", fontsize=6, color="0.35")
        ax.set_xlim(-0.6, k - 0.4); ax.set_ylim(-0.6, k - 0.4); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(ttl + "\n(number under each stick = the estimate's claimed sky σ)", loc="left", fontsize=10, fontweight="bold")
    ax.plot([], [], color="0.55", lw=4, label="true sky shear"); ax.plot([], [], color="C3", lw=1.6, label="estimate")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.02), ncol=2, fontsize=8, frameon=False)

    # (c) shape-noise-equivalent galaxies, cumulative
    ax = fig.add_subplot(gs[0, 2])
    CFinv = np.linalg.inv(fis["cov"])
    for lab, inf_, c in [("Fisher bound", np.trace(CFinv, axis1=1, axis2=2), "k")] + \
            [(nm, e["info"], col) for e, nm, col in zip(ests, names, ["C0", "C3"])]:
        o = np.sort(inf_)[::-1]
        neq = np.cumsum(o) / 2 * SN ** 2                       # equivalent number of shape-noise galaxies
        ax.plot(np.arange(1, len(o) + 1), neq, color=c, label=lab, lw=1.6 if c != "k" else 1.0,
                ls="-" if c != "k" else "--")
    ax.plot([1, len(o)], [1, len(o)], color="0.6", lw=0.8, ls=":", label="shape noise only (1 per galaxy)")
    for e, nm, c in zip(ests, names, ["C0", "C3"]):
        sm = sky_metrics(e["pred"], e["cov"], e["true"], theta, e["pv"][0])
        n_real = len(theta) * (SN / sm["sig_sky_eff"]) ** 2
        ax.plot([len(theta)], [n_real], marker="*", ms=13, color=c, ls="none",
                label=f"{nm}: realised total ({n_real:,.0f})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of galaxies, most informative first")
    ax.set_ylabel("equivalent number of shape-noise-limited galaxies")
    ax.set_title("Where the information is (lines: claimed; stars: realised)", loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    # (d,e) shear response: weighted mean estimate in bins of true g1, g2 (GLS with full W)
    for k2, lab in enumerate(("g₁", "g₂")):
        ax = fig.add_subplot(gs[1, k2])
        for e, nm, c, off in zip(ests, names, ["C0", "C3"], (-0.0008, 0.0008)):
            gg = np.einsum("nij,nj->ni", R, e["g"]); tt = np.einsum("nij,nj->ni", R, e["true"])
            WW = R @ e["Lam"] @ R.transpose(0, 2, 1)
            q = np.quantile(tt[:, k2], np.linspace(0, 1, 9))
            xs, ys, es = [], [], []
            for a, b in zip(q[:-1], q[1:]):
                m = (tt[:, k2] >= a) & (tt[:, k2] <= b)
                Ws = WW[m].sum(0); Wi = np.linalg.inv(Ws)
                mu = Wi @ np.einsum("nij,nj->i", WW[m], gg[m])
                Wr = np.einsum("nij,nj->ni", WW[m], gg[m] - mu)
                V = Wi @ (Wr.T @ Wr) @ Wi
                xs.append(tt[m, k2].mean()); ys.append(mu[k2]); es.append(math.sqrt(V[k2, k2]))
            ax.errorbar(np.array(xs) + off, ys, yerr=es, fmt="o-", color=c, ms=4, label=nm, capsize=2)
        lo = min(xs) * 1.1
        ax.plot([lo, -lo], [lo, -lo], "k--", lw=0.8, label="perfect (m = c = 0)")
        ax.set_xlabel(f"true {lab} (bin mean)"); ax.set_ylabel(f"weighted mean estimated {lab}")
        ax.set_title(f"Shear response, {lab}: about 260 galaxies per bin", loc="left", fontweight="bold")
        ax.legend(fontsize=8, frameon=False)
    # (f) sky pulls
    ax = fig.add_subplot(gs[1, 2])
    bins = np.linspace(-5, 5, 61); xx = np.linspace(-5, 5, 200)
    for e, nm, c in zip(ests, names, ["C0", "C3"]):
        gg = np.einsum("nij,nj->ni", R, e["g"]); tt = np.einsum("nij,nj->ni", R, e["true"])
        WW = R @ e["Lam"] @ R.transpose(0, 2, 1)
        ev, V = np.linalg.eigh(WW)
        ok = ev.min(1) > 1e-6 * ev.max(1)                    # both directions informative
        # whitened residual Lam^(1/2) r ~ N(0, I) if the error bars are right
        z = np.einsum("nji,nj->ni", V[ok], gg[ok] - tt[ok]) * np.sqrt(ev[ok])
        z = z.ravel()
        ax.hist(np.clip(z, -5, 5), bins, density=True, histtype="step", color=c, lw=1.4,
                label=f"{nm} (std {z.std():.2f}, |z|>4: {np.mean(np.abs(z) > 4) * 100:.1f}%)")
    ax.plot(xx, np.exp(-xx ** 2 / 2) / math.sqrt(2 * math.pi), "k--", lw=0.8, label="unit Gaussian")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
    ax.set_xlabel("whitened sky residual, both components (clipped at ±5)"); ax.set_ylabel("density")
    ax.set_title("Are the sky error bars honest?", loc="left", fontweight="bold")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.suptitle(f"Sky shear ({SKY_NOTE})", x=0.01, ha="left", fontsize=13)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--hyb", required=True)
    ap.add_argument("--fit", default=None)
    ap.add_argument("--fisher", required=True); ap.add_argument("--data", default="data/v3")
    ap.add_argument("--out", default="figs/test")
    ap.add_argument("--posterior", action="store_true", help="plot posterior means instead of likelihood estimates")
    ap.add_argument("--sky_note", default="rotated with the true θ",
                    help="describes how the sky frame was formed (e.g. files from deploy_frame.py)")
    a = ap.parse_args()
    POSTERIOR = a.posterior; SKY_NOTE = a.sky_note
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fz = np.load(a.fisher); fis = {"idx": fz["idx"], "cov": fz["cov"]}
    ds = [lik(a.net), lik(a.hyb)] + ([lik(a.fit)] if a.fit else [])
    names = ["N4 network", "hybrid (cos i ≥ 0.3)"] + (["fit"] if a.fit else [])
    *ds, fis = align(*ds, fis)
    t = pd.read_parquet(Path(a.data) / "table.parquet", columns=["truth.cosi", "truth.theta_int"])
    theta = t["truth.theta_int"].to_numpy()[fis["idx"]]; cosi = t["truth.cosi"].to_numpy()[fis["idx"]]
    print("n =", len(theta))
    if a.posterior:
        fig_pred_true(ds[:2], names[:2], fis, "gal", theta, out / "pred_vs_true_galaxy_frame_posterior.png")
        fig_pred_true(ds[:2], names[:2], fis, "sky", theta, out / "pred_vs_true_sky_posterior.png")
        raise SystemExit
    fig_pred_true(ds[:2], names[:2], fis, "gal", theta, out / "pred_vs_true_galaxy_frame.png")
    fig_pred_true(ds[:2], names[:2], fis, "sky", theta, out / "pred_vs_true_sky.png")
    order = [1, 2, 0] if a.fit else [0, 1]
    fig_efficiency([ds[i] for i in order], [names[i] for i in order], fis, cosi, out / "efficiency_vs_fisher.png")
    fig_sky(ds[:2], names[:2], fis, theta, out / "sky_shear_summary.png")
    CFinv = np.linalg.inv(fis["cov"])
    print("Fisher sky sigma (information-averaged): %.4f" % math.sqrt(2 / np.mean(np.trace(CFinv, axis1=1, axis2=2))))
