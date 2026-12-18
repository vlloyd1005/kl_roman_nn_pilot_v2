"""Likelihood-only performance plots, with an inclination cut and likelihood stacking.

Every estimate here is a *likelihood*: the network's posterior with the training prior divided
out (score.likelihoods: Lam = Sigma_post^-1 - Sigma_prior^-1), never with a prior added back.

Likelihood stacking (Bernstein & Armstrong 2014; see the NPE kinematic-lensing paper, Sec. VI A):
galaxies that share a shear are combined by multiplying their likelihoods,
    Lam_s = sum_i Lam_i,    g_s = Lam_s^-1 sum_i Lam_i g_i,
so the prior would enter once per stack instead of once per galaxy. Here galaxies are grouped by
their TRUE (g+, gx) (galaxy frame): each group is a galaxy plus its N-1 nearest unassigned
neighbours in true-shear space (N = 4 mimics ~4 KL galaxies per arcmin^2 sharing a shear). The
group's reference shear is the likelihood-weighted truth (paper Eq. 26),
    g_ref = Lam_s^-1 sum_i Lam_i g_true,i.
For comparison, "averaged posterior means" averages the networks' raw outputs in the same groups.

Inclination cut: keep galaxies with PREDICTED sin i < SINI_CUT (N4's auxiliary cos i), i.e. the
less inclined disks where the model carries the most information.

    python plot_lik.py --data data/v3 --out results_x10/figs_likelihood
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from score import load_pred, likelihoods, rot2

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
LAB = ("g+", "g×")


def lik_set(path, prior_var=None):
    idx, pred, cov, true, pv = load_pred(path)
    g, Lam = likelihoods(pred, cov, pv if prior_var is None else prior_var)
    return dict(idx=idx, g=g, Lam=Lam, true=true, post=pred)


def subset(d, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in d.items()}


def marg_sigma(Lam):
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.linalg.pinv(Lam, hermitian=True)
        s = np.sqrt(np.stack([C[:, 0, 0], C[:, 1, 1]], 1))
    s[np.linalg.eigvalsh(Lam)[:, 0] < 1e-8 * np.maximum(np.linalg.eigvalsh(Lam)[:, 1], 1e-30)] = np.inf
    return s


def groups_by_truth(true, N, rng):
    """greedy balanced grouping: random seed galaxy + its N-1 nearest unassigned neighbours."""
    n = len(true)
    free = np.ones(n, bool)
    out = []
    for i in rng.permutation(n):
        if not free[i] or free.sum() < N:
            continue
        cand = np.where(free)[0]
        d = np.hypot(*(true[cand] - true[i]).T)
        g = cand[np.argsort(d)[:N]]
        free[g] = False
        out.append(g)
    return out


def stack(d, groups):
    Lam_s, g_s, ref, post_mean = [], [], [], []
    for g in groups:
        L = d["Lam"][g]
        Ls = L.sum(0)
        Li = np.linalg.pinv(Ls, hermitian=True)
        Lam_s.append(Ls)
        g_s.append(Li @ np.einsum("nij,nj->i", L, d["g"][g]))
        ref.append(Li @ np.einsum("nij,nj->i", L, d["true"][g]))
        post_mean.append(d["post"][g].mean(0))
    return np.array(g_s), np.array(Lam_s), np.array(ref), np.array(post_mean)


def lin_fit(est, ref, w):
    """weighted fit est - ref = m ref + c per component; returns (m, c) arrays of length 2."""
    m, c = np.zeros(2), np.zeros(2)
    for k in range(2):
        ok = np.isfinite(w[:, k]) & (w[:, k] > 0)
        A = np.stack([ref[ok, k], np.ones(ok.sum())], 1)
        W = w[ok, k]
        sol = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * (est[ok, k] - ref[ok, k])))
        m[k], c[k] = sol
    return m, c


def pull_std(est, Lam, ref):
    ev, V = np.linalg.eigh(Lam)
    ok = ev[:, 0] > 1e-8 * ev[:, 1]
    z = np.einsum("nji,nj->ni", V[ok], (est - ref)[ok]) * np.sqrt(ev[ok])
    return float(np.std(z)), float(np.mean(np.abs(z) > 4))


def panel(ax, x, y, s, col, norm, lim, xlabel, ylabel, cmap="viridis", emax=0.15, fit=None):
    o = np.argsort(-col)
    cm = plt.get_cmap(cmap)
    for i in o:
        if np.isfinite(s[i]) and s[i] < emax:
            ax.errorbar(x[i], np.clip(y[i], -lim, lim), yerr=s[i], fmt="none", ecolor=cm(norm(col[i])),
                        alpha=0.35, lw=0.7, zorder=1)
    sc = ax.scatter(x[o], np.clip(y[o], -lim, lim), c=col[o], cmap=cmap, norm=norm, s=9, lw=0, zorder=2)
    ax.plot([-lim, lim], [-lim, lim], color="0.4", ls="--", lw=0.8, zorder=0)
    ax.set_xlim(-0.11, 0.11)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if fit is not None:
        ax.text(0.03, 0.97, fit, transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.8))
    return sc


def fig_single(models, names, fis_sig, out, title, lim=0.3):
    """unstacked likelihood estimate vs truth, galaxy frame, coloured by the Fisher sigma."""
    fig, axs = plt.subplots(len(models), 2, figsize=(10, 4.4 * len(models)), squeeze=False,
                            gridspec_kw=dict(hspace=0.35))
    allF = np.concatenate([f for f in fis_sig])
    norm = LogNorm(np.percentile(allF[np.isfinite(allF)], 2), np.percentile(allF[np.isfinite(allF)], 98))
    for r, (d, nm, sF) in enumerate(zip(models, names, fis_sig)):
        s = marg_sigma(d["Lam"])
        w = np.where(np.isfinite(s), 1 / s ** 2, 0)
        m, c = lin_fit(d["g"], d["true"], w)
        for k in range(2):
            sc = panel(axs[r, k], d["true"][:, k], d["g"][:, k], s[:, k], sF[:, k], norm, lim,
                       f"true {LAB[k]}", f"likelihood estimate {LAB[k]}",
                       fit=f"n = {len(d['g'])}\nweighted fit: m = {m[k]:+.3f}, c = {c[k]:+.4f}")
            axs[r, k].set_title(f"{nm}: {LAB[k]}", loc="left", fontweight="bold")
    fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.02).set_label("Fisher σ of this component (darker = more information)")
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.005, "Likelihoods only (training prior divided out, never added back). Error bars drawn where σ < 0.15; "
             "points beyond the axes pinned to the edge.", fontsize=8, color="0.35")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_stacked(d, name, Ns, out, title, rng_seed=0, lim=0.2):
    rng = np.random.default_rng(rng_seed)
    fig, axs = plt.subplots(len(Ns), 2, figsize=(10, 3.9 * len(Ns)), squeeze=False, gridspec_kw=dict(hspace=0.4))
    for r, N in enumerate(Ns):
        gs = groups_by_truth(d["true"], N, rng)
        g_s, L_s, ref, pm = stack(d, gs)
        s = marg_sigma(L_s)
        w = np.where(np.isfinite(s), 1 / s ** 2, 0)
        m, c = lin_fit(g_s, ref, w)
        ps, out4 = pull_std(g_s, L_s, ref)
        col = np.log10(s.min(1) + 1e-9)
        norm = plt.Normalize(-2.5, -0.5)
        for k in range(2):
            panel(axs[r, k], ref[:, k], g_s[:, k], s[:, k], col, norm, lim, f"reference {LAB[k]} (likelihood-weighted truth)",
                  f"stacked likelihood {LAB[k]}", cmap="viridis", emax=0.2,
                  fit=f"N = {N}: {len(gs)} stacks\nm = {m[k]:+.3f}, c = {c[k]:+.4f}\npull std {ps:.2f}")
            axs[r, k].set_title(f"{name}, {N} galax{'y' if N == 1 else 'ies'} per stack: {LAB[k]}", loc="left", fontweight="bold", fontsize=10)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.003, f"Each point multiplies the likelihoods of N galaxies with the closest true ({LAB[0]}, {LAB[1]}). "
             "Colour: log10 of the stack's smaller σ (darker = tighter).", fontsize=8, color="0.35")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def bias_vs_N(sets, Ns, n_rep=50, seed=1):
    """median and 16-84% of m, c (random groupings + bootstrap of the stacks) and pull std (random groupings)."""
    rng = np.random.default_rng(seed)
    res = {}
    for key, d in sets.items():
        rows = []
        for N in Ns:
            ms, cs, mp, ps_ = [], [], [], []
            for _ in range(n_rep):
                # regroup the ORIGINAL galaxies (no duplicates: a galaxy drawn twice would be stacked with
                # itself and its noise counted twice), then bootstrap the resulting stacks for m and c
                gs = groups_by_truth(d["true"], N, rng)
                g_s, L_s, ref, pm = stack(d, gs)
                truth_mean = np.array([d["true"][g].mean(0) for g in gs])
                ps_.append(pull_std(g_s, L_s, ref)[0])
                b = rng.integers(0, len(gs), len(gs))
                s = marg_sigma(L_s[b])
                w = np.where(np.isfinite(s), 1 / s ** 2, 0)
                m, c = lin_fit(g_s[b], ref[b], w)
                mpost, _ = lin_fit(pm[b], truth_mean[b], np.ones_like(pm[b]))
                ms.append(m); cs.append(c); mp.append(mpost)
            q = lambda a: np.percentile(np.array(a), [16, 50, 84], axis=0)
            rows.append(dict(N=N, m=q(ms), c=q(cs), m_post=q(mp), pull=q(ps_)))
        res[key] = rows
    return res


def fig_bias(res, out, title):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for key, rows in res.items():
        col = "C3" if key.startswith("E6") else ("C2" if "own angle" in key else "C0")
        ls = ":" if key.endswith(", all") else "-"
        Ns = [r["N"] for r in rows]
        for k, ax in enumerate(axs[:2]):
            med = [r["m"][1][k] for r in rows]
            lo = [r["m"][0][k] for r in rows]
            hi = [r["m"][2][k] for r in rows]
            ax.errorbar(np.array(Ns) * (1.03 if ls == ":" else 1), med, yerr=[np.subtract(med, lo), np.subtract(hi, med)],
                        color=col, ls=ls, marker="o", ms=4, capsize=2, label=f"{key}: stacked likelihood")
            if key == list(res)[0]:
                mp = [r["m_post"][1][k] for r in rows]
                ax.plot(Ns, mp, color="0.5", ls="--", marker="s", ms=3, label=f"{key}: averaged posterior means")
        med = [r["pull"][1] for r in rows]
        axs[2].plot(Ns, med, color=col, ls=ls, marker="o", ms=4, label=key)
    for k, ax in enumerate(axs[:2]):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("galaxies per stack N")
        ax.set_ylabel(f"multiplicative bias m ({LAB[k]})")
        ax.set_title(f"Bias of {LAB[k]} vs stack size", loc="left", fontweight="bold")
        ax.set_ylim(-1.05, 0.6)
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    axs[2].axhline(1, color="k", lw=0.8, ls="--")
    axs[2].set_xscale("log", base=2)
    axs[2].set_xlabel("galaxies per stack N")
    axs[2].set_ylabel("std of whitened stack residuals (1 = honest)")
    axs[2].set_title("Are stacked error bars honest?", loc="left", fontweight="bold")
    axs[2].legend(fontsize=7, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    global LAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v3")
    ap.add_argument("--n4", default="runs/N4/aux_test.npz",
                    help="NLL prediction file with a predicted 'cosi' (N4 aux file, or merge_bins.py output)")
    ap.add_argument("--label", default="N4", help="name of the --n4 model in titles and legends")
    ap.add_argument("--e6", default="runs/E6/pred_test.npz")
    ap.add_argument("--n4_deployed", default=None, help="deploy_frame.py output for the sky-frame plot")
    ap.add_argument("--fisher", default="results_x10/fisher/fisher_test.npz",
                    help="fisher_rows.py output for the same rows (colour scale); '' = use the model's own sigma")
    ap.add_argument("--sini_cut", type=float, default=0.7)
    ap.add_argument("--Ns", default="1,2,4,8,16,32")
    ap.add_argument("--out", default="results_x10/figs_likelihood")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Ns = [int(x) for x in a.Ns.split(",")]

    L = a.label
    n4 = lik_set(a.n4)
    aux = np.load(a.n4)
    e6 = lik_set(a.e6)
    pos = {v: i for i, v in enumerate(e6["idx"])}
    e6 = subset(e6, np.array([pos[v] for v in n4["idx"]]))  # same row order as N4
    e6 = {k: v for k, v in e6.items()}
    sini = np.sqrt(1 - np.clip(aux["cosi"], 0, 1) ** 2)
    cut = sini < a.sini_cut
    F = np.load(a.fisher) if a.fisher and Path(a.fisher).is_file() and Path(a.fisher).stat().st_size else None
    fpos = {v: i for i, v in enumerate(F["idx"])} if F is not None else {}
    if F is not None and all(v in fpos for v in n4["idx"]):
        CF = F["cov"][[fpos[v] for v in n4["idx"]]]
    else:   # Fisher file is for another dataset/split: colour by the model's own likelihood error instead
        print("WARNING: --fisher does not cover these rows; colouring by the model's own likelihood sigma")
        CF = np.linalg.pinv(n4["Lam"], hermitian=True)
    sF = np.sqrt(np.stack([CF[:, 0, 0], CF[:, 1, 1]], 1))
    print(f"{len(cut)} test galaxies; predicted sin i < {a.sini_cut}: {cut.sum()} ({cut.mean():.0%})")

    # 1. unstacked likelihood plots: all galaxies and the cut
    fig_single([n4, e6], [f"{L} (2x2 NLL)", "E6 (MSE + σ head)"], [sF, sF], out / "lik_vs_true_all.png",
               "Galaxy frame, all test galaxies: likelihood estimate vs truth")
    fig_single([subset(n4, cut), subset(e6, cut)], [f"{L} (2x2 NLL)", "E6 (MSE + σ head)"], [sF[cut], sF[cut]],
               out / "lik_vs_true_sini_cut.png",
               f"Galaxy frame, predicted sin i < {a.sini_cut} ({cut.sum()} galaxies): likelihood estimate vs truth")
    # 2. sky frame (deployed angle) with the cut, if given
    if a.n4_deployed:
        dep = lik_set(a.n4_deployed)
        t = pd.read_parquet(Path(a.data) / "table.parquet", columns=["truth.theta_int"])
        th = t["truth.theta_int"].to_numpy()[dep["idx"]]
        R = rot2(th)
        sky = dict(idx=dep["idx"], g=np.einsum("nij,nj->ni", R, dep["g"]), true=np.einsum("nij,nj->ni", R, dep["true"]),
                   Lam=R @ dep["Lam"] @ R.transpose(0, 2, 1), post=dep["post"])
        CFs = R @ CF @ R.transpose(0, 2, 1)
        sFs = np.sqrt(np.stack([CFs[:, 0, 0], CFs[:, 1, 1]], 1))
        LAB0, LAB = LAB, ("g₁", "g₂")
        fig_single([subset(sky, cut)], [f"{L}, own angle"], [sFs[cut]], out / "lik_vs_true_sky_sini_cut.png",
                   f"Sky frame (each galaxy rotated with {L}'s own angle, angle error propagated), "
                   f"predicted sin i < {a.sini_cut}")
        LAB = LAB0
    # 2b. sky-frame sets: what galaxies in one patch of sky actually share is (g1, g2), not (g+, gx)
    t = pd.read_parquet(Path(a.data) / "table.parquet", columns=["truth.theta_int"])

    def to_sky(d):
        R = rot2(t["truth.theta_int"].to_numpy()[d["idx"]])
        return dict(idx=d["idx"], g=np.einsum("nij,nj->ni", R, d["g"]), true=np.einsum("nij,nj->ni", R, d["true"]),
                    Lam=R @ d["Lam"] @ R.transpose(0, 2, 1), post=np.einsum("nij,nj->ni", R, d["post"]))
    sky_true = to_sky(n4)
    sky_own = to_sky(lik_set(a.n4_deployed)) if a.n4_deployed else None
    # 3. stacked likelihoods
    for d, nm, tag in [(subset(n4, cut), f"{L}", "n4"), (subset(e6, cut), "E6", "e6")]:
        fig_stacked(d, nm, [n for n in Ns if n in (1, 2, 4, 8)], out / f"stacked_lik_{tag}_sini_cut.png",
                    f"{nm}, predicted sin i < {a.sini_cut}: stacked likelihoods vs reference shear (galaxy frame)")
    fig_stacked(n4, f"{L}", [n for n in Ns if n in (1, 2, 4, 8)], out / "stacked_lik_n4_all.png",
                f"{L}, all test galaxies: stacked likelihoods vs reference shear (galaxy frame)")
    LAB0, LAB = LAB, ("g₁", "g₂")
    fig_stacked(subset(sky_true, cut), f"{L}, true angle", [n for n in Ns if n in (1, 2, 4, 8)],
                out / "stacked_lik_n4_sky_true_theta_sini_cut.png",
                f"{L}, predicted sin i < {a.sini_cut}: stacked likelihoods in the SKY frame "
                f"(each galaxy rotated with its TRUE angle)")
    if sky_own is not None:
        fig_stacked(subset(sky_own, cut), f"{L}, own angle", [n for n in Ns if n in (1, 2, 4, 8)],
                    out / "stacked_lik_n4_sky_own_theta_sini_cut.png",
                    f"{L}, predicted sin i < {a.sini_cut}: stacked likelihoods in the SKY frame "
                    f"(each galaxy rotated with {L}'s own angle, angle error propagated)")
    sky_sets = {f"{L} (NLL), sin i < 0.7": subset(sky_true, cut), f"{L} (NLL), all": sky_true}
    if sky_own is not None:
        sky_sets.update({f"{L} own angle, sin i < 0.7": subset(sky_own, cut), f"{L} own angle, all": sky_own})
    res_sky = bias_vs_N(sky_sets, Ns)
    fig_bias(res_sky, out / "stacking_bias_vs_N_sky.png",
             "Likelihood stacking in the SKY frame: bias and error-bar honesty vs galaxies per stack (test split)")
    with open(out / "stacking_bias_vs_N_sky.txt", "w") as fh:
        for key, rows in res_sky.items():
            for r in rows:
                fh.write(f"{key:28s} N={r['N']:3d}  m1 {r['m'][1][0]:+.3f} [{r['m'][0][0]:+.3f},{r['m'][2][0]:+.3f}]"
                         f"  m2 {r['m'][1][1]:+.3f} [{r['m'][0][1]:+.3f},{r['m'][2][1]:+.3f}]"
                         f"  c1 {r['c'][1][0]:+.4f}  c2 {r['c'][1][1]:+.4f}"
                         f"  m_post1 {r['m_post'][1][0]:+.3f}  m_post2 {r['m_post'][1][1]:+.3f}"
                         f"  pull {r['pull'][1]:.2f}\n")
    print(open(out / "stacking_bias_vs_N_sky.txt").read())
    LAB = LAB0
    # 4. bias vs stack size
    sets = {f"{L} (NLL), sin i < 0.7": subset(n4, cut), f"{L} (NLL), all": n4,
            "E6 (MSE + σ), sin i < 0.7": subset(e6, cut), "E6 (MSE + σ), all": e6}
    res = bias_vs_N(sets, Ns)
    fig_bias(res, out / "stacking_bias_vs_N.png",
             "Likelihood stacking: multiplicative bias and error-bar honesty vs galaxies per stack (test split, galaxy frame)")
    with open(out / "stacking_bias_vs_N.txt", "w") as fh:
        for key, rows in res.items():
            for r in rows:
                fh.write(f"{key:28s} N={r['N']:3d}  m+ {r['m'][1][0]:+.3f} [{r['m'][0][0]:+.3f},{r['m'][2][0]:+.3f}]"
                         f"  mx {r['m'][1][1]:+.3f} [{r['m'][0][1]:+.3f},{r['m'][2][1]:+.3f}]"
                         f"  c+ {r['c'][1][0]:+.4f}  cx {r['c'][1][1]:+.4f}"
                         f"  m_post+ {r['m_post'][1][0]:+.3f}  m_postx {r['m_post'][1][1]:+.3f}"
                         f"  pull {r['pull'][1]:.2f}\n")
    print(open(out / "stacking_bias_vs_N.txt").read())


if __name__ == "__main__":
    main()
