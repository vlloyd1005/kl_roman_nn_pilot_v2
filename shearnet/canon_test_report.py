#!/usr/bin/env python3
"""Is the photometric axis what limits g+?  Compare the normal top-bin model with the one trained
and evaluated with stamps rotated by the TRUE axis (train3_binned.py --canon_true), on the galaxies
passing the reporting cut (predicted sin i < 0.7), in likelihood terms (prior divided out).

    python canon_test_report.py --pred $RUNS/NB/pred_test.npz $RUNS/NB_canon_true/bin2/pred_test_all.npz \
        --names "measured axis" "true axis" --data $DATA --out $RUNS/NB_canon_true/report

Reports, per model: weighted m, c for g+ and gx; median sigma; Fisher efficiency (if --fisher covers
the rows); the fraction of galaxies in the g+ pile-up; and m(g+) split by how far the measured
photometric axis is from the true one.  If the true-axis model removes the pile-up and m(g+) -> 0,
especially for galaxies with a bad measured axis, the axis estimate is the cause.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import common as C
from canon import moments_pa
from plot_lik import lik_set, subset, marg_sigma, lin_fit, pull_std


def measured_pa_error(data, idx, sig):
    t, noisy, *_ = C.load(data)
    s = torch.tensor(np.asarray(sig, np.float32)).view(1, 6, 1, 1)
    pa = []
    for i in range(0, len(idx), 512):
        x = torch.from_numpy(np.asarray(noisy[idx[i:i + 512]])) / s
        pa.append(moments_pa((x[:, 0] + x[:, 1]).clamp_min(0))[0].numpy())
    th = t["truth.theta_int"].to_numpy()[idx]
    return np.degrees(np.abs(0.5 * np.angle(np.exp(2j * (np.concatenate(pa) - th)))))


def metrics(d, k, sF):
    """g+ m, gx m, and (if Fisher) response-corrected g+ efficiency and gx efficiency on rows k."""
    s = marg_sigma(d["Lam"][k])
    w = np.where(np.isfinite(s), 1 / s ** 2, 0)
    m, _ = lin_fit(d["g"][k], d["true"][k], w)
    out = [m[0], m[1]]
    if sF is not None:
        eff = np.nanmedian((sF[k] / s) ** 2, 0)
        out += [eff[0] * (1 + m[0]) ** 2, eff[1]]
    return np.array(out)


def paired_bootstrap(sets, names, cut, sF, B, seed):
    """Resample the cut galaxies (same draw for every model) and report each model minus the first."""
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(cut)
    labels = ["g+ m", "gx m"] + (["g+ eff after response corr.", "gx eff"] if sF is not None else [])
    better = [+1, +1, +1, +1]            # how "better" is judged: m closer to 0 handled below; eff larger
    base = metrics(sets[0], rows, sF)
    draws = [[] for _ in sets[1:]]
    for _ in range(B):
        k = rng.choice(rows, len(rows), replace=True)
        b0 = metrics(sets[0], k, sF)
        for j, d in enumerate(sets[1:]):
            draws[j].append((b0, metrics(d, k, sF)))
    out = ["", f"paired bootstrap over the {len(rows)} cut galaxies ({B} resamples), relative to '{names[0]}':"]
    for j, nm in enumerate(names[1:]):
        b0 = np.array([x[0] for x in draws[j]])
        b1 = np.array([x[1] for x in draws[j]])
        full = metrics(sets[j + 1], rows, sF)
        out.append(f"  {nm}:")
        for i, lab in enumerate(labels):
            if lab.endswith(" m"):        # improvement = |m| got smaller
                delta = np.abs(b1[:, i]) - np.abs(b0[:, i])
                d_full = abs(full[i]) - abs(base[i])
                p_better = np.mean(delta < 0)
                what = "change in |m|"
            else:
                delta = b1[:, i] - b0[:, i]
                d_full = full[i] - base[i]
                p_better = np.mean(delta > 0)
                what = "change"
            lo, hi = np.percentile(delta, [16, 84])
            out.append(f"    {lab:28s} {base[i]:+.3f} -> {full[i]:+.3f}   {what} {d_full:+.3f} "
                       f"[16-84%: {lo:+.3f}, {hi:+.3f}]  P(better) = {p_better:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="prediction files over the same test rows")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sig_ckpt", default="models/shearnet_N4_nll.pth", help="any checkpoint, for sigma_bkg")
    ap.add_argument("--fisher", default="results_x10/fisher/fisher_test.npz")
    ap.add_argument("--sini_cut", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000, help="paired bootstrap resamples vs the FIRST file (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = [np.load(p) for p in a.pred]
    sets = [lik_set(p) for p in a.pred]
    idx = sets[0]["idx"]
    for d in sets[1:]:
        assert np.array_equal(d["idx"], idx), "files cover different rows / order"
    cosi = np.clip(next(r for r in raw if "cosi" in r)["cosi"], 0, 1)
    cut = np.sqrt(1 - cosi ** 2) < a.sini_cut
    sig = torch.load(a.sig_ckpt, weights_only=False, map_location="cpu")["sig"]
    dpa = measured_pa_error(a.data, idx, sig)
    sF = None
    if a.fisher and Path(a.fisher).is_file():
        F = np.load(a.fisher)
        pos = {v: i for i, v in enumerate(F["idx"])}
        if all(v in pos for v in idx):
            CF = F["cov"][[pos[v] for v in idx]]
            sF = np.sqrt(np.stack([CF[:, 0, 0], CF[:, 1, 1]], 1))

    lines = [f"predicted sin i < {a.sini_cut}: {cut.sum()} of {len(idx)} test galaxies; "
             f"measured-axis error > 45 deg for {np.mean(dpa[cut] > 45):.0%} of them", ""]
    for d, nm in zip(sets, a.names):
        dc = subset(d, cut)
        s = marg_sigma(dc["Lam"])
        w = np.where(np.isfinite(s), 1 / s ** 2, 0)
        m, c = lin_fit(dc["g"], dc["true"], w)
        gt, gl = dc["true"][:, 0], dc["g"][:, 0]
        pile = np.mean((gt < 0.03) & (np.abs(gl + 0.08) < 0.03))
        lines.append(f"== {nm}")
        lines.append(f"  g+: m {m[0]:+.3f}  c {c[0]:+.4f}  median sigma {np.nanmedian(s[:, 0]):.4f}"
                     f"   |   gx: m {m[1]:+.3f}  c {c[1]:+.4f}  median sigma {np.nanmedian(s[:, 1]):.4f}")
        lines.append(f"  whitened pull std {pull_std(dc['g'], dc['Lam'], dc['true'])[0]:.2f}   "
                     f"g+ pile-up fraction (true g+ < 0.03, estimate within 0.03 of -0.08): {pile:.2f}")
        if sF is not None:
            eff = np.nanmedian((sF[cut] / s) ** 2, 0)
            resp_eff = eff[0] * (1 + m[0]) ** 2
            lines.append(f"  median Fisher efficiency g+ {eff[0]:.2f}, gx {eff[1]:.2f};  "
                         f"g+ after correcting its response (x (1+m)^2): {resp_eff:.2f}")
        for lo, hi in [(0, 20), (20, 45), (45, 91)]:
            k = (dpa[cut] >= lo) & (dpa[cut] < hi)
            if k.sum() > 10:
                mk, ck = lin_fit(dc["g"][k], dc["true"][k], w[k])
                lines.append(f"  measured-axis error {lo:2d}-{min(hi, 90):2d} deg: n {k.sum():3d}   g+ m {mk[0]:+.3f}   gx m {mk[1]:+.3f}")
        lines.append("")
    if a.boot and len(sets) > 1:
        lines += paired_bootstrap(sets, a.names, cut, sF, a.boot, a.seed)
    txt = "\n".join(lines)
    print(txt)
    (out / "canon_test.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
