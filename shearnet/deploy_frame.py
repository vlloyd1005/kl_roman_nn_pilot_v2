"""Deployment-realistic sky frame: rotate with the ESTIMATED position angle and propagate its error.

score.py and plot_perf.py rotate galaxy-frame estimates to the sky with the TRUE angle, which
is not available for real galaxies.  This tool rewrites a prediction file so that those scripts
effectively use the estimator's own angle theta_hat instead, and (optionally) inflates each
covariance with the angle uncertainty:

    sky estimate   g_sky = R(2 theta_hat) g_gal
    extra error    d g_gal ~ 2 dtheta (-g_x, g_+)   =>   C += 4 s_theta^2 (v v^T + P C P^T),
                   v = (-g_x, g_+) of the posterior mean, P = 90-degree rotation

s_theta is a robust angle scatter learned on ANOTHER split in bins of the estimator's own cos i.

    python deploy_frame.py learn --pred runs/N4/aux_val.npz --kind aux --out results_x10/theta_N4.json
    python deploy_frame.py apply --pred runs/N4/aux_test.npz --kind aux --model results_x10/theta_N4.json \
        --out runs/deploy/N4_test.npz            # add --no_inflate for the naive rotation only

--kind aux : file from dump_aux.py (keys theta, cosi)    --kind fit : shearfit output (est, names)

Any other prediction file (e.g. a merged/calibrated binned model) can be deployed with the angle of
another estimator via --theta_from, matched by row index:
    python deploy_frame.py apply --pred runs/NB_stack_w1.0/pred_test_cal_both.npz --kind aux \
        --theta_from runs/N4/aux_test.npz --model results_x10/theta_N4.json --out .../pred_test_cal_both_own.npz
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd


def angles(z, kind):
    if kind == "aux":
        return z["theta"], np.clip(z["cosi"], 0, 1)
    names = list(z["names"])
    return z["est"][:, names.index("theta")], np.clip(z["est"][:, names.index("cosi")], 0, 1)


def wrap(d):                                   # spin-2 axis: angles are defined modulo pi
    return (d + np.pi / 2) % np.pi - np.pi / 2


def true_theta(idx, data):
    t = pd.read_parquet(Path(data) / "table.parquet", columns=["truth.theta_int"])
    return t["truth.theta_int"].to_numpy()[idx]


def learn(a):
    z = np.load(a.pred, allow_pickle=True)
    th, ci = angles(z, a.kind)
    d = wrap(th - true_theta(z["idx"], a.data))
    edges = np.quantile(ci, np.linspace(0, 1, a.nbins + 1)); edges[0], edges[-1] = 0, 1
    sig, out = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ci >= lo) & (ci <= hi)
        dd = d[m]
        s = 1.4826 * np.median(np.abs(dd - np.median(dd)))
        sig.append(float(s)); out.append(float(np.mean(np.abs(dd) > max(5 * s, np.radians(20)))))
        print(f"cos i {lo:.2f}-{hi:.2f}: n={m.sum():4d}  robust sigma_theta {np.degrees(s):5.1f} deg"
              f"  outliers {out[-1] * 100:4.1f}%")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(edges=edges.tolist(), sigma=sig, outlier_frac=out, kind=a.kind, source=a.pred),
              open(a.out, "w"), indent=1)


def apply(a):
    z = dict(np.load(a.pred, allow_pickle=True))
    if a.theta_from:                           # angle (and its cos i bins) from another estimator's file
        src = np.load(a.theta_from, allow_pickle=True)
        pos = {v: i for i, v in enumerate(src["idx"])}
        assert all(v in pos for v in z["idx"]), "--theta_from does not cover these rows"
        k = np.array([pos[v] for v in z["idx"]])
        th_all, ci_all = angles(src, a.kind)
        th, ci = th_all[k], ci_all[k]
    else:
        th, ci = angles(z, a.kind)
    tht = true_theta(z["idx"], a.data)
    pred, cov = z["pred"].astype(float), z["cov"].astype(float)
    if not a.no_inflate:
        M = json.load(open(a.model))
        b = np.clip(np.searchsorted(M["edges"], ci, side="right") - 1, 0, len(M["sigma"]) - 1)
        s2 = np.asarray(M["sigma"])[b] ** 2
        v = np.stack([-pred[:, 1], pred[:, 0]], 1)
        P = np.array([[0.0, -1.0], [1.0, 0.0]])
        cov = cov + 4 * s2[:, None, None] * (np.einsum("ni,nj->nij", v, v) + P @ cov @ P.T)
    # re-express in the true-theta galaxy frame so that rotating by the TRUE angle == rotating by theta_hat
    d = 2 * (th - tht); c, s = np.cos(d), np.sin(d)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    z["pred"] = np.einsum("nij,nj->ni", R, pred)
    z["cov"] = R @ cov @ R.transpose(0, 2, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **z)
    err = np.degrees(np.abs(wrap(th - tht)))
    print(f"{a.pred}: median |dtheta| {np.median(err):.1f} deg, >20 deg {np.mean(err > 20) * 100:.1f}%"
          f"  ({'naive rotation' if a.no_inflate else 'rotation + propagated angle error'}) -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["learn", "apply"])
    ap.add_argument("--pred", required=True); ap.add_argument("--kind", choices=["aux", "fit"], required=True)
    ap.add_argument("--data", default="data/v3"); ap.add_argument("--out", required=True)
    ap.add_argument("--model"); ap.add_argument("--nbins", type=int, default=8)
    ap.add_argument("--no_inflate", action="store_true")
    ap.add_argument("--theta_from", default=None, help="take theta (and cos i for the error bins) from this file")
    a = ap.parse_args()
    learn(a) if a.mode == "learn" else apply(a)
