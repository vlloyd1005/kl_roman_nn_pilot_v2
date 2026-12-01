"""Monte-Carlo check of the Fisher bound: fit noisy simulations with a maximum-posterior
least-squares fit (same model, same Gaussian priors) and compare the scatter of the fitted
(g+, gx) with the Fisher sigma.  Usage: python mle.py <pop_csv> <row> <depth> <nreal> <out.json>"""
import json
import math
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import klmodel as km
import fisher as f
import analyze as a

csv, row, depth, nreal, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
pop = pd.read_csv(csv)
u0 = pop.iloc[row].to_dict()
FREE = [k for k in f.PARAMS if k not in ("x_v", "y_v")]
SNR129, SNR158, SNRL = 53.0, 62.0, 15.0 * depth

m0 = km.render(f.to_model(u0))
ch0 = f.channels(m0)
sig = {"F129": math.sqrt(np.sum(m0["F129"] ** 2)) / SNR129,
       "F158": math.sqrt(np.sum(m0["F158"] ** 2)) / SNR158}
sg = math.sqrt(sum(np.sum(m0[f"line_{j}"] ** 2) for j in range(4))) / SNRL
for j in range(4):
    sig[f"gr_{j}"] = sg
prior_mu = {k: u0[k] for k in a.PRIORS}


def resid(x, data):
    u = dict(u0)
    for k, v in zip(FREE, x):
        u[k] = v
    if not (0.0 < u["cosi"] < 1.0):
        return np.full(6 * 1024 + len(a.PRIORS), 1e3)
    ch = f.channels(km.render(f.to_model(u)))
    r = [((ch[c] - data[c]) / sig[c]).ravel() for c in ch]
    r.append(np.array([(u[k] - prior_mu[k]) / s for k, s in a.PRIORS.items()]))
    return np.concatenate(r)


Fs = f.unit_fishers(u0)
C = a.cov_for(Fs["F129"], Fs["F158"], Fs["gr"], SNR129, SNR158, SNRL)
rng = np.random.default_rng(row * 100 + int(depth))
x0 = np.array([u0[k] for k in FREE])
scale = np.array([f.STEP.get(k, 0.01) * 5 for k in FREE])
fits = []
for i in range(nreal):
    data = {c: ch0[c] + sig[c] * rng.standard_normal(ch0[c].shape) for c in ch0}
    # prior centres are also redrawn, as for a real galaxy (TF mean etc. scatter about the truth)
    for k, s in a.PRIORS.items():
        prior_mu[k] = u0[k] + s * rng.standard_normal()
    r = least_squares(resid, x0, args=(data,), x_scale=scale, diff_step=1e-3, max_nfev=400)
    fits.append([r.x[FREE.index("gp")], r.x[FREE.index("gx")], float(r.cost), int(r.status)])
    print(i, np.round(fits[-1][:2], 4), flush=True)
fits = np.array(fits)
res = dict(row=row, depth=depth, cosi=u0["cosi"], fisher_sigma=np.sqrt(np.diag(C)).tolist(),
           mle_std=fits[:, :2].std(0, ddof=1).tolist(), mle_mean=fits[:, :2].mean(0).tolist(),
           mle_mad_sigma=(1.4826 * np.median(np.abs(fits[:, :2] - np.median(fits[:, :2], 0)), 0)).tolist(),
           n=len(fits))
json.dump(res, open(out, "w"), indent=1)
print(res)
