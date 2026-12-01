#!/usr/bin/env python3
"""Dump a train3 model's mean, covariance and auxiliary predictions (cos i, theta, v sin i, h/r)
for a split -- used to initialise shearfit.py."""
import argparse
from pathlib import Path
import numpy as np
import torch
import common as C
from canon import CanonPreproc
from train3 import ShearNet3, chol_cov

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="data/v3", help="directory written by prep_data.py")
ap.add_argument("--split", default="test")
ap.add_argument("--out", required=True)
a = ap.parse_args()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
ck = torch.load(a.ckpt, weights_only=False)
t, noisy, clean, var, sig, rolls = C.load(a.data)
tr, va, te = C.group_split(t, seed=0)
idx = {"train": tr, "val": va, "test": te}[a.split]
args = ck["args"]
pre = CanonPreproc(ck["sig"], ck["rolls"], crop=args["crop"], canon=not args["no_canon"], kin=args["kin"])
m = ShearNet3(pre.n_ch, ck["n_scal"], ck["n_aux"], w=args["width"])
m.load_state_dict(ck["state"]); m.eval()
S = ((C.scalars(t) - ck["s_mean"]) / ck["s_std"]).astype(np.float32)
mus, covs, auxs = [], [], []
with torch.no_grad():
    for i in range(0, len(idx), 256):
        b = idx[i:i + 256]
        xin, ang = pre(torch.from_numpy(noisy[b]))
        mu, cp, aux = m(xin, torch.cat([torch.from_numpy(S[b]), ang], 1))
        L = chol_cov(cp)
        mus.append(mu.numpy() * C.G_SCALE); covs.append((L @ L.transpose(1, 2)).numpy() * C.G_SCALE ** 2); auxs.append(aux.numpy())
mu, cov, aux = map(np.concatenate, (mus, covs, auxs))
cosi = np.clip(aux[:, 0] * 0.26 + 0.5, 0.05, 0.95)
theta = 0.5 * np.arctan2(aux[:, 2], aux[:, 1])
vsini = 10 ** (aux[:, 3] * 0.25 + 2.0)
hr = 10 ** (aux[:, 6] * 0.14 - 0.6)
np.savez(a.out, idx=idx, pred=mu, cov=cov, cosi=cosi, theta=theta, vsini=vsini, hr=hr,
         true=t[C.TARGETS].to_numpy()[idx])
print("cos i err", np.std(cosi - t["truth.cosi"].to_numpy()[idx]),
      "theta err (mod pi, deg)", np.degrees(np.std(((theta - t["truth.theta_int"].to_numpy()[idx]) + np.pi / 2) % np.pi - np.pi / 2)))
