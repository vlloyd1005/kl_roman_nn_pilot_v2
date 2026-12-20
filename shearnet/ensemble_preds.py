#!/usr/bin/env python3
"""Average several models' Gaussian posteriors (a deep ensemble), galaxy by galaxy.

Each member gives a posterior N(mu_k, Sigma_k) under the same training prior.  The ensemble is the
equal-weight mixture, summarised by its first two moments:
    mu    = mean_k mu_k
    Sigma = mean_k Sigma_k + mean_k (mu_k - mu)(mu_k - mu)^T
so disagreement between members widens the error bars.  Output has the same fields as the inputs
(the first member's other fields are copied), so calibrate_response.py, score.py and plot_lik.py
read it unchanged.

    python ensemble_preds.py --pred runs/NB_stack_w1.0/pred_test.npz runs/NB_stack_w1.0_s1/pred_test.npz \
        runs/NB_stack_w1.0_s2/pred_test.npz --out runs/NB_stack_ens/pred_test.npz
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pred", nargs="+", required=True, help="member prediction files over the same rows")
ap.add_argument("--out", required=True)
a = ap.parse_args()

Z = [np.load(p) for p in a.pred]
for z in Z[1:]:
    assert np.array_equal(z["idx"], Z[0]["idx"]), "members cover different rows / order"
    assert np.allclose(z["true"], Z[0]["true"]), "members disagree on the truth"
mu_k = np.stack([z["pred"] for z in Z])                    # (K, n, 2)
cov_k = np.stack([z["cov"] for z in Z])                    # (K, n, 2, 2)
mu = mu_k.mean(0)
d = mu_k - mu
cov = cov_k.mean(0) + np.einsum("kni,knj->nij", d, d) / len(Z)
out = {k: Z[0][k] for k in Z[0].files}
out.update(pred=mu, cov=cov, sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)),
           members=np.array([str(p) for p in a.pred]))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, **out)
spread = np.sqrt(np.einsum("kni,kni->n", d, d) / len(Z))
moved = spread > 1e-9
print(f"{len(Z)} members, {len(mu)} rows; members differ on {moved.sum()} rows; "
      f"median member spread there {np.median(spread[moved]) if moved.any() else 0:.4f} "
      f"vs median sigma {np.median(np.sqrt(cov[moved, 0, 0])) if moved.any() else 0:.4f}")
print("wrote", a.out)
