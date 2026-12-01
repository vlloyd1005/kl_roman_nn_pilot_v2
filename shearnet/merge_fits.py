#!/usr/bin/env python3
"""Merge shearfit.py shard outputs into one prediction file for score.py."""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("shards", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
Z = [np.load(p) for p in a.shards]
Z = [z for z in Z if len(z["idx"])]
out = {k: np.concatenate([z[k] for z in Z]) for k in ("idx", "pred", "cov", "true", "est", "chi2")}
# duplicates (e.g. shards from two runs written into one folder): keep the lower-chi2 fit per row
o = np.lexsort((out["chi2"], out["idx"]))
out = {k: v[o] for k, v in out.items()}
first = np.r_[True, out["idx"][1:] != out["idx"][:-1]]
if (~first).any():
    print(f"WARNING: {int((~first).sum())} duplicate rows dropped (mixed runs in one folder?)")
out = {k: v[first] for k, v in out.items()}
pv = {float(z["prior_var"]) for z in Z}
assert len(pv) == 1, "shards used different shear priors"
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, prior_var=pv.pop(), names=Z[0]["names"], **out)
print(f"merged {len(a.shards)} shards, {len(out['idx'])} galaxies -> {a.out}; "
      f"median chi2/dof {np.median(out['chi2']):.3f}, chi2/dof > 1.2: {np.mean(out['chi2'] > 1.2):.3f}")
