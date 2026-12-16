#!/usr/bin/env python3
"""Swap one bin of a merged binned prediction file (merge_bins.py output) for another run's model.

    python replace_bin.py --base $RUNS/NB/pred_test.npz --run $RUNS/NB_tf/bin2 --split test --out $RUNS/NB_tf/pred_test.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="merged file (has 'bin')")
ap.add_argument("--run", required=True, help="train3_binned.py output dir of the replacement model")
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
base = dict(np.load(a.base))
new = np.load(Path(a.run) / f"pred_{a.split}_all.npz")
b = json.load(open(Path(a.run) / "results.json"))["bin"]
assert np.array_equal(base["idx"], new["idx"]), "different rows"
m = base["bin"] == b
assert np.array_equal(m, new["in_bin"]), "bin membership differs (different router or edges?)"
for k in ("pred", "cov", "sigma"):
    base[k] = base[k].copy()
    base[k][m] = new[k][m]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, **base)
print(f"replaced bin {b} ({m.sum()} rows) of {a.base} with {a.run} -> {a.out}")
