#!/usr/bin/env python3
"""Assemble the per-bin train3_binned.py runs into one prediction file per split.

Each galaxy takes the prediction of the model for the bin its (predicted) cos i falls in,
using the edges and routing stored in the runs.  The output has the same fields as
train3.py's pred_*.npz (idx, pred, cov, sigma, true) plus cosi (router), cosi_true and bin,
in the split's usual row order, so score.py and plot_lik.py read it directly, e.g.

    python merge_bins.py --runs $RUNS/NB/bin0 $RUNS/NB/bin1 $RUNS/NB/bin2 --out $RUNS/NB
    python plot_lik.py --n4 $RUNS/NB/pred_test.npz ...     # cut on the router's cos i
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="one train3_binned.py output dir per bin")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

meta = [json.load(open(Path(r) / "results.json")) for r in a.runs]
edges = np.array(meta[0]["edges"])
bins = [m["bin"] for m in meta]
assert all(np.allclose(m["edges"], edges) for m in meta), "runs use different edges"
assert sorted(bins) == list(range(len(edges) - 1)), f"need exactly one run per bin, got bins {bins}"
route = meta[0]["args"]["route"]
assert all(m["args"]["route"] == route for m in meta), "runs mix predicted and true routing"
by_bin = {m["bin"]: Path(r) for m, r in zip(meta, a.runs)}

for split in ("val", "test"):
    parts = {b: dict(np.load(by_bin[b] / f"pred_{split}_all.npz")) for b in by_bin}
    ref = parts[0]
    for b, p in parts.items():
        assert np.array_equal(p["idx"], ref["idx"]), "runs disagree on the split rows"
    c = ref["cosi"] if route == "pred" else ref["cosi_true"]
    b_of = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
    pred = np.empty_like(ref["pred"])
    cov = np.empty_like(ref["cov"])
    for b, p in parts.items():
        m = b_of == b
        assert np.array_equal(m, p["in_bin"]), f"bin {b}: routing differs from the run's own in_bin"
        pred[m], cov[m] = p["pred"][m], p["cov"][m]
    np.savez(out / f"pred_{split}.npz", idx=ref["idx"], pred=pred, cov=cov,
             sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)), true=ref["true"],
             cosi=ref["cosi"], cosi_true=ref["cosi_true"], bin=b_of)
    counts = np.bincount(b_of, minlength=len(edges) - 1)
    rms = [np.sqrt(np.mean((pred[b_of == b] - ref["true"][b_of == b]) ** 2, 0)) for b in range(len(counts))]
    print(split, "rows per bin", counts.tolist(),
          "| rms(pred - true) g+, gx per bin", [[round(float(x), 4) for x in r] for r in rms])
json.dump(dict(runs=[str(r) for r in a.runs], edges=edges.tolist(), route=route), open(out / "merge.json", "w"), indent=1)
print("wrote", out)
