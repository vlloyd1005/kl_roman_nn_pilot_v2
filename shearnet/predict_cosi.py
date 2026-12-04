#!/usr/bin/env python3
"""Predict cos i for every row of a dataset (and optionally of simulation sets) with a
trained network's auxiliary head, for routing galaxies into inclination bins.

Works with an MSE checkpoint (train2.py, e.g. models/shearnet_E6.pt) or an NLL one
(train3.py, e.g. models/shearnet_N4_nll.pth); the auxiliary output 0 is (cos i - 0.5) / 0.26.

Real rows use their STORED noisy stamps (what we would have for real data).
Simulation rows have no stored noise, so they get one fresh noise draw (fixed --seed).

    python predict_cosi.py --ckpt models/shearnet_E6.pt --data $DATA --out $RUNS/cosi/E6_data.npz
    python predict_cosi.py --ckpt models/shearnet_E6.pt --sims $REPO/data/simsNLL_a --out $RUNS/cosi/E6_simsNLL_a.npz

Output npz: cosi (n,), cosi_true (n,), ckpt (str).  Row order = the table's row order.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as C
from canon import CanonPreproc
from train2 import ShearNet2, Source
from train3 import ShearNet3

COSI_LO, COSI_HI = 0.0, 1.0


def load_model(ckpt):
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    args = ck["args"]
    pre = CanonPreproc(ck["sig"], ck["rolls"], crop=args["crop"], canon=not args["no_canon"], kin=args["kin"])
    net = ShearNet3 if "chol.weight" in ck["state"] else ShearNet2
    m = net(pre.n_ch, ck["n_scal"], ck["n_aux"], w=args["width"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, pre, ck["s_mean"], ck["s_std"]


def cosi_from_aux(aux0):
    return np.clip(aux0 * 0.26 + 0.5, COSI_LO, COSI_HI)


@torch.no_grad()
def predict_rows(model, pre, s_mean, s_std, table, get_x, n, bs=512, log_every=50000):
    S = ((C.scalars(table) - s_mean) / s_std).astype(np.float32)
    out = np.empty(n, np.float32)
    for i in range(0, n, bs):
        b = np.arange(i, min(i + bs, n))
        xin, ang = pre(get_x(b))
        _, _, aux = model(xin, torch.cat([torch.from_numpy(S[b]), ang], 1))
        out[b] = cosi_from_aux(aux[:, 0].numpy())
        if log_every and (i // bs) % max(1, log_every // bs) == 0:
            print(f"  {i}/{n}", flush=True)
    return out


def predict_data(ckpt, data):
    model, pre, sm, ss = load_model(ckpt)
    t, noisy, *_ = C.load(data)
    cosi = predict_rows(model, pre, sm, ss, t, lambda b: torch.from_numpy(noisy[b]), len(t))
    return cosi, t["truth.cosi"].to_numpy(), t


def predict_sims(ckpt, sim_dir, sig, seed=0):
    model, pre, sm, ss = load_model(ckpt)
    st = pd.read_parquet(Path(sim_dir) / "table.parquet")
    sc = np.load(Path(sim_dir) / "clean.npy", mmap_mode="r")
    n = min(len(st), len(sc))
    st = st.iloc[:n].reset_index(drop=True)
    src = Source(sc, st, sig)
    gen = torch.Generator().manual_seed(seed)
    cosi = predict_rows(model, pre, sm, ss, st, lambda b: src.noisy(b, gen), n)
    return cosi, st["truth.cosi"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="train2 (MSE) or train3 (NLL) checkpoint with an aux head")
    ap.add_argument("--data", default=None, help="prep_data.py directory (stored noisy stamps)")
    ap.add_argument("--sims", default=None, help="one simulation directory (gen_sims.py format)")
    ap.add_argument("--sig_from", default=None, help="data dir to read sigma_bkg from (sims only; default: --data)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.sims:
        ck = torch.load(a.ckpt, weights_only=False, map_location="cpu")
        cosi, true = predict_sims(a.ckpt, a.sims, np.asarray(ck["sig"], np.float32), a.seed)
    else:
        cosi, true, t = predict_data(a.ckpt, a.data)
        tr, va, te = C.group_split(t, seed=0)
        for nm, ix in [("train", tr), ("val", va), ("test", te)]:
            print(f"{nm:5s} cos i error std {np.std(cosi[ix] - true[ix]):.3f}  (n={len(ix)})")
        print("NB: the train-split error is in-sample if the checkpoint was trained on these rows.")
    np.savez(a.out, cosi=cosi, cosi_true=true, ckpt=str(a.ckpt))
    print("wrote", a.out, "rows", len(cosi), "overall error std", float(np.std(cosi - true)))


if __name__ == "__main__":
    main()
