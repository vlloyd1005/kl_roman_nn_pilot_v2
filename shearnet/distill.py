#!/usr/bin/env python3
"""Distil the forward-model fit (the "teacher") into the network (the "student").

The hybrid is about 16% better than N4 but ~25,000x slower, because it runs a forward-model fit
per galaxy. Distillation trains the network to also reproduce the fit's per-galaxy answer, so the
fast estimator can pick up what the fit knows.

Loss per step (fine-tuning a train3 checkpoint, e.g. N4):
    NLL(truth)           on the usual batch (real rows + sims, FRESH noise every draw)
  + distill_w * KL(teacher || student)
                         on a teacher batch: stored noisy stamps for which a fit exists.
The teacher term must use the SAME noisy images the fit saw (the fit's answer depends on that
noise realisation), so teacher rows are drawn from the stored noisy array, never re-noised.
KL between 2-D Gaussians, both posteriors under the same U(+-0.1) training prior:
    KL = 0.5 [ tr(S_s^-1 S_t) + (m_s - m_t)^T S_s^-1 (m_s - m_t) - 2 + ln|S_s| - ln|S_t| ]

Teacher file: any score.py-format posterior file (idx, pred, cov), e.g. the hybrid output
(hybrid.py) or merged fits. Only rows where the hybrid actually used the fit (source == 1 and not
flagged) are used by default (--teacher_all to use every row).

Production use (cluster): fit the TRAINING split (scripts/slurm/07_fit_train_distill.sh), build
the hybrid on it, then
    python distill.py --init models/shearnet_N4_nll.pth --teacher runs/fits_train/hyb_train.npz \
        --teacher_split train --sims <sims dirs> --out runs/D1
Smoke test (local, no training-split fits): teacher = validation hybrid, evaluate on test only:
    python distill.py --init ... --teacher hyb_true_val.npz --teacher_split val --out runs/D0 --no_select
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
from canon import CanonPreproc
from train2 import Source
from train3 import ShearNet3, chol_cov, nll2, run_eval


def kl_teacher_student(mu_s, cp_s, mu_t, cov_t):
    L = chol_cov(cp_s)                                         # Sigma_s = L L^T
    eye = torch.eye(2, dtype=mu_s.dtype).expand(len(mu_s), 2, 2)
    Li = torch.linalg.solve_triangular(L, eye, upper=False)    # L^-1
    Si = Li.transpose(1, 2) @ Li                               # Sigma_s^-1
    d = (mu_s - mu_t).unsqueeze(-1)
    tr = (Si * cov_t).sum((1, 2))
    maha = (d.transpose(1, 2) @ Si @ d).squeeze(-1).squeeze(-1)
    logdet_s = 2 * (torch.log(L[:, 0, 0]) + torch.log(L[:, 1, 1]))
    logdet_t = torch.logdet(cov_t)
    return 0.5 * (tr + maha - 2 + logdet_s - logdet_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v3")
    ap.add_argument("--sims", nargs="*", default=[])
    ap.add_argument("--init", required=True, help="train3 checkpoint (e.g. models/shearnet_N4_nll.pth)")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher_split", default="train", choices=["train", "val"])
    ap.add_argument("--teacher_all", action="store_true")
    ap.add_argument("--distill_w", type=float, default=1.0)
    ap.add_argument("--teacher_bs", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps_per_epoch", type=int, default=500)
    ap.add_argument("--real_frac", type=float, default=0.2)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--aux_w", type=float, default=0.3)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no_select", action="store_true",
                    help="keep the final EMA weights (use when the teacher rows are the validation split)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t, noisy, clean, var, sig, rolls = C.load(a.data)
    tr, va, te = C.group_split(t, seed=0)
    init = torch.load(a.init, weights_only=False)
    ia = init["args"]
    s_mean, s_std = init["s_mean"], init["s_std"]
    norm = lambda S: ((S - s_mean) / s_std).astype(np.float32)
    real = Source(clean, t, sig, var=var)
    real.S = norm(real.S)
    sims = []
    for d in a.sims:
        st = pd.read_parquet(Path(d) / "table.parquet")
        sc = np.load(Path(d) / "clean.npy", mmap_mode="r")
        n = min(len(st), len(sc))
        src = Source(sc, st.iloc[:n].reset_index(drop=True), sig)
        src.S = norm(src.S)
        sims.append(src)

    # teacher rows: stored noisy stamps + teacher posterior (units of G_SCALE)
    T = np.load(a.teacher, allow_pickle=True)
    allowed = set((tr if a.teacher_split == "train" else va).tolist())
    keep = np.array([int(i) in allowed for i in T["idx"]])
    if not a.teacher_all and "source" in T.files:
        keep &= (T["source"] == 1)
        for f in ("flag_chi2", "flag_d2"):
            if f in T.files:
                keep &= ~T[f].astype(bool)
    keep &= np.all(np.isfinite(T["cov"].reshape(len(keep), -1)), 1)
    t_idx = T["idx"][keep].astype(int)
    t_mu = torch.from_numpy((T["pred"][keep] / C.G_SCALE).astype(np.float32))
    t_cov = torch.from_numpy((T["cov"][keep] / C.G_SCALE ** 2).astype(np.float32))
    print(f"teacher rows: {len(t_idx)} of {len(T['idx'])} ({a.teacher_split}); sims {sum(len(s.Y) for s in sims)}",
          flush=True)

    pre = CanonPreproc(sig, rolls, crop=ia["crop"], canon=not ia["no_canon"], kin=ia["kin"])
    model = ShearNet3(pre.n_ch, init["n_scal"], init["n_aux"], w=ia["width"])
    model.load_state_dict(init["state"])
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    train_rows = tr if a.teacher_split == "train" else np.setdiff1d(tr, [])   # truth NLL always on train rows
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    spe = a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe,
                                                pct_start=max(0.05, 3.0 / (a.epochs * spe)))

    def draw(nb):
        n_real = nb if not sims else int(round(nb * a.real_frac))
        parts = []
        if n_real:
            b = np.sort(rng.choice(train_rows, n_real, replace=False))
            parts.append((real.noisy(b, gen), real.S[b], real.Y[b], real.AUX[b]))
        if nb - n_real:
            s = sims[rng.integers(len(sims))]
            b = np.sort(rng.choice(len(s.Y), nb - n_real, replace=False))
            parts.append((s.noisy(b, gen), s.S[b], s.Y[b], s.AUX[b]))
        x = torch.cat([p[0] for p in parts])
        return x, *(torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in (1, 2, 3))

    def val_nll(m):
        mu, cov = run_eval(m, pre, noisy, real.S, va)
        y = real.Y[va] * C.G_SCALE
        r = mu - y
        nll = 0.5 * np.einsum("ni,nij,nj->n", r, np.linalg.inv(cov), r) + 0.5 * np.log(np.linalg.det(cov))
        return float(nll.mean())

    best, best_state, hist = 1e9, copy.deepcopy(ema.state_dict()), []
    print(f"start val_nll {val_nll(ema):.4f}", flush=True)
    for ep in range(a.epochs):
        model.train()
        t0, tn, tk = time.time(), 0.0, 0.0
        for _ in range(spe):
            x, S, y, aux_t = draw(a.bs)
            xin, ang = pre(x)
            mu, cp, aux = model(xin, torch.cat([S, ang], 1))
            nll = nll2(mu, cp, y).mean()
            loss = nll + a.aux_w * F.smooth_l1_loss(aux, aux_t)
            if a.distill_w > 0 and len(t_idx):
                j = np.sort(rng.choice(len(t_idx), min(a.teacher_bs, len(t_idx)), replace=False))
                rows = t_idx[j]
                xt = torch.from_numpy(np.asarray(noisy[rows], dtype=np.float32))   # the fit's own noisy stamps
                xin_t, ang_t = pre(xt)
                mu_t, cp_t, _ = model(xin_t, torch.cat([torch.from_numpy(real.S[rows]), ang_t], 1))
                kl = kl_teacher_student(mu_t, cp_t, t_mu[j], t_cov[j]).mean()
                loss = loss + a.distill_w * kl
                tk += kl.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tn += nll.item()
        vn = val_nll(ema)
        flag = ""
        if a.no_select or vn < best:
            best, best_state, flag = vn, copy.deepcopy(ema.state_dict()), " *"
        hist.append(dict(epoch=ep, train_nll=tn / spe, kl=tk / spe, val_nll=vn))
        print(f"ep {ep} train_nll {tn / spe:.4f} kl {tk / spe:.4f} val_nll {vn:.4f}{' (val = teacher rows)' if a.teacher_split == 'val' else ''} "
              f"{time.time() - t0:.0f}s{flag}", flush=True)
    ema.load_state_dict(best_state)
    torch.save(dict(init, state=best_state, args=dict(ia, distill=vars(a))), out / "model.pt")
    for name, idx in [("val", va), ("test", te)]:
        mu, cov = run_eval(ema, pre, noisy, real.S, idx)
        np.savez(out / f"pred_{name}.npz", idx=idx, pred=mu, cov=cov,
                 sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)), true=real.Y[idx] * C.G_SCALE)
    json.dump(dict(history=hist, args=vars(a)), open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
