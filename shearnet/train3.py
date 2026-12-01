#!/usr/bin/env python3
"""shearnet v3: Gaussian NLL with a full 2x2 covariance over (g+, gx).

Same network body / preprocessing as train2.ShearNet2, with the (mu, logsig) head
replaced by (mu, Cholesky factor):
    L = [[exp(a), 0], [b, exp(d)]],   Sigma = L L^T      (units of G_SCALE)
    loss = 0.5 r^T Sigma^-1 r + log det L  (+ aux_w * aux loss  + mse_w * MSE)
The mean is NOT detached: mean and covariance are trained jointly as a posterior,
so per-galaxy sigma and shrinkage are consistent (score.py de-shrinks per galaxy).

--init loads a train2 checkpoint (MSE weights): body, mu and aux heads are copied;
the Cholesky diagonal starts from the old logsig head, off-diagonal from zero.
Training draws fresh noise for every example; --sims optional (train2 format).
Writes pred_val.npz / pred_test.npz with pred, cov, sigma, true for score.py.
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
from train2 import ShearNet2, Source


class ShearNet3(ShearNet2):
    def __init__(self, cin, n_scal, n_aux, w=32, drop=0.2):
        super().__init__(cin, n_scal, n_aux, w=w, drop=drop)
        self.chol = nn.Linear(128, 3)

    def forward(self, x, s):
        h = self.pool(self.body(self.stem(x))).flatten(1)
        h = self.head(torch.cat([h, self.scal(s)], 1))
        return self.mu(h), self.chol(h), self.aux(h)


def chol_cov(cp):
    a = cp[:, 0].clamp(-5, 3)
    d = cp[:, 2].clamp(-5, 3)
    b = cp[:, 1]
    L = torch.zeros(len(cp), 2, 2, dtype=cp.dtype, device=cp.device)
    L[:, 0, 0] = torch.exp(a)
    L[:, 1, 0] = b
    L[:, 1, 1] = torch.exp(d)
    return L


def nll2(mu, cp, y):
    L = chol_cov(cp)
    r = (y - mu).unsqueeze(-1)
    z = torch.linalg.solve_triangular(L, r, upper=False).squeeze(-1)    # L z = r
    logdet = torch.log(L[:, 0, 0]) + torch.log(L[:, 1, 1])
    return 0.5 * (z ** 2).sum(1) + logdet


def run_eval(model, pre, X, S, idx, bs=512):
    model.eval()
    mus, covs = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xin, ang = pre(torch.from_numpy(X[b]))
            mu, cp, _ = model(xin, torch.cat([torch.from_numpy(S[b]), ang], 1))
            L = chol_cov(cp)
            mus.append(mu.numpy())
            covs.append((L @ L.transpose(1, 2)).numpy())
    return np.concatenate(mus) * C.G_SCALE, np.concatenate(covs) * C.G_SCALE ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v3", help="directory written by prep_data.py")
    ap.add_argument("--sims", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=0)
    ap.add_argument("--real_frac", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--crop", type=int, default=24)
    ap.add_argument("--aux_w", type=float, default=0.3)
    ap.add_argument("--mse_w", type=float, default=0.0)
    ap.add_argument("--init", default=None, help="train2 (MSE) or train3 checkpoint")
    ap.add_argument("--no_canon", action="store_true")
    ap.add_argument("--kin", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--train_only", default="", help="comma list of module prefixes to train (others frozen), e.g. head,mu,chol")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t, noisy, clean, var, sig, rolls = C.load(a.data)
    tr, va, te = C.group_split(t, seed=0)
    real = Source(clean, t, sig, var=var)
    init = torch.load(a.init, weights_only=False) if a.init else None
    if init is not None and "s_mean" in init:
        s_mean, s_std = init["s_mean"], init["s_std"]          # keep the warm-start normalisation
    else:
        s_mean, s_std = real.S[tr].mean(0), real.S[tr].std(0)
    norm = lambda S: ((S - s_mean) / s_std).astype(np.float32)
    real.S = norm(real.S)
    sims = []
    for d in a.sims:
        st = pd.read_parquet(Path(d) / "table.parquet")
        sc = np.load(Path(d) / "clean.npy", mmap_mode="r")
        n = min(len(st), len(sc))
        src = Source(sc, st.iloc[:n].reset_index(drop=True), sig)
        src.S = norm(src.S)
        sims.append(src)
    print(f"real train {len(tr)} val {len(va)} test {len(te)}; sims {sum(len(s.Y) for s in sims)}", flush=True)

    pre = CanonPreproc(sig, rolls, crop=a.crop, canon=not a.no_canon, kin=a.kin)
    n_scal = real.S.shape[1] + pre.n_ang
    model = ShearNet3(pre.n_ch, n_scal, real.AUX.shape[1], w=a.width)
    if init is not None:
        st = init["state"]
        missing, unexpected = model.load_state_dict(st, strict=False)
        if "chol.weight" not in st and "logsig.weight" in st:      # warm start from MSE head
            with torch.no_grad():
                model.chol.weight.zero_()
                model.chol.bias.zero_()
                model.chol.weight[0] = st["logsig.weight"][0]
                model.chol.bias[0] = st["logsig.bias"][0]
                model.chol.weight[2] = st["logsig.weight"][1]
                model.chol.bias[2] = st["logsig.bias"][1]
        print("init from", a.init, "missing", missing, "unexpected", unexpected, flush=True)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    if a.train_only:
        keep = tuple(a.train_only.split(","))
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(n_.startswith(keep))
        model.freeze_bn = True
    print("trainable params", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    spe = a.steps_per_epoch or math.ceil(len(tr) / a.bs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * spe,
                                                pct_start=max(0.05, 3.0 / (a.epochs * spe)))

    def draw(nb):
        n_real = nb if not sims else int(round(nb * a.real_frac))
        parts = []
        if n_real:
            b = np.sort(rng.choice(tr, n_real, replace=False))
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
        ci = np.linalg.inv(cov)
        nll = 0.5 * np.einsum("ni,nij,nj->n", r, ci, r) + 0.5 * np.log(np.linalg.det(cov))
        return float(nll.mean()), mu, cov, y

    best, best_state, hist = 1e9, None, []
    v0, *_ = val_nll(ema)
    print(f"start val_nll {v0:.4f}", flush=True)
    for ep in range(a.epochs):
        model.train()
        if a.train_only:                       # frozen body: keep BatchNorm statistics fixed too
            for mod in model.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        t0, tot = time.time(), 0.0
        for _ in range(spe):
            x, S, y, aux_t = draw(a.bs)
            xin, ang = pre(x)
            mu, cp, aux = model(xin, torch.cat([S, ang], 1))
            nll = nll2(mu, cp, y).mean()
            loss = nll + a.aux_w * F.smooth_l1_loss(aux, aux_t)
            if a.mse_w:
                loss = loss + a.mse_w * ((mu - y) ** 2).mean()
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
            tot += nll.item()
        if (ep + 1) % a.eval_every and ep != a.epochs - 1:
            print(f"ep {ep:3d} train_nll {tot / spe:.4f} {time.time() - t0:.0f}s", flush=True)
            continue
        vn, mu, cov, yv = val_nll(ema)
        r = [np.corrcoef(mu[:, k], yv[:, k])[0, 1] for k in range(2)]
        hist.append(dict(epoch=ep, train_nll=tot / spe, val_nll=vn, r_gp=r[0], r_gx=r[1]))
        flag = ""
        if vn < best:
            best, best_state, flag = vn, copy.deepcopy(ema.state_dict()), " *"
            torch.save(dict(state=best_state, args=vars(a), s_mean=s_mean, s_std=s_std, sig=sig, rolls=rolls,
                            n_scal=n_scal, n_aux=real.AUX.shape[1], head="chol"), out / "model.pt")
        print(f"ep {ep:3d} train_nll {tot / spe:.4f} val_nll {vn:.4f} r_g+ {r[0]:.3f} r_gx {r[1]:.3f} "
              f"{time.time() - t0:.0f}s{flag}", flush=True)

    ema.load_state_dict(best_state)
    for name, idx in [("val", va), ("test", te)]:
        mu, cov = run_eval(ema, pre, noisy, real.S, idx)
        np.savez(out / f"pred_{name}.npz", idx=idx, pred=mu, cov=cov,
                 sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)), true=real.Y[idx] * C.G_SCALE)
    json.dump(dict(history=hist, args=vars(a)), open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
