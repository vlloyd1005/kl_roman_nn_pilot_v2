#!/usr/bin/env python3
"""shearnet v3, inclination-binned: train3.py's Gaussian-NLL model trained on ONE bin of
PREDICTED cos i (from an MSE/NLL model's auxiliary head, see predict_cosi.py).

Bins are given by --edges (cos i); --bin k trains on edges[k] <= cos i_pred < edges[k+1].
Training rows (real and simulated) are selected with a margin (--margin) on each side, so the
model also sees galaxies that the router may put in this bin by mistake; the router's cos i on the
training rows is in-sample (tighter than on new data) if the router was trained on them.
Validation (model selection) uses the exact bin.  Routing uses the SAME predicted cos i at
test time, so merge_bins.py can assemble one prediction file for the full val/test splits.
--route true uses the true cos i instead (an oracle, for comparison only).

Writes, besides model.pt / results.json:
  pred_{val,test}.npz      rows of the split in this bin (same format as train3.py + cosi_pred)
  pred_{val,test}_all.npz  the whole split (for merge_bins.py and out-of-bin checks)

Original train3 notes:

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
from predict_cosi import predict_data, predict_sims, load_model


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


def stacked_nll(mu, cp, y, N, pv=1.0, eps=1e-3):
    """NLL of N-galaxy likelihood stacks, computed exactly like the evaluation (plot_lik.stack).

    Galaxies in the batch are grouped greedily by nearest true shear.  For each galaxy the posterior
    precision P_i = Sigma_i^-1 under the N(0, pv) training prior gives the likelihood precision
    Lambda_i = P_i - I/pv and Lambda_i g_lik,i = P_i mu_i.  A stack has Lambda_s = sum Lambda_i,
    g_s = Lambda_s^-1 sum P_i mu_i and reference ref = Lambda_s^-1 sum Lambda_i y_i (the paper's Eq. 26),
    and contributes 0.5 (g_s - ref)^T Lambda_s (g_s - ref) - 0.5 log det Lambda_s.
    A bias shared by the galaxies of a stack does not average down, so it is penalised more than in
    the per-galaxy NLL.  Units: y, mu scaled by G_SCALE, so pv = 1 is the U(-0.1, 0.1) prior variance."""
    from plot_lik import groups_by_truth
    G = groups_by_truth(y.detach().cpu().numpy(), N, np.random.default_rng())
    if not G:
        return mu.new_zeros(())
    G = torch.as_tensor(np.stack(G))                             # (K, N)
    L = chol_cov(cp)
    P = torch.cholesky_inverse(L)                                 # Sigma^-1, (B,2,2)
    I = torch.eye(2, dtype=mu.dtype)
    Pg, mg, yg = P[G], mu[G], y[G]                               # (K,N,2,2), (K,N,2)
    Lam = Pg - I / pv
    Ls = Lam.sum(1) + eps * I                                     # (K,2,2)
    b = torch.einsum("knij,knj->ki", Pg, mg)
    r = torch.einsum("knij,knj->ki", Lam, yg)
    det = Ls[:, 0, 0] * Ls[:, 1, 1] - Ls[:, 0, 1] * Ls[:, 1, 0]
    ok = (det > 1e-6) & (Ls[:, 0, 0] > 0)                        # skip stacks with no information
    if not ok.any():
        return mu.new_zeros(())
    Ls, b, r, det = Ls[ok], b[ok], r[ok], det[ok]
    d = torch.linalg.solve(Ls, (b - r).unsqueeze(-1)).squeeze(-1)   # g_s - ref
    quad = torch.einsum("ki,kij,kj->k", d, Ls, d)
    return (0.5 * quad - 0.5 * torch.log(det)).mean()


def nll2(mu, cp, y):
    L = chol_cov(cp)
    r = (y - mu).unsqueeze(-1)
    z = torch.linalg.solve_triangular(L, r, upper=False).squeeze(-1)    # L z = r
    logdet = torch.log(L[:, 0, 0]) + torch.log(L[:, 1, 1])
    return 0.5 * (z ** 2).sum(1) + logdet


def tf_sini_feature(S_norm, ang, s_mean, s_std):
    """Observed Tully-Fisher inclination proxy: log10(|velocity gradient| x line size) - log10(v_TF).

    |G| (kinematic_features 'kin_amp') times the line-image size ~ the projected rotation speed v sin i
    (up to a constant), and v_TF (scalar 'pop.prior_vcirc_mu_kms', from the observed mass) is the
    expected circular speed, so the difference tracks log sin i.  Uses observed quantities only.
    ang columns 5+3 and 5+7 hold sign(x) log1p|x| of kin_amp and line_size."""
    amp = torch.expm1(ang[:, 8].abs())
    size = torch.expm1(ang[:, 12].abs())
    log_vtf = S_norm[:, 1] * float(s_std[1]) + float(s_mean[1])
    return (torch.log10(amp * size + 1e-6) - log_vtf)[:, None]


TF_MEAN, TF_STD = -3.12, 0.22          # feature normalisation (measured on v3; only a scale)


def run_eval(model, pre, X, S, idx, bs=512, TH=None, scal_fn=None):
    model.eval()
    mus, covs = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xin, ang = pre(torch.from_numpy(X[b]), None if TH is None else torch.from_numpy(TH[b]))
            Sb = torch.from_numpy(S[b])
            sin = torch.cat([Sb, ang], 1) if scal_fn is None else scal_fn(Sb, ang)
            mu, cp, _ = model(xin, sin)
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
    # --- inclination binning ---
    ap.add_argument("--cosi_ckpt", default="models/shearnet_E6.pt",
                    help="router: checkpoint whose aux head predicts cos i (MSE train2 or NLL train3)")
    ap.add_argument("--cosi_file", default=None, help="predict_cosi.py output for --data (computed if missing)")
    ap.add_argument("--sim_cosi_files", nargs="*", default=None,
                    help="predict_cosi.py outputs for each --sims dir, same order (computed if missing)")
    ap.add_argument("--edges", default="0,0.45,0.71414,1",
                    help="cos i bin edges; 0.71414 = sin i 0.7, so the last bin is the reporting cut")
    ap.add_argument("--bin", type=int, required=True, help="which bin to train (0-based)")
    ap.add_argument("--margin", type=float, default=0.05, help="widen the TRAINING selection by this in cos i")
    ap.add_argument("--route", choices=["pred", "true"], default="pred", help="bin on predicted or true cos i")
    ap.add_argument("--canon_true", action="store_true",
                    help="DIAGNOSTIC: rotate stamps by the TRUE intrinsic PA instead of the measured photometric one "
                         "(train and eval); tests whether the axis estimate limits g+")
    ap.add_argument("--stack_loss_w", type=float, default=0.0,
                    help="weight of the stacked-likelihood NLL (groups of --stack_n galaxies with the nearest true "
                         "shear in each batch), added to the per-galaxy NLL; targets bias shared within stacks")
    ap.add_argument("--stack_n", type=int, default=4)
    ap.add_argument("--tf_feature", action="store_true",
                    help="add an observed Tully-Fisher inclination proxy, log10(|v gradient| x size) - log10(v_TF), "
                         "as an extra scalar input (needs --kin); the warm start gets a zero-initialised input column")
    ap.add_argument("--canon_from", default=None,
                    help="rotate stamps by the axis that this frozen checkpoint (e.g. N4) PREDICTS from the observed "
                         "stamps and scalars, recomputed on every noisy training stamp; observed data only")
    a = ap.parse_args()
    assert not (a.canon_true and a.canon_from), "--canon_true and --canon_from are exclusive"

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t, noisy, clean, var, sig, rolls = C.load(a.data)
    tr, va, te = C.group_split(t, seed=0)
    real = Source(clean, t, sig, var=var)
    real.TH = t["truth.theta_int"].to_numpy(np.float32)
    real.S_raw = real.S.copy()                                   # observed scalars, before normalisation
    TH_real = real.TH if a.canon_true else None
    axis_model = None
    if a.canon_from:
        m0, pre0, sm0, ss0 = load_model(a.canon_from)
        for p_ in m0.parameters():
            p_.requires_grad_(False)

        def axis_model(x, s_raw):
            """Axis predicted by the frozen model from the observed stamps + scalars only."""
            with torch.no_grad():
                xin0, ang0 = pre0(x)
                s0 = torch.as_tensor(((s_raw - sm0) / ss0).astype(np.float32))
                _, _, aux0 = m0(xin0, torch.cat([s0, ang0], 1))
                return 0.5 * torch.atan2(aux0[:, 2], aux0[:, 1])

        # val/test: the axis predicted from each galaxy's STORED noisy stamp
        TH_real = np.full(len(t), np.nan, np.float32)
        ev = np.concatenate([va, te])
        for i in range(0, len(ev), 512):
            b = ev[i:i + 512]
            TH_real[b] = axis_model(torch.from_numpy(np.asarray(noisy[b])), real.S_raw[b]).numpy()
        th_err = np.degrees(np.abs(0.5 * np.angle(np.exp(2j * (TH_real[te] - real.TH[te])))))
        print(f"axis from {a.canon_from}: test median error {np.median(th_err):.1f} deg, "
              f">45 deg {np.mean(th_err > 45):.2f}", flush=True)

    # ---- routing: predicted cos i for every row ----
    edges = np.array([float(x) for x in a.edges.split(",")])
    lo, hi = edges[a.bin], edges[a.bin + 1]
    hi_inc = hi + (1e-9 if a.bin == len(edges) - 2 else 0.0)          # last bin includes cos i = 1
    def get_cosi(path, compute):
        if path and Path(path).exists():
            return np.load(path)["cosi"]
        print("computing router cos i ->", path, flush=True)
        c, ct = compute()[:2]
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, cosi=c, cosi_true=ct, ckpt=str(a.cosi_ckpt))
        return c
    cosi_true = t["truth.cosi"].to_numpy()
    cosi_pred = get_cosi(a.cosi_file, lambda: predict_data(a.cosi_ckpt, a.data))
    assert len(cosi_pred) == len(t), "cosi_file does not match --data"
    route = cosi_pred if a.route == "pred" else cosi_true
    in_bin = (route >= lo) & (route < hi_inc)
    in_train_sel = (route >= lo - a.margin) & (route < hi_inc + a.margin)
    tr_all = tr
    tr, va_b, te_b = tr[in_train_sel[tr]], va[in_bin[va]], te[in_bin[te]]
    nb = len(edges) - 1
    def binof(c):
        return np.clip(np.searchsorted(edges, c, side="right") - 1, 0, nb - 1)
    conf = np.zeros((nb, nb), int)                                       # rows: true bin, cols: routed bin
    np.add.at(conf, (binof(cosi_true[va]), binof(route[va])), 1)
    print(f"bin {a.bin}: {lo:.3f} <= cos i_{a.route} < {hi:.3f} (train margin {a.margin}); "
          f"train {len(tr)}/{len(tr_all)}, val {len(va_b)}/{len(va)}, test {len(te_b)}/{len(te)}", flush=True)
    print("val confusion (rows true bin, cols routed bin):\n", conf, flush=True)
    init = torch.load(a.init, weights_only=False) if a.init else None
    if init is not None and "s_mean" in init:
        s_mean, s_std = init["s_mean"], init["s_std"]          # keep the warm-start normalisation
    else:
        s_mean, s_std = real.S[tr].mean(0), real.S[tr].std(0)
    norm = lambda S: ((S - s_mean) / s_std).astype(np.float32)
    real.S = norm(real.S)
    sims, sim_pools = [], []
    sfiles = a.sim_cosi_files or [None] * len(a.sims)
    assert len(sfiles) == len(a.sims), "--sim_cosi_files must match --sims"
    for d, f in zip(a.sims, sfiles):
        st = pd.read_parquet(Path(d) / "table.parquet")
        sc = np.load(Path(d) / "clean.npy", mmap_mode="r")
        n = min(len(st), len(sc))
        src = Source(sc, st.iloc[:n].reset_index(drop=True), sig)
        src.S = norm(src.S)
        src.TH = st["truth.theta_int"].to_numpy(np.float32)[:n]
        src.S_raw = C.scalars(src.t)
        if a.route == "pred":
            c = get_cosi(f, lambda: predict_sims(a.cosi_ckpt, d, sig, seed=a.seed))[:n]
        else:
            c = st["truth.cosi"].to_numpy()[:n]
        pool = np.flatnonzero((c >= lo - a.margin) & (c < hi_inc + a.margin))
        print(f"sims {d}: {len(pool)}/{n} in bin (with margin)", flush=True)
        if len(pool):
            sims.append(src)
            sim_pools.append(pool)
    print(f"real train {len(tr)} val {len(va_b)} test {len(te_b)}; sims {sum(len(p) for p in sim_pools)}", flush=True)

    pre = CanonPreproc(sig, rolls, crop=a.crop, canon=not a.no_canon, kin=a.kin)
    n_scal = real.S.shape[1] + pre.n_ang + (1 if a.tf_feature else 0)
    assert not a.tf_feature or a.kin, "--tf_feature needs --kin"
    scal_fn = None
    if a.tf_feature:
        def scal_fn(Sb, ang):
            f = (tf_sini_feature(Sb, ang, s_mean, s_std) - TF_MEAN) / TF_STD
            return torch.cat([Sb, ang, f], 1)
    model = ShearNet3(pre.n_ch, n_scal, real.AUX.shape[1], w=a.width)
    if init is not None:
        st = dict(init["state"])
        w0 = st.get("scal.0.weight")
        if w0 is not None and w0.shape[1] == n_scal - 1 and a.tf_feature:
            # warm start: old inputs keep their weights, the new TF column starts at zero (same function)
            st["scal.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], 1, dtype=w0.dtype)], 1)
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
            b = np.sort(rng.choice(tr, n_real, replace=len(tr) < n_real))
            parts.append((real.noisy(b, gen), real.S[b], real.Y[b], real.AUX[b], real.TH[b], real.S_raw[b]))
        if nb - n_real:
            k = rng.integers(len(sims))
            s, pool = sims[k], sim_pools[k]
            b = np.sort(rng.choice(pool, nb - n_real, replace=len(pool) < nb - n_real))
            parts.append((s.noisy(b, gen), s.S[b], s.Y[b], s.AUX[b], s.TH[b], s.S_raw[b]))
        x = torch.cat([p[0] for p in parts])
        S, y, aux_t, th = (torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in (1, 2, 3, 4))
        if axis_model is not None:                     # predicted axis from this very noisy stamp
            th = axis_model(x, np.concatenate([p[5] for p in parts]))
        return x, S, y, aux_t, th

    def val_nll(m):
        mu, cov = run_eval(m, pre, noisy, real.S, va_b, TH=TH_real, scal_fn=scal_fn)
        y = real.Y[va_b] * C.G_SCALE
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
            x, S, y, aux_t, th = draw(a.bs)
            xin, ang = pre(x, th if (a.canon_true or a.canon_from) else None)
            mu, cp, aux = model(xin, torch.cat([S, ang], 1) if scal_fn is None else scal_fn(S, ang))
            nll = nll2(mu, cp, y).mean()
            loss = nll + a.aux_w * F.smooth_l1_loss(aux, aux_t)
            if a.stack_loss_w > 0:
                loss = loss + a.stack_loss_w * stacked_nll(mu, cp, y, a.stack_n)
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
                            n_scal=n_scal, n_aux=real.AUX.shape[1], head="chol",
                            edges=edges, bin=a.bin, route=a.route, tf_feature=a.tf_feature,
                            tf_norm=(TF_MEAN, TF_STD)), out / "model.pt")
        print(f"ep {ep:3d} train_nll {tot / spe:.4f} val_nll {vn:.4f} r_g+ {r[0]:.3f} r_gx {r[1]:.3f} "
              f"{time.time() - t0:.0f}s{flag}", flush=True)

    ema.load_state_dict(best_state)
    for name, idx_all, idx in [("val", va, va_b), ("test", te, te_b)]:
        mu, cov = run_eval(ema, pre, noisy, real.S, idx_all, TH=TH_real, scal_fn=scal_fn)
        sel = in_bin[idx_all]
        common = dict(sigma=np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], 1)), true=real.Y[idx_all] * C.G_SCALE,
                      cosi=cosi_pred[idx_all], cosi_true=cosi_true[idx_all])
        np.savez(out / f"pred_{name}_all.npz", idx=idx_all, pred=mu, cov=cov, in_bin=sel, **common)
        np.savez(out / f"pred_{name}.npz", idx=idx, pred=mu[sel], cov=cov[sel],
                 **{k: v[sel] for k, v in common.items()})
    json.dump(dict(history=hist, args=vars(a), edges=edges.tolist(), bin=a.bin,
                   n=dict(train=len(tr), val=len(va_b), test=len(te_b)), val_confusion=conf.tolist()),
              open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
