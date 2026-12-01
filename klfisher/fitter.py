"""Realistic (no-truth) maximum-posterior shear estimator on fresh x10 simulations.

For each simulated galaxy (shear drawn U(-0.1, 0.1) per component in the galaxy frame):
  1. simulate noisy F129, F158 and 4 grism rolls with klmodel at the x10 SNR distribution;
  2. initialise everything from the data / priors only: windowed moments of the
     imaging give centroid, PA (mod pi), axis ratio -> cos i, size; amplitudes by linear
     least squares; v_circ from the (noisy) TF prior mean; g = 0;
  3. run least_squares from two starts (theta, theta + pi: the velocity sign), keep the better;
  4. record the estimate, its Gauss-Newton covariance, and the Fisher sigma at the truth.
Usage: python fitter.py <test_predictions.csv> N SEED out.npz
"""
import math
import sys
import time
import numpy as np
from scipy.optimize import least_squares
import klmodel as km
import fisher as f
import analyze as a

FREE = [k for k in f.PARAMS if k not in ("x_v", "y_v")]
PIX = km.PIX
SHEAR_PRIOR = 0.1     # weak Gaussian prior on each shear component (training prior scale)


def moments(img, win=2.5):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    im = np.clip(img, 0, None)
    for _ in range(3):
        w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / win ** 2) * im
        t = max(w.sum(), 1e-9)
        cx, cy = (w * xx).sum() / t, (w * yy).sum() / t
    w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (1.5 * win) ** 2) * im
    t = max(w.sum(), 1e-9)
    qxx = (w * (xx - cx) ** 2).sum() / t
    qyy = (w * (yy - cy) ** 2).sum() / t
    qxy = (w * (xx - cx) * (yy - cy)).sum() / t
    pa = 0.5 * math.atan2(2 * qxy, qxx - qyy)
    lam1 = 0.5 * (qxx + qyy) + math.sqrt(0.25 * (qxx - qyy) ** 2 + qxy ** 2)
    lam2 = 0.5 * (qxx + qyy) - math.sqrt(0.25 * (qxx - qyy) ** 2 + qxy ** 2)
    q = math.sqrt(max(lam2, 1e-6) / max(lam1, 1e-6))
    return cx, cy, pa, q, math.sqrt(max(lam1, 1e-6))


class Galaxy:
    def __init__(self, u_true, snr129, snr158, snrline, rng):
        self.ut = u_true
        m0 = km.render(f.to_model(u_true))
        self.ch0 = f.channels(m0)
        self.sig = {"F129": math.sqrt(np.sum(m0["F129"] ** 2)) / snr129,
                    "F158": math.sqrt(np.sum(m0["F158"] ** 2)) / snr158}
        sg = math.sqrt(sum(np.sum(m0[f"line_{j}"] ** 2) for j in range(4))) / snrline
        for j in range(4):
            self.sig[f"gr_{j}"] = sg
        self.data = {c: self.ch0[c] + self.sig[c] * rng.standard_normal(self.ch0[c].shape) for c in self.ch0}
        # prior centres a real galaxy would have (TF from mass etc.): truth + prior scatter
        self.mu = {k: u_true[k] + s * rng.standard_normal() for k, s in a.PRIORS.items()}
        # quantities known from the catalogue in the mocks
        self.fixed = {k: u_true[k] for k in ("z",)}
        self.snr = (snr129, snr158, snrline)

    def resid(self, x, base):
        u = dict(base)
        u.update(zip(FREE, x))
        if not (0.02 < u["cosi"] < 0.995) or u["gp"] ** 2 + u["gx"] ** 2 > 0.8:
            return self._bad
        ch = f.channels(km.render(f.to_model(u)))
        r = [((ch[c] - self.data[c]) / self.sig[c]).ravel() for c in ch]
        r.append(np.array([(u[k] - self.mu[k]) / s for k, s in a.PRIORS.items()]
                          + [u["gp"] / SHEAR_PRIOR, u["gx"] / SHEAR_PRIOR]))
        return np.concatenate(r)

    def init(self):
        img = self.data["F129"] / self.sig["F129"] + self.data["F158"] / self.sig["F158"]
        cx, cy, pa, q, size = moments(img)
        hr = 0.25
        c = math.sqrt(max(min((q * q - hr * hr) / (1 - hr * hr), 0.9), 0.05 ** 2))
        rs = max(size * PIX / 1.6, 0.06)
        u = dict(self.ut)          # copies non-free keys (z, ew...) only; free ones overwritten below
        u.update(gp=0.0, gx=0.0, cosi=c, theta=pa,
                 lnrs_img=math.log(rs), lnrs_ha=math.log(rs) + 0.12,
                 x_img=(cx - 15.5) * PIX, y_img=(cy - 15.5) * PIX,
                 x_ha=(cx - 15.5) * PIX, y_ha=(cy - 15.5) * PIX,
                 lnvcirc=self.mu["lnvcirc"], v0=0.0, lnhr=math.log(hr),
                 lnrv=math.log(rs) - 0.69, lnsigv=math.log(45.0), x_v=0.0, y_v=0.0)
        # amplitudes: linear least squares per block at the initial shape
        u.update(lnF_F129=0.0, lnF_F158=0.0, lnF_ha=0.0, lnF_cont=self.ut["lnF_cont"])
        m = km.render(f.to_model(u))
        for b in ("F129", "F158"):
            k = np.sum(m[b] * self.data[b]) / np.sum(m[b] ** 2)
            u["lnF_" + b] = math.log(max(k, 1e-3))
        L = np.concatenate([m[f"line_{j}"].ravel() for j in range(4)])
        Cc = np.concatenate([m[f"cont_{j}"].ravel() for j in range(4)])
        D = np.concatenate([self.data[f"gr_{j}"].ravel() for j in range(4)])
        A = np.stack([L, Cc], 1)
        coef = np.linalg.lstsq(A, D, rcond=None)[0]
        u["lnF_ha"] = math.log(max(coef[0], 1e-3))
        u["lnF_cont"] += math.log(max(coef[1], 1e-3))
        return u

    def fit(self):
        u0 = self.init()
        n = 6 * km.NPIX * km.NPIX + len(a.PRIORS) + 2
        self._bad = np.full(n, 1e3)
        scale = np.array([f.STEP.get(k, 0.01) * 5 for k in FREE])
        best = None
        img = self.data["F129"] / self.sig["F129"] + self.data["F158"] / self.sig["F158"]
        qmom = moments(img)[3]
        starts = (0.0, math.pi) + ((math.pi / 2, -math.pi / 2) if qmom > 0.75 else ())
        for dth in starts:
            u = dict(u0)
            u["theta"] = u0["theta"] + dth
            x0 = np.array([u[k] for k in FREE])
            r = least_squares(self.resid, x0, args=(u,), x_scale=scale, diff_step=1e-3, max_nfev=200)
            if best is None or r.cost < best[0].cost:
                best = (r, u)
        r, u = best
        J = r.jac
        try:
            cov = np.linalg.inv(J.T @ J)
            cg = cov[np.ix_([FREE.index("gp"), FREE.index("gx")], [FREE.index("gp"), FREE.index("gx")])]
        except np.linalg.LinAlgError:
            cg = np.full((2, 2), np.nan)
        est = dict(zip(FREE, r.x))
        return est, cg, float(r.cost), int(r.nfev)


def main():
    csv, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    rng = np.random.default_rng(seed)
    pop = f.sample_population(n, seed, csv)
    rows, ests = [], []
    t0 = time.time()
    for i, u in enumerate(pop):
        u = dict(u)
        u["gp"], u["gx"] = rng.uniform(-0.1, 0.1, 2)
        s158 = math.exp(math.log(62.0) + 0.72 * rng.standard_normal())
        sl = 10.0 * math.exp(max(math.log(15.0) + 0.565 * rng.standard_normal(), math.log(10.0)))
        g = Galaxy(u, 0.85 * s158, s158, sl, rng)
        est, cg, cost, nfev = g.fit()
        Fs = f.unit_fishers(u)
        Cf = a.cov_for(Fs["F129"], Fs["F158"], Fs["gr"], 0.85 * s158, s158, sl)
        # Fisher at the ESTIMATE (no truth used): same noise sigmas, template from the fit
        ue = dict(u)
        ue.update(est)
        Fe = f.unit_fishers(ue)
        me = km.render(f.to_model(ue))
        S129, S158 = np.sum(me["F129"] ** 2), np.sum(me["F158"] ** 2)
        Sl = sum(np.sum(me[f"line_{j}"] ** 2) for j in range(4))
        Ce = a.cov_for(Fe["F129"], Fe["F158"], Fe["gr"], math.sqrt(S129) / g.sig["F129"],
                       math.sqrt(S158) / g.sig["F158"], math.sqrt(Sl) / g.sig["gr_0"])
        ests.append([est[k] for k in FREE])
        rows.append([u["gp"], u["gx"], est["gp"], est["gx"], cg[0, 0], cg[1, 1], cg[0, 1],
                     Cf[0, 0], Cf[1, 1], Cf[0, 1], u["cosi"], est["cosi"], u["theta"], est["theta"],
                     sl, s158, cost, nfev, Ce[0, 0], Ce[1, 1], Ce[0, 1]])
        print(i, f"{time.time() - t0:.0f}s", np.round(rows[-1][:4], 4), "sigF", np.round(np.sqrt(rows[-1][7:9]), 4), flush=True)
        if i % 10 == 9 or i == n - 1:
            np.save(out, np.array(rows))
            np.save(out.replace(".npy", "_est.npy"), np.array(ests))


if __name__ == "__main__":
    main()
