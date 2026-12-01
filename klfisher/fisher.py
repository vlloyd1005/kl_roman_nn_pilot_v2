"""Per-galaxy Fisher matrices for the v3 KL mocks (numpy forward model in klmodel.py).

For each galaxy we store unit-SNR Fisher matrices for the three data blocks
(F129, F158, grism = 4 rolls of line+continuum), so any depth can be formed later:
    F = SNR_129^2 F129_unit + SNR_158^2 F158_unit + SNR_line^2 Fgr_unit + priors
Noise is background-limited white noise; SNR is the matched-filter SNR of the
noiseless template (line-only template for the grism, summed over the 4 rolls),
which is how the v3 mocks define snr.* .
"""
import math
import sys
import numpy as np
import pandas as pd
import klmodel as km

PARAMS = ["gp", "gx", "cosi", "theta", "lnrs_img", "lnrs_ha", "x_img", "y_img",
          "x_ha", "y_ha", "lnvcirc", "v0", "lnhr", "lnrv", "lnsigv",
          "lnF_F129", "lnF_F158", "lnF_ha", "lnF_cont", "x_v", "y_v"]
STEP = dict(gp=0.004, gx=0.004, cosi=0.004, theta=0.004, lnrs_img=0.01, lnrs_ha=0.01,
            x_img=0.003, y_img=0.003, x_ha=0.003, y_ha=0.003, lnvcirc=0.01, v0=3.0,
            lnhr=0.03, lnrv=0.03, lnsigv=0.03, x_v=0.003, y_v=0.003)
AMP = {"lnF_F129": ["F129"], "lnF_F158": ["F158"],
       "lnF_ha": [f"line_{j}" for j in range(4)], "lnF_cont": [f"cont_{j}" for j in range(4)]}


def to_model(u):
    p = dict(u)
    for k in ("rs_img", "rs_ha", "vcirc", "hr", "rv", "sigv"):
        p[k] = math.exp(u["ln" + k])
    return p


def channels(m):
    """grism channel j = line_j + cont_j"""
    out = {"F129": m["F129"], "F158": m["F158"]}
    for j in range(4):
        out[f"gr_{j}"] = m[f"line_{j}"] + m[f"cont_{j}"]
    return out


def derivs(u):
    m0 = km.render(to_model(u))
    D = {}
    for k in PARAMS:
        if k in AMP:
            d = {c: np.zeros((km.NPIX, km.NPIX)) for c in ["F129", "F158"] + [f"gr_{j}" for j in range(4)]}
            for comp in AMP[k]:
                if comp.startswith("line") or comp.startswith("cont"):
                    d["gr_" + comp[-1]] += m0[comp]
                else:
                    d[comp] += m0[comp]
            D[k] = d
            continue
        h = STEP[k]
        up, dn = dict(u), dict(u)
        up[k] += h
        dn[k] -= h
        if k == "cosi":
            up[k] = min(up[k], 0.999)
            dn[k] = max(dn[k], 0.001)
            h = (up[k] - dn[k]) / 2
        cu, cd = channels(km.render(to_model(up))), channels(km.render(to_model(dn)))
        D[k] = {c: (cu[c] - cd[c]) / (2 * h) for c in cu}
    return m0, D


def unit_fishers(u):
    m0, D = derivs(u)
    n = len(PARAMS)
    S129 = np.sum(m0["F129"] ** 2)
    S158 = np.sum(m0["F158"] ** 2)
    Sline = sum(np.sum(m0[f"line_{j}"] ** 2) for j in range(4))
    out = {}
    for blk, chans, S in (("F129", ["F129"], S129), ("F158", ["F158"], S158),
                          ("gr", [f"gr_{j}" for j in range(4)], Sline)):
        F = np.zeros((n, n))
        V = np.array([np.concatenate([D[k][c].ravel() for c in chans]) for k in PARAMS])
        F = V @ V.T / S
        out[blk] = F
    return out


def sample_population(n, seed=0, csv=None):
    rng = np.random.default_rng(seed)
    t = pd.read_csv(csv)
    t = t.drop_duplicates("src_row").sample(n, random_state=seed, replace=False).reset_index(drop=True)
    rows = []
    for i in range(n):
        rs_img = math.exp(rng.normal(-1.782, 0.371))
        rs_img = max(rs_img, 0.085)            # r50 >= PSF FWHM selection
        u = dict(
            gp=0.0, gx=0.0,
            cosi=float(t["truth.cosi"][i]), theta=float(rng.uniform(0, 2 * math.pi)),
            lnrs_img=math.log(rs_img), lnrs_ha=math.log(rs_img) + rng.normal(0.12, 0.40),
            x_img=0.0, y_img=0.0, x_ha=0.0, y_ha=0.0, x_v=0.0, y_v=0.0,
            lnvcirc=math.log(float(t["truth.vel.vcirc"][i])), v0=0.0,
            lnhr=math.log(0.25) + rng.normal(0, 0.322),
            lnrv=math.log(rs_img) + rng.normal(-0.693, 0.69),
            lnsigv=math.log(max(rng.normal(45, 11.3), 10.0)),
            z=float(t["truth.z"][i]),
            lnF_F129=0.0, lnF_F158=0.0, lnF_ha=0.0,
        )
        ew_rest_nm = math.exp(rng.normal(math.log(10.0), 0.5))     # 100 A median
        ew_px = ew_rest_nm * (1 + u["z"]) / km.DISP_NM
        rs_ha = math.exp(u["lnrs_ha"])
        u["lnF_cont"] = math.log((rs_ha / rs_img) ** 2 * (40.0 / ew_px) / (2 * 20 * km.OS + 1))
        u["ew_rest_nm"] = ew_rest_nm
        rows.append(u)
    return rows


if __name__ == "__main__":
    import time
    csv, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    pop = sample_population(n, seed, csv)
    Fs = {"F129": [], "F158": [], "gr": []}
    t0 = time.time()
    for i, u in enumerate(pop):
        f = unit_fishers(u)
        for k in Fs:
            Fs[k].append(f[k])
        if i % 20 == 0:
            print(i, f"{time.time() - t0:.1f}s", flush=True)
    meta = pd.DataFrame(pop)
    np.savez(out, **{k: np.array(v) for k, v in Fs.items()}, params=np.array(PARAMS))
    meta.to_csv(out.replace(".npz", "_pop.csv"), index=False)
