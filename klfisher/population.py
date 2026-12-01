"""Population-level shear precision from the per-galaxy Fisher matrices."""
import json
import numpy as np
import pandas as pd
import analyze as a

rng = np.random.default_rng(5)
Z = [np.load(f) for f in ("popA.npz", "popB.npz")]
F129 = np.concatenate([z["F129"] for z in Z])
F158 = np.concatenate([z["F158"] for z in Z])
Fgr = np.concatenate([z["gr"] for z in Z])
pop = pd.concat([pd.read_csv(f) for f in ("popA_pop.csv", "popB_pop.csv")], ignore_index=True)
N = len(pop)

# SNR draws at survey depth (x1), matching the v3 realised-SNR gates (x10 / 10):
#   line total p5/p50/p95 = 10.3 / 15.0 / 37.9, selection >= 10;  F158 19 / 62 / 203
ln_line = np.log(15.0) + 0.565 * rng.standard_normal(N * 20)
ln_line = ln_line[ln_line >= np.log(10.0)][:N]
snr_line1 = np.exp(ln_line)
snr158 = np.exp(np.log(62.0) + 0.72 * rng.standard_normal(N))
snr129 = 0.85 * snr158
pop["snr_line_x1"], pop["snr158"] = snr_line1, snr158
c = pop["cosi"].to_numpy()
th = pop["theta"].to_numpy()

SHAPE_NOISE = 0.26
SHEARNET_X10 = dict(gp=0.097, gx=0.044, bins={"0.05-0.3": (0.170, 0.181), "0.3-0.6": (0.191, 0.071),
                                               "0.6-0.95": (0.067, 0.044)})


def run(depth=1.0, img_scale=1.0, priors=a.PRIORS, fixed=("x_v", "y_v"), vcen=None, Fgr_=None):
    G = Fgr if Fgr_ is None else (Fgr_psf if isinstance(Fgr_, str) else Fgr_)
    covs = np.array([a.cov_for(F129[i], F158[i], G[i], img_scale * snr129[i], img_scale * snr158[i],
                               depth * snr_line1[i], priors=priors, fixed=fixed, free_vcen_prior=vcen)
                     for i in range(N)])
    return covs


def summarize(covs, mask=None):
    m = np.ones(N, bool) if mask is None else mask
    cv = covs[m]
    sp, sx = np.sqrt(cv[:, 0, 0]), np.sqrt(cv[:, 1, 1])
    # optimal weights: sigma_eff = (mean 1/sigma^2)^-1/2.  Cap per-galaxy sigma at the
    # shear-prior width so prior-dominated galaxies cannot be "infinitely" bad (they get ~0 weight anyway)
    eff = lambda s: float(np.mean(1.0 / s ** 2) ** -0.5)
    # sky shear: information matrix averaged over random PA -> per-component sigma
    info = np.array([np.trace(np.linalg.inv(C)) for C in cv])
    sky = float(np.sqrt(2.0 / np.mean(info)))
    sky_gx_only = float(np.sqrt(2.0 / np.mean(1.0 / sx ** 2)))
    return dict(n=int(m.sum()), med_gp=float(np.median(sp)), med_gx=float(np.median(sx)),
                eff_gp=eff(sp), eff_gx=eff(sx), eff_sky=sky, eff_sky_gx_only=sky_gx_only,
                gain_vs_shape_noise=(SHAPE_NOISE / sky) ** 2)


bins = {"0.05-0.3": (c < 0.3), "0.3-0.6": (c >= 0.3) & (c < 0.6), "0.6-0.95": c >= 0.6}
R = {}
for name, kw in {
    "x1": dict(depth=1.0), "x2": dict(depth=2.0), "x3": dict(depth=3.0), "x5": dict(depth=5.0),
    "x10": dict(depth=10.0), "x30": dict(depth=30.0),
    "x1_noTF": dict(depth=1.0, priors={**a.PRIORS, "lnvcirc": None}),
    "x10_noTF": dict(depth=10.0, priors={**a.PRIORS, "lnvcirc": None}),
    "x1_TF0.025dex": dict(depth=1.0, priors={**a.PRIORS, "lnvcirc": 0.025 * np.log(10)}),
    "x10_TF0.025dex": dict(depth=10.0, priors={**a.PRIORS, "lnvcirc": 0.025 * np.log(10)}),
    "x1_cosi_pop_prior": dict(depth=1.0, priors={**a.PRIORS, "cosi": 0.25}),
    "x10_cosi_pop_prior": dict(depth=10.0, priors={**a.PRIORS, "cosi": 0.25}),
    "imaging_only_cosi_pop_prior": dict(depth=1e-3, priors={**a.PRIORS, "cosi": 0.25}),
    "x1_hr_known": dict(depth=1.0, priors={**a.PRIORS, "lnhr": 0.03}),
    "x1_img_x2": dict(depth=1.0, img_scale=2.0),
    "x1_vcen_free": dict(depth=1.0, fixed=(), vcen=0.11),
    "x10_vcen_free": dict(depth=10.0, fixed=(), vcen=0.11),
}.items():
    cv = run(**kw)
    R[name] = {"all": summarize(cv), **{b: summarize(cv, m) for b, m in bins.items()}}
    if name in ("x1", "x10", "x5"):
        np.save(f"covs_{name}.npy", cv)
    print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in R[name]["all"].items()}), flush=True)

json.dump(R, open("results.json", "w"), indent=1)
pop.to_csv("pop_all.csv", index=False)
