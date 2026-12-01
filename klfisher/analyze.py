import numpy as np
from fisher import PARAMS

IDX = {k: i for i, k in enumerate(PARAMS)}
# Gaussian priors (sigma) in the fit parameterisation; the network/likelihood sees the same priors
PRIORS = dict(lnvcirc=0.1128, lnhr=0.322, lnrv=0.69, lnsigv=0.25, v0=125.0,
              x_img=0.11, y_img=0.11, x_ha=0.11, y_ha=0.11, lnrs_ha=0.46)


def cov_for(F129, F158, Fgr, snr129, snr158, snrline, priors=PRIORS, fixed=("x_v", "y_v"),
            free_vcen_prior=None):
    F = snr129 ** 2 * F129 + snr158 ** 2 * F158 + snrline ** 2 * Fgr
    F = F.copy()
    for k, s in priors.items():
        if s is not None:
            F[IDX[k], IDX[k]] += 1.0 / s ** 2
    keep = [i for i, k in enumerate(PARAMS) if k not in fixed]
    if free_vcen_prior is not None:
        for k in ("x_v", "y_v"):
            F[IDX[k], IDX[k]] += 1.0 / free_vcen_prior ** 2
    Fk = F[np.ix_(keep, keep)]
    C = np.linalg.pinv(Fk, rcond=1e-12, hermitian=True)
    names = [PARAMS[i] for i in keep]
    ig, ix = names.index("gp"), names.index("gx")
    return C[np.ix_([ig, ix], [ig, ix])]
