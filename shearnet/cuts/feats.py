"""Observable (non-truth) per-galaxy features for the test split + per-galaxy Fisher information."""
import numpy as np, pandas as pd
t = pd.read_parquet('/home/claude/data/v3/table.parquet')
F = np.load('/home/claude/perf/fisher_test.npz'); idx = F['idx']
noisy = np.load('/home/claude/data/v3/noisy.npy', mmap_mode='r')
img = np.asarray(noisy[idx, 0] + noisy[idx, 1], dtype=float)          # F129 + F158 noisy stamps
n = img.shape[-1]; yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
def moments(I):                                         # adaptive Gaussian-weighted second moments
    x0 = y0 = 0.0; Mxx = Myy = 4.0; Mxy = 0.0
    for _ in range(30):
        dx, dy = xx - x0, yy - y0
        det = Mxx * Myy - Mxy ** 2
        w = np.exp(-0.5 * (Myy * dx ** 2 - 2 * Mxy * dx * dy + Mxx * dy ** 2) / det)
        S = (w * I).sum()
        if S <= 0: return np.nan, np.nan
        x0 += (w * I * dx).sum() / S; y0 += (w * I * dy).sum() / S
        a = 2 * (w * I * dx * dx).sum() / S; b = 2 * (w * I * dy * dy).sum() / S; c = 2 * (w * I * dx * dy).sum() / S
        if a <= 0.1 or b <= 0.1 or a * b - c * c <= 0: return np.nan, np.nan
        Mxx, Myy, Mxy = a, b, c
    T = Mxx + Myy; e = np.hypot(Mxx - Myy, 2 * Mxy) / T
    q = np.sqrt((1 - e) / (1 + e))
    return q, np.sqrt(T / 2)
qm = np.array([moments(I) for I in img])
r = t.iloc[idx]
df = pd.DataFrame(dict(
    idx=idx,
    q_obs=qm[:, 0], size_obs_px=qm[:, 1],
    line_snr_cat=(r['pop.f_line_obs_cgs'] / r['pop.f_line_sigma_cgs']).to_numpy(),
    line_flux_cat=r['pop.f_line_obs_cgs'].to_numpy(),
    img_snr_cat=(r['pop.flux_obs_f158_ujy'] / r['pop.flux_sigma_f158_ujy']).to_numpy(),
    snr_line_matched=r['snr.line_total'].to_numpy(),   # matched-filter SNR of the stamps (pipeline-measurable)
    snr_img_matched=r['snr.F158'].to_numpy(),
    logm_cat=r['pop.logm_obs'].to_numpy(), z_cat=r['jitter.z_cat'].to_numpy(),
    ew_cat=(r['pop.f_line_obs_cgs'] / r['pop.flux_obs_f158_ujy']).to_numpy(),
    cosi_true=r['truth.cosi'].to_numpy()))
aux = np.load('/home/claude/runs/N4/aux_test.npz'); pos = {v: i for i, v in enumerate(aux['idx'])}
s = np.array([pos[v] for v in idx])
df['cosi_N4'] = np.clip(aux['cosi'][s], 0, 1)
Ci = np.linalg.inv(aux['cov'][s]); df['sig_N4_claim'] = np.sqrt(2 / np.trace(Ci, axis1=1, axis2=2))
Fi = np.linalg.inv(F['cov']); df['info_F'] = np.trace(Fi, axis1=1, axis2=2) / 2    # sky info per component
df['neq_F'] = df.info_F * 0.26 ** 2                                                     # shape-noise-equivalent galaxies
df.to_parquet('feats_test.parquet'); print(df.describe().T[['mean', '50%', 'min', 'max']].round(3))
