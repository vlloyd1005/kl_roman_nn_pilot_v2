import numpy as np, pandas as pd
from scipy.stats import spearmanr
df = pd.read_parquet('feats_test.parquet').dropna()
y = np.log10(df.neq_F)
I = df.neq_F.to_numpy(); tot = I.sum()
o = np.sort(I)[::-1]; c = np.cumsum(o) / tot
for f in (0.1, 0.2, 0.3, 0.5): print(f'top {f*100:.0f}% of galaxies (oracle) hold {c[int(f*len(o))-1]*100:.0f}% of Fisher info')
feats = ['snr_line_matched', 'line_snr_cat', 'snr_img_matched', 'img_snr_cat', 'q_obs', 'size_obs_px', 'z_cat', 'logm_cat',
         'cosi_N4', 'sig_N4_claim']
print('\nSpearman rank correlation with per-galaxy Fisher information:')
for f in feats + ['cosi_true']:
    print(f'  {f:18s} {spearmanr(df[f], y).correlation:+.2f}')
# 2-fold cross-validated linear model for log info using observables only
X = np.column_stack([np.log10(df.snr_line_matched), np.log10(df.snr_img_matched), df.q_obs, df.q_obs ** 2,
                     np.log10(df.size_obs_px), df.z_cat, df.logm_cat, np.ones(len(df))])
rng = np.random.default_rng(0); fold = rng.integers(0, 2, len(df)); pred = np.zeros(len(df))
for k in (0, 1):
    b, *_ = np.linalg.lstsq(X[fold != k], y[fold != k], rcond=None); pred[fold == k] = X[fold == k] @ b
b_all, *_ = np.linalg.lstsq(X, y, rcond=None)
print('\nobservable-only model (2-fold CV): Spearman %.2f, R^2 %.2f' % (spearmanr(pred, y).correlation, 1 - np.var(y - pred) / np.var(y)))
print('coefficients [log line SNR, log img SNR, q, q^2, log size, z, logm, const]:', np.round(b_all, 3))
df['score_model'] = pred
def retain(score, keep):
    th = np.quantile(score, 1 - keep); m = score >= th
    return I[m].sum() / tot
print('\nFisher information retained when keeping the best X% by each observable ranking:')
rank = {'oracle (true Fisher)': y.to_numpy(), 'model (observables)': pred, 'N4 claimed sigma': -df.sig_N4_claim.to_numpy(),
        'line SNR (matched)': df.snr_line_matched.to_numpy(), 'image SNR (matched)': df.snr_img_matched.to_numpy(),
        'q_obs (rounder first)': df.q_obs.to_numpy(), 'size': df.size_obs_px.to_numpy(), 'catalog line SNR': df.line_snr_cat.to_numpy()}
print(' ' * 24 + ''.join(f'{k:>8.0%}' for k in (0.25, 0.5, 0.75)))
for k, s in rank.items(): print(f'  {k:22s}' + ''.join(f'{retain(s, f)*100:7.0f}%' for f in (0.25, 0.5, 0.75)))
df.to_parquet('feats_test_scored.parquet')
