import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/kl_roman_nn_pilot_v2/shearnet')
from score import load_pred, sky_metrics
df = pd.read_parquet('feats_test_scored.parquet')
t = pd.read_parquet('/home/claude/data/v3/table.parquet', columns=['truth.theta_int'])
files = {'N4 (deployed)': '/home/claude/deploy/N4_inf_test.npz', 'hybrid (deployed)': '/home/claude/deploy/hyb_inf_test.npz'}
P = {}
for k, f in files.items():
    idx, pred, cov, true, pv = load_pred(f); pos = {v: i for i, v in enumerate(idx)}
    s = np.array([pos[v] for v in df.idx]); P[k] = (pred[s], cov[s], true[s], pv)
theta = t['truth.theta_int'].to_numpy()[df.idx]
med = lambda c: df[c].median()
cuts = {
  'all galaxies': np.ones(len(df), bool),
  'q_obs > 0.4': df.q_obs > 0.4,
  'q_obs > 0.5': df.q_obs > 0.5,
  'q_obs > 0.6': df.q_obs > 0.6,
  'line SNR > 150 (×10 units)': df.snr_line_matched > 150,
  'q_obs > 0.5 & line SNR > 130': (df.q_obs > 0.5) & (df.snr_line_matched > 130),
  'N4 claimed σ < 0.055': df.sig_N4_claim < 0.055,
  'N4 claimed σ < 0.05': df.sig_N4_claim < 0.05,
  'N4 cos i > 0.3': df.cosi_N4 > 0.3,
  'model: top 50%': df.score_model >= df.score_model.quantile(0.5),
}
I = df.neq_F.to_numpy()
print(f"{'cut':32s} {'kept':>6s} {'Fisher info':>11s} | " + ' | '.join(f'{k:^31s}' for k in files))
print(f"{'':32s} {'':>6s} {'retained':>11s} | " + ' | '.join(f"{'sky σ_eff':>10s} {'info retained':>14s}     " for _ in files))
base = {}
for name, m in cuts.items():
    m = np.asarray(m); row = f'{name:32s} {m.mean()*100:5.0f}% {I[m].sum()/I.sum()*100:10.0f}% |'
    for k in files:
        pred, cov, true, pv = P[k]
        sm = sky_metrics(pred[m], cov[m], true[m], theta[m], pv)
        info = m.sum() * (0.26 / sm['sig_sky_eff']) ** 2
        if name == 'all galaxies': base[k] = info
        row += f" {sm['sig_sky_eff']:10.4f} {info/base[k]*100:13.0f}%      |"
    print(row)
