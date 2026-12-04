import json, glob, numpy as np, sys, pandas as pd
sys.path.insert(0,'/home/claude/kl_roman_nn_pilot_v2/shearnet')
import shearfit as SF
t = pd.read_parquet('/home/claude/data/v3/table.parquet', columns=['truth.g_plus','truth.g_cross'])
def load(n):
    R = []
    for f in sorted(glob.glob(f'b_{n}_*.json')): R += json.load(open(f))
    return {r['idx']: r for r in R}
cfg = {'A': 'original (2-point Jacobian, tol 1e-8, all starts)', 'S': 'structured Jacobian + fast imaging',
       'T': 'tol 1e-5 + best start only', 'D': 'all of the above, best start', 'E': 'struct + fast imaging + tol 1e-5, all starts', 'R': 'struct + fast imaging + tol 1e-5, race starts'}
base = load('A')
for n in ['A', 'S', 'T', 'D', 'E', 'R']:
    R = load(n)
    ids = sorted(set(R) & set(base))
    cpu = np.array([R[i]['cpu'] for i in ids]); ev = np.array([R[i]['counts'] for i in ids])
    dchi = np.array([R[i]['chi2'] - base[i]['chi2'] for i in ids]) * 6150   # total chi2 difference
    g = np.array([R[i]['est'][:2] for i in ids]); g0 = np.array([base[i]['est'][:2] for i in ids])
    s0 = np.sqrt(np.array([np.diag(base[i]['cov']) for i in ids]))
    tr = t.loc[ids, ['truth.g_plus','truth.g_cross']].to_numpy()
    print(f"{n}: {cfg[n]}\n   n={len(ids)} CPU/fit median {np.median(cpu):.1f}s mean {cpu.mean():.1f}s  "
          f"speedup x{np.mean([base[i]['cpu'] for i in ids])/cpu.mean():.1f}  evals nfev/njev {ev.mean(0).round(1)}\n"
          f"   total chi2 vs original: median {np.median(dchi):+.2f}, max {dchi.max():+.2f}   "
          f"|delta g|/sigma median {np.median(np.abs(g-g0)/s0):.3f} max {np.max(np.abs(g-g0)/s0):.2f}  "
          f"rms error vs truth {np.sqrt(np.mean((g-tr)**2,0)).round(4)} (orig {np.sqrt(np.mean((g0-tr)**2,0)).round(4)})")
