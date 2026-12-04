"""Benchmark shearfit speed options on a fixed set of validation galaxies (CPU time per fit)."""
import sys, time, math, json, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/kl_roman_nn_pilot_v2/shearnet')
import common as C, forward as FW, shearfit as SF
cfg = json.loads(sys.argv[1]); out = sys.argv[2]; n = int(sys.argv[3]); part, nparts = int(sys.argv[4]), int(sys.argv[5])
FW.CONV['img_fast']=bool(cfg.pop('img_fast',False)); SF.OPTS.update(cfg)
FW.load_psf_table('/home/claude/kl_roman_nn_pilot_v2/shearnet/models/psf_os5.npz')
import warnings, galsim; warnings.simplefilter("error", galsim.errors.GalSimFFTSizeWarning)
t, noisy, clean, var, sig, rolls = C.load('/home/claude/data/v3')
P = np.load('/home/claude/runs/N4/aux_val.npz')
rng = np.random.default_rng(1); sel = np.sort(rng.choice(len(P['idx']), n, replace=False))[part::nparts]
res = []
for j in sel:
    i = int(P['idx'][j]); c = float(P['cosi'][j])
    init = dict(gp=float(P['pred'][j, 0]), gx=float(P['pred'][j, 1]), cosi=c, theta=float(P['theta'][j]),
                lnhr=math.log(float(P['hr'][j])), lnv=math.log(float(P['vsini'][j]) / math.sqrt(max(1 - c * c, 0.05))))
    t0 = time.process_time()
    x, cov, chi2 = SF.fit_one((t.iloc[i].to_dict(), noisy[i].astype(np.float64), var[i].astype(np.float64), list(rolls), init))
    dt = time.process_time() - t0
    res.append(dict(idx=i, est=x.tolist(), cov=cov.tolist(), chi2=chi2, cpu=dt, counts=SF.fit_one.last_counts))
    print(i, f'{dt:.1f}s', SF.fit_one.last_counts, f'chi2 {chi2:.4f}', flush=True)
json.dump(res, open(out, 'w'))
