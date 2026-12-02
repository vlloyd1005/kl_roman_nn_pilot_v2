"""Per-galaxy Fisher (Cramer-Rao) covariance of (g+, gx) for actual v3 x10 rows,
evaluated at each row's truth parameters and realized SNRs (klfisher forward model,
Gaussian-PSF approximation; no shear prior, so it is a likelihood bound).

    python fisher_rows.py runs/N4/aux_test.npz data/v3 runs/fisher/fisher_test_p0.npz 0 8
    (run parts 0..7 in parallel, then merge with --merge)
    python fisher_rows.py --merge runs/fisher/fisher_test.npz runs/fisher/fisher_test_p*.npz
About 3 s per galaxy per core."""
import sys, math, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "klfisher"))
if sys.argv[1] == "--merge":
    zs = [np.load(f) for f in sys.argv[3:]]
    idx = np.concatenate([z["idx"] for z in zs]); cov = np.concatenate([z["cov"] for z in zs]); o = np.argsort(idx)
    np.savez(sys.argv[2], idx=idx[o], cov=cov[o]); print("merged", len(idx)); sys.exit()
import klmodel as km, fisher as fz, analyze as an
idx = np.load(sys.argv[1])['idx']; data = sys.argv[2]; out = sys.argv[3]; part, nparts = int(sys.argv[4]), int(sys.argv[5])
Path(out).parent.mkdir(parents=True, exist_ok=True)
t = pd.read_parquet(Path(data) / 'table.parquet')
idx = idx[part::nparts]
C = np.zeros((len(idx), 2, 2)); t0 = time.time()
for n, i in enumerate(idx):
    r = t.iloc[i]
    rs_img, rs_ha = r['truth.F129.rscale'], r['truth.Halpha.rscale']
    ew_px = r['truth.Halpha.flux'] / r['truth.Halpha.cont.flux_per_nm'] / km.DISP_NM
    u = dict(gp=r['truth.g_plus'], gx=r['truth.g_cross'], cosi=float(np.clip(r['truth.cosi'], .01, .99)),
             theta=r['truth.theta_int'], lnrs_img=math.log(rs_img), lnrs_ha=math.log(rs_ha),
             x_img=r['truth.F129.x0'], y_img=r['truth.F129.y0'], x_ha=r['truth.Halpha.x0'], y_ha=r['truth.Halpha.y0'],
             x_v=0.0, y_v=0.0, lnvcirc=math.log(r['truth.vel.vcirc']), v0=r['truth.vel.v0'],
             lnhr=math.log(r['truth.h_over_r']), lnrv=math.log(r['truth.vel.rscale']),
             lnsigv=math.log(max(r['truth.Halpha.dispersion'], 5.0)), z=r['truth.z'],
             lnF_F129=0.0, lnF_F158=0.0, lnF_ha=0.0,
             lnF_cont=math.log((rs_ha / rs_img) ** 2 * 41.0 / (ew_px * (2 * 20 * km.OS + 1))))
    f = fz.unit_fishers(u)
    C[n] = an.cov_for(f['F129'], f['F158'], f['gr'], r['snr.F129'], r['snr.F158'], r['snr.line_total'])
    if n % 50 == 0: print(n, len(idx), '%.1fs/gal' % ((time.time() - t0) / (n + 1)), flush=True)
np.savez(out, idx=idx, cov=C)
