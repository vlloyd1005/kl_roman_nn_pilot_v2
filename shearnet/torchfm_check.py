"""Validate torchfm against forward.py (chi^2 of the difference in units of the noise) and time it."""
import sys, time, numpy as np, torch
import common as C, forward as FW
from torchfm import TorchFM, NF, SC
FW.CONV["img_fast"] = True
FW.load_psf_table("models/psf_os5.npz")
t, noisy, clean, var, sig, rolls = C.load(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/data/v3")
torch.set_num_threads(1)
tfm = TorchFM(rolls)
rows = np.random.default_rng(0).choice(len(t), 16, replace=False)
P = [FW.truth_dict(t.iloc[i]) for i in rows]
keys = P[0].keys()
pt = {k: torch.tensor([p[k] for p in P], dtype=torch.float64) for k in keys}
# 1. disk alone vs GalSim
p = P[0]
g = FW._disk(p["Halpha.flux"], p["Halpha.rscale"], p["h_over_r"], p["cosi"], p["theta_int"], p["g1"], p["g2"],
             p["Halpha.x0"], p["Halpha.y0"]).drawImage(nx=NF, ny=NF, scale=SC, method="no_pixel").array
d = tfm.disk(pt["Halpha.flux"][:1], pt["Halpha.rscale"][:1], pt["h_over_r"][:1], pt["cosi"][:1], pt["theta_int"][:1],
             pt["g1"][:1], pt["g2"][:1], pt["Halpha.x0"][:1], pt["Halpha.y0"][:1])[0].numpy()
print("disk: max |diff| / max", np.abs(d - g).max() / g.max(), " sums", d.sum(), g.sum())
# 2. full render vs forward.py
M = tfm.render(pt).numpy()
for n, i in enumerate(rows):
    ref = np.stack([FW.render_imaging(P[n], "F129"), FW.render_imaging(P[n], "F158")] +
                   [FW.render_grism(P[n], r) for r in rolls])
    c2 = ((M[n] - ref) ** 2 / var[i]).reshape(6, -1).sum(1)
    print(i, "chi2 diff per stamp", np.round(c2, 4))
# 3. timing (single thread): numpy/GalSim per galaxy vs torch batched
t0 = time.process_time()
for n in range(len(rows)):
    FW.render_imaging(P[n], "F129"); FW.render_imaging(P[n], "F158")
    for r in rolls:
        FW.render_grism(P[n], r)
tn = (time.process_time() - t0) / len(rows)
for dt in (torch.float64, torch.float32):
    tf = TorchFM(rolls, dtype=dt)
    ptd = {k: v.to(dt) for k, v in pt.items()}
    tf.render(ptd)
    t0 = time.process_time(); tf.render(ptd); tt = (time.process_time() - t0) / len(rows)
    print(f"per galaxy render: forward.py {tn*1e3:.1f} ms  torch({dt}) {tt*1e3:.1f} ms")
