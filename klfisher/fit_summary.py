import sys
import numpy as np

R = np.concatenate([np.load(p) for p in sys.argv[1:]])
gt, ge = R[:, 0:2], R[:, 2:4]
sF = np.sqrt(R[:, 7:9])
sJ = np.sqrt(np.abs(R[:, 4:6]))
res = ge - gt
pull = res / sF
print("N", len(R))
for k, nm in enumerate(["g+", "gx"]):
    # m, c from regression of estimate on truth
    A = np.column_stack([gt[:, k], np.ones(len(R))])
    (slope, c), *_ = np.linalg.lstsq(A, ge[:, k], rcond=None)
    w = 1 / sF[:, k] ** 2
    eff_bound = np.mean(w) ** -0.5
    # achieved sigma_eff with bound-optimal weights: weighted rms residual scaled like the bound
    ach = np.sqrt(np.sum(w ** 2 * res[:, k] ** 2) / np.sum(w) ** 2 * len(R))
    wj = 1 / np.clip(sJ[:, k], 1e-3, None) ** 2
    ach_j = np.sqrt(np.sum(wj ** 2 * res[:, k] ** 2) / np.sum(wj) ** 2 * len(R))
    if R.shape[1] > 18:
        sE = np.sqrt(np.abs(R[:, 18:20]))
        we = 1 / np.clip(sE[:, k], 1e-3, None) ** 2
        ach_e = np.sqrt(np.sum(we ** 2 * res[:, k] ** 2) / np.sum(we) ** 2 * len(R))
        print(f"   {nm}: achieved with Fisher-at-estimate weights = {ach_e:.4f}; median sigE/sigF = {np.median(sE[:, k] / sF[:, k]):.2f}")
    robust = 1.4826 * np.median(np.abs(pull[:, k] - np.median(pull[:, k])))
    print(f"{nm}: m={slope - 1:+.3f} c={c:+.4f}  sigma_eff bound={eff_bound:.4f} achieved(bound wts)={ach:.4f} "
          f"achieved(own wts)={ach_j:.4f}  pull std={pull[:, k].std():.2f} robust={robust:.2f} "
          f"|pull|>4: {np.mean(np.abs(pull[:, k]) > 4):.2f}")
info_b = np.mean(1 / sF[:, 0] ** 2 + 1 / sF[:, 1] ** 2)
print("sky bound", np.sqrt(2 / info_b))
