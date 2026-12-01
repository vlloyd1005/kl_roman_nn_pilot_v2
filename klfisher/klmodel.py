"""Lightweight numpy forward model of the v3 Roman KL mocks, for Fisher forecasts.

Mirrors shearnet/forward.py conventions (which were validated against the mocks):
  * imaging: inclined (thick) exponential disk, rotated by theta, sheared, shifted, PSF, 0.11" px
  * grism: stamp j = sky rotated by -roll_j; Halpha image (thick, same h/r) dispersed along +x,
    1.1 nm/px; per-pixel Doppler shift from a THIN sheared disk with arctan rotation curve,
    velocity field centred on the stamp origin; Gaussian line profile; flat continuum +-20 px.
Approximations (documented in the write-up):
  * Gaussian PSF with FWHM = PSF_K * lambda/D (+ pixel integration), not the Roman pupil PSF.
  * projected thick disk = elliptical exponential with q^2 = c^2 + (h/r)^2 s^2.
  * background-limited noise (photon term ignored).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import erf

PIX = 0.11
NPIX = 32
C_KMS = 299792.458
HA_NM = 656.461
DISP_NM = 1.1
D_TEL = 2.36
ROLLS = (0.0, 10.0, 167.0, 177.0)
OS = 4
PAD = 6
NF = (NPIX + 2 * PAD) * OS
SC = PIX / OS
import os
PSF_K = float(os.environ.get("PSF_K", "1.1"))   # FWHM = PSF_K * lambda / D (Gaussian approximation)
LAM_BAND = {"F129": 1290.0, "F158": 1580.0}

ax = (np.arange(NF) - (NF - 1) / 2) * SC
GX, GY = np.meshgrid(ax, ax)


def psf_sigma_fine(lam_nm):
    fwhm = PSF_K * lam_nm * 1e-9 / D_TEL * 206264.8
    return fwhm / 2.3548 / SC


def _rot(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def _bin(img):
    out = img.reshape(NF // OS, OS, NF // OS, OS).sum(axis=(1, 3))
    return out[PAD:PAD + NPIX, PAD:PAD + NPIX]


def _sky_to_gal(X, Y, g1, g2, theta, ox, oy):
    """sky coords -> projected-disk frame (x' along major axis), undoing shear then rotation."""
    S = np.array([[1 + g1, g2], [g2, 1 - g1]]) / math.sqrt(1 - g1 ** 2 - g2 ** 2)
    Si = np.linalg.inv(S)
    dx, dy = X - ox, Y - oy
    ux = Si[0, 0] * dx + Si[0, 1] * dy
    uy = Si[1, 0] * dx + Si[1, 1] * dy
    return _rot(ux, uy, -theta)


def _disk_img(X, Y, rs, q, g1, g2, theta, ox, oy):
    xp, yp = _sky_to_gal(X, Y, g1, g2, theta, ox, oy)
    r = np.sqrt(xp ** 2 + (yp / q) ** 2)
    return np.exp(-r / rs)


def sky_shear(p):
    """galaxy-frame (g+, gx) -> sky (g1, g2)."""
    g = (p["gp"] + 1j * p["gx"]) * np.exp(2j * p["theta"])
    return g.real, g.imag


def render(p):
    """Return dict of noiseless stamps (unit-ish amplitudes; amplitudes are free parameters).
    Keys: F129, F158, and for each roll j: line_j, cont_j."""
    c = min(max(p["cosi"], 1e-3), 0.999)
    s = math.sqrt(1 - c * c)
    q = math.sqrt(c * c + (p["hr"] * s) ** 2)
    g1, g2 = sky_shear(p)
    th = p["theta"]
    out = {}
    # imaging (shared centroid, shared rscale)
    base = _disk_img(GX, GY, p["rs_img"], q, g1, g2, th, p["x_img"], p["y_img"])
    for b in ("F129", "F158"):
        im = gaussian_filter(base, psf_sigma_fine(LAM_BAND[b]), mode="constant")
        out[b] = math.exp(p["lnF_" + b]) * _bin(im)
    lam_c = HA_NM * (1 + p["z"])
    dpx = DISP_NM / OS
    kv = lam_c / C_KMS / dpx                       # fine px per km/s
    sig = lam_c * p["sigv"] / C_KMS / dpx          # fine px
    psf_s = psf_sigma_fine(lam_c)
    hw = 20.0 * OS
    for j, roll in enumerate(ROLLS):
        psi = -math.radians(roll)
        thj = th + psi
        gc = (g1 + 1j * g2) * np.exp(2j * psi)
        g1j, g2j = gc.real, gc.imag
        lx, ly = _rot(p["x_ha"], p["y_ha"], psi)
        I = _disk_img(GX, GY, p["rs_ha"], q, g1j, g2j, thj, lx, ly)
        vx, vy = _rot(p.get("x_v", 0.0), p.get("y_v", 0.0), psi)
        xp, yp = _sky_to_gal(GX, GY, g1j, g2j, thj, vx, vy)
        R = np.hypot(xp, yp / c) + 1e-9
        vlos = p["v0"] + p["vcirc"] * (2 / math.pi) * np.arctan(R / p["rv"]) * s * xp / R
        shifts = kv * vlos
        K = int(np.ceil(np.abs(shifts).max() + 5 * sig)) + 1
        G = np.zeros_like(I)
        inv = 1.0 / (math.sqrt(2) * sig)
        for k in range(-K, K + 1):
            w = 0.5 * (erf((k + 0.5 - shifts) * inv) - erf((k - 0.5 - shifts) * inv))
            contrib = I * w
            if k >= 0:
                G[:, k:] += contrib[:, :NF - k]
            else:
                G[:, :k] += contrib[:, -k:]
        G = gaussian_filter(G, psf_s, mode="constant")
        out[f"line_{j}"] = math.exp(p["lnF_ha"]) * _bin(G)
        # continuum: imaging-shaped source, flat over +-20 native px
        cx, cy = _rot(p["x_img"], p["y_img"], psi)
        Ic = _disk_img(GX, GY, p["rs_img"], q, g1j, g2j, thj, cx, cy)
        cs = np.cumsum(np.pad(Ic, ((0, 0), (1, 0))), axis=1)
        xs = np.arange(NF)
        lo = np.clip(np.floor(xs - hw).astype(int), 0, NF)
        hi = np.clip(np.floor(xs + hw).astype(int) + 1, 0, NF)
        Cc = gaussian_filter(cs[:, hi] - cs[:, lo], psf_s, mode="constant")
        out[f"cont_{j}"] = math.exp(p["lnF_cont"]) * _bin(Cc)
    return out
