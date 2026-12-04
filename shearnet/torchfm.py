"""Batched, differentiable (PyTorch) re-implementation of forward.py — prototype.

Renders many galaxies at once and gives exact derivatives by autograd, the ingredients for a
much faster fit (and, on a GPU, for fitting thousands of galaxies in parallel).

Same conventions as forward.py (CONV): the disk is GalSim's InclinedExponential (exponential
radial profile, sech^2 vertical profile with scale height h = (h/r) r_s), evaluated analytically
in Fourier space on the same fine grid (os = 5, 8 native pixels of padding), rotated by theta,
sheared by (g1, g2) and shifted; imaging = disk x (PSF x pixel) kernel sampled at native pixel
centres (forward.py img_fast path); grism = H-alpha line image shifted along x by the
line-of-sight velocity (thin arctan disk, velocity field centred on the stamp origin) with a
Gaussian line profile, plus a flat continuum, convolved with the per-wavelength PSF and binned.

Validated against forward.py pixel by pixel in torchfm_check.py.
"""
import math

import numpy as np
import torch

import forward as FW

PIX, NPIX, OS, PAD = FW.PIX, FW.NPIX, 5, 8
NF = (NPIX + 2 * PAD) * OS            # 240 fine pixels
SC = PIX / OS


class TorchFM:
    def __init__(self, rolls, dtype=torch.float64, psf_table=None):
        self.dt = dtype
        self.rolls = list(rolls)
        cv = FW.CONV
        self.cv = cv
        ax = (torch.arange(NF, dtype=dtype) - (NF - 1) / 2) * SC
        self.Y, self.X = torch.meshgrid(ax, ax, indexing="ij")          # rows = y, cols = x
        k = 2 * math.pi * torch.fft.fftfreq(NF, d=SC, dtype=dtype)
        kr = 2 * math.pi * torch.fft.rfftfreq(NF, d=SC, dtype=dtype)
        self.KY, self.KX = torch.meshgrid(k, kr, indexing="ij")     # half plane: the image is real
        self.o = (NF - 1) / 2 * SC
        self.cidx = OS * (torch.arange(NPIX) + PAD) + (OS - 1) // 2
        # imaging kernels (PSF x pixel), FFT at the padded size
        self.img_kft = {}
        for band, gb in (("F129", "J129"), ("F158", "H158")):
            ker = FW._img_kernel(gb, OS, cv["psf_bin"])
            self.img_kft[band] = self._kernel_fft(ker)
        if psf_table:
            FW.load_psf_table(psf_table)
        self._grism_kft = {}

    # ---------------------------------------------------------------- helpers
    def _kernel_fft(self, ker):
        k0 = ker.shape[0]
        s = NF + k0 - 1
        return torch.fft.rfft2(torch.as_tensor(ker, dtype=self.dt), s=(s, s)), k0

    def _conv(self, img, kft):
        """same-size linear convolution, matching forward._fft_conv; img (B, NF, NF)."""
        kf, k0 = kft
        s = NF + k0 - 1
        f = torch.fft.irfft2(torch.fft.rfft2(img, s=(s, s)) * kf, s=(s, s))
        o = (k0 - 1) // 2
        return f[..., o:o + NF, o:o + NF]

    def grism_kft(self, lam_key):
        if lam_key not in self._grism_kft:
            self._grism_kft[lam_key] = self._kernel_fft(FW._psf_kernel(lam_key, OS, self.cv["psf_bin"]))
        return self._grism_kft[lam_key]

    def disk(self, flux, rs, hr, cosi, theta, g1, g2, x0, y0):
        """GalSim InclinedExponential(...).rotate(theta).shear(g1, g2).shift(x0, y0), drawn
        no_pixel on the fine grid. All arguments are (B,) tensors. Returns (B, NF, NF)."""
        b = lambda t: t[:, None, None]
        nrm = torch.sqrt(1 - g1 ** 2 - g2 ** 2)
        # S k with S = [[1+g1, g2], [g2, 1-g1]] / sqrt(1 - |g|^2)
        skx = (b(1 + g1) * self.KX + b(g2) * self.KY) / b(nrm)
        sky = (b(g2) * self.KX + b(1 - g1) * self.KY) / b(nrm)
        c, s = torch.cos(theta), torch.sin(theta)
        kx = b(c) * skx + b(s) * sky                  # R(theta)^T (S k)
        ky = -b(s) * skx + b(c) * sky
        sin_i = torch.sqrt(torch.clamp(1 - cosi ** 2, min=0.0))
        rr = b(rs) ** 2 * (kx ** 2 + ky ** 2 * b(cosi) ** 2)
        base = (1 + rr) ** -1.5
        u = 0.5 * math.pi * b(hr * rs * sin_i) * ky
        au = torch.abs(u)
        vert = torch.where(au < 1e-4, 1 - u ** 2 / 6, u / torch.sinh(torch.where(au < 1e-4, torch.ones_like(u), u)))
        vert = torch.where(au > 300, torch.zeros_like(vert), vert)
        ph = -(self.KX * b(x0 + self.o) + self.KY * b(y0 + self.o))
        Fk = b(flux) * base * vert * torch.polar(torch.ones_like(ph), ph)
        return torch.fft.irfft2(Fk, s=(NF, NF))

    # ---------------------------------------------------------------- imaging
    def imaging(self, p, band):
        I = self.disk(p[f"{band}.flux"], p[f"{band}.rscale"], p["h_over_r"], p["cosi"], p["theta_int"],
                      p["g1"], p["g2"], p[f"{band}.x0"], p[f"{band}.y0"])
        out = self._conv(I, self.img_kft[band]) * OS ** 2
        return out[:, self.cidx][:, :, self.cidx]

    # ---------------------------------------------------------------- grism
    def grism(self, p, roll_deg, components=("line", "cont"), lam_keys=None):
        cv = self.cv
        b = lambda t: t[:, None, None]
        psi = cv["roll_sign"] * math.radians(roll_deg)
        cp, sp = math.cos(psi), math.sin(psi)
        th = p["theta_int"] + psi
        c2, s2 = math.cos(2 * psi), math.sin(2 * psi)
        g1 = p["g1"] * c2 - p["g2"] * s2
        g2 = p["g1"] * s2 + p["g2"] * c2
        lam_c = cv["ha_nm"] * (1 + p["z"])
        dpx = FW.DISP_NM / OS
        out = torch.zeros(len(th), NF, NF, dtype=self.dt)
        if "line" in components:
            lx0 = cp * p["Halpha.x0"] - sp * p["Halpha.y0"]
            ly0 = sp * p["Halpha.x0"] + cp * p["Halpha.y0"]
            I = self.disk(p["Halpha.flux"], p["Halpha.rscale"], p["h_over_r"], p["cosi"], th, g1, g2, lx0, ly0)
            nrm = torch.sqrt(1 - g1 ** 2 - g2 ** 2)
            # Si = S^-1 = [[1-g1, -g2], [-g2, 1+g1]] / sqrt(1-|g|^2)
            ux = (b(1 - g1) * self.X - b(g2) * self.Y) / b(nrm)
            uy = (-b(g2) * self.X + b(1 + g1) * self.Y) / b(nrm)
            ct, st = torch.cos(th), torch.sin(th)
            xp = b(ct) * ux + b(st) * uy                # rotate by -th
            yp = -b(st) * ux + b(ct) * uy
            c = torch.clamp(p["cosi"], 1e-3, 1.0)
            sn = torch.sqrt(1 - c * c)
            Rr = torch.sqrt(xp ** 2 + (yp / b(c)) ** 2) + 1e-9
            vrot = cv["vscale"] * b(p["vel.vcirc"]) * (2 / math.pi) * torch.atan(Rr / b(cv["rv_scale"] * p["vel.rscale"]))
            sig = lam_c * torch.sqrt(p["Halpha.dispersion"] ** 2 + cv["lsf_kms"] ** 2) / FW.C_KMS / dpx
            kv = cv["disp_sign"] * lam_c / FW.C_KMS / dpx
            base = kv * cv["v0_sign"] * p["vel.v0"] + cv["lam_off_pix"] * OS
            shifts = b(base) + b(kv) * cv["vel_sign"] * vrot * b(sn) * xp / Rr
            K = int(math.ceil(float(shifts.detach().abs().amax()) + 5 * float(sig.detach().max()))) + 1
            G = torch.zeros_like(I)
            for k in range(-K, K + 1):
                contrib = I * torch.exp(-0.5 * ((k - shifts) / b(sig)) ** 2)
                if k >= 0:
                    G[:, :, k:] = G[:, :, k:] + contrib[:, :, :NF - k]
                else:
                    G[:, :, :k] = G[:, :, :k] + contrib[:, :, -k:]
            out = out + cv["amp_line"] * G / b(math.sqrt(2 * math.pi) * sig)
        if "cont" in components:
            cx0 = cp * p["Halpha.cont.x0"] - sp * p["Halpha.cont.y0"]
            cy0 = sp * p["Halpha.cont.x0"] + cp * p["Halpha.cont.y0"]
            Ic = self.disk(p["Halpha.cont.flux_per_nm"], p["Halpha.cont.rscale"], p["h_over_r"], p["cosi"], th,
                           g1, g2, cx0, cy0)
            hw = cv["cont_halfwidth_pix"] * OS
            cs = torch.cumsum(torch.nn.functional.pad(Ic, (1, 0)), dim=2)
            xs = np.arange(NF)
            lo = torch.as_tensor(np.clip(np.floor(xs - hw).astype(int), 0, NF))
            hi = torch.as_tensor(np.clip(np.floor(xs + hw).astype(int) + 1, 0, NF))
            out = out + cv["amp_cont"] * (cs[:, :, hi] - cs[:, :, lo]) * dpx
        # PSF per galaxy (wavelength-dependent): group galaxies by kernel
        if lam_keys is None:
            lam_keys = [int(round(float(l) / 5.0) * 5) for l in lam_c]
        res = torch.empty_like(out)
        for key in set(lam_keys):
            sel = [i for i, k_ in enumerate(lam_keys) if k_ == key]
            res[sel] = self._conv(out[sel], self.grism_kft(key))
        res = res.reshape(-1, NF // OS, OS, NF // OS, OS).sum((2, 4))
        return res[:, PAD:PAD + NPIX, PAD:PAD + NPIX]

    def render(self, p, components=("F129", "F158", "line", "cont")):
        """(B, 6, 32, 32) model stamps."""
        lam_keys = [int(round(float(l) / 5.0) * 5) for l in self.cv["ha_nm"] * (1 + p["z"])]
        chans = [self.imaging(p, "F129"), self.imaging(p, "F158")]
        gcomp = tuple(c for c in ("line", "cont") if c in components)
        chans += [self.grism(p, r, gcomp, lam_keys) for r in self.rolls]
        return torch.stack(chans, 1)
