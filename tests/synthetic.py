"""Synthetic alerts and light curves with known answers, for testing the scorers."""

import io

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
PIX = 0.2


def moffat(n, fwhm_px, beta=3.0, cy=None, cx=None):
    yy, xx = np.mgrid[0:n, 0:n]
    cy = (n - 1) / 2 if cy is None else cy
    cx = (n - 1) / 2 if cx is None else cx
    alpha = fwhm_px / (2 * np.sqrt(2 ** (1 / beta) - 1))
    p = (1 + ((xx - cx) ** 2 + (yy - cy) ** 2) / alpha ** 2) ** (-beta)
    return p / p.sum()


def _fits_bytes(img, unc, psf):
    from astropy.io import fits

    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(img.astype(np.float32)),
                  fits.ImageHDU(unc.astype(np.float32), name="UNCERT"),
                  fits.ImageHDU(psf.astype(np.float32), name="PSFIMAGE")]).writeto(buf)
    return buf.getvalue()


def make_cutout(flux=50000.0, sigma_as=0.41, coma_frac=0.0, tail_frac=0.0, tail_angle=30.0, noise=20.0, n=30):
    """Mimics a Rubin difference cutout: 30x30 image, UNCERT plane, 41x41 PSFIMAGE.
    The star-like part uses a Moffat profile (heavier wings than a Gaussian)."""
    s = sigma_as / PIX
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2 + RNG.uniform(-0.5, 0.5)
    r = np.hypot(xx - c, yy - c)
    psf = moffat(n, 2.355 * s, cy=c, cx=c)
    img = flux * (1 - coma_frac - tail_frac) * psf
    if coma_frac:
        coma = 1.0 / np.maximum(r, 0.7 * s)
        coma *= r < 0.45 * n
        img += flux * coma_frac * coma / coma.sum()
    if tail_frac:
        th = np.radians(tail_angle)
        u = (xx - c) * np.cos(th) + (yy - c) * np.sin(th)
        v = -(xx - c) * np.sin(th) + (yy - c) * np.cos(th)
        tail = (u > 0) * np.exp(-u / (4 * s)) * np.exp(-v ** 2 / (2 * (1.2 * s) ** 2))
        img += flux * tail_frac * tail / tail.sum()
    img += RNG.normal(0, noise, img.shape)
    return _fits_bytes(img, np.full(img.shape, noise), moffat(41, 2.355 * s))


def base_dia(i, flux=50000.0, band="r", broad=1.0, trail=0.5):
    psf_m = 0.41 ** 2
    return dict(diaSourceId=1000 + i, ssObjectId=5000 + i, midpointMjdTai=61370.1, band=band,
                psfFlux=flux, psfFluxErr=flux / 80, snr=80.0, trailFlux=np.nan, trailFluxErr=np.nan,
                trail_flag=True, trailLength=trail, apFlux=flux, apFluxErr=flux / 80,
                ixx=psf_m * broad ** 2 + 0.03 * (trail > 1), iyy=psf_m * broad ** 2, ixy=0.0,
                ixxPSF=psf_m, iyyPSF=psf_m, ixyPSF=0.0, extendedness=0.0,
                isDipole=False, shape_flag=False, centroid_flag=False, psfFlux_flag=False)


def mag_from_flux(f):
    return 31.4 - 2.5 * np.log10(f)


def base_ss(mag_pred_r, helio=2.5, topo=1.6, alpha=12.0):
    return dict(helioRange=helio, topoRange=topo, phaseAngle=alpha, ephVmag=mag_pred_r + 0.18,
                designation=None)


def make_alert_set():
    """Return (dia, ss, mpc, cutouts, expected_top_tag) for a small zoo."""
    f = 50000.0
    m = mag_from_flux(f)
    mb = dict(a=2.7, e=0.12, i=8.0, q=2.376, h=16.0, g=0.15, earth_moid=1.4)
    zoo = [
        ("plain_mb",      dict(), mb, dict(), ""),
        ("mbc",           dict(broad=1.6), mb, dict(coma_frac=0.5), "main_belt_comet_candidate"),
        ("tailed_mb",     dict(), mb, dict(tail_frac=0.35), "main_belt_comet_candidate"),
        ("outburst_neo",  dict(), dict(a=1.8, e=0.5, i=10, q=0.9, h=19, earth_moid=0.2), dict(), "active_neo"),
        ("retrograde",    dict(), dict(a=8.0, e=0.4, i=140, q=4.8, h=14, earth_moid=3.9), dict(), "retrograde"),
        ("hyperbolic",    dict(), dict(a=-5.0, e=1.4, i=40, q=2.0, h=15), dict(), "hyperbolic"),
        ("pha",           dict(), dict(a=1.3, e=0.4, i=5, q=0.78, h=20.5, earth_moid=0.01), dict(), "pha"),
        ("big_pha",       dict(), dict(a=1.3, e=0.4, i=5, q=0.78, h=17.0, earth_moid=0.03), dict(), "large_pha"),
        ("vatira",        dict(), dict(a=0.55, e=0.2, i=15, q=0.44, h=18), dict(), "vatira"),
        ("comet_fuzzy",   dict(broad=1.8), dict(a=3.5, e=0.6, i=12, q=1.4, h=12), dict(coma_frac=0.6), ""),
        ("damocloid",     dict(), dict(a=12.0, e=0.8, i=60, q=2.4, h=14), dict(), "damocloid"),
        ("fast_trailed",  dict(trail=4.0), mb, dict(), ""),
    ]
    dia, ss, mpc, cut, expect = [], [], [], [], []
    for k, (name, dkw, orb, ckw, exp) in enumerate(zoo):
        flux = f * (10 ** (0.4 * 2.3) if name == "outburst_neo" else 1.0)
        d = base_dia(k, flux=flux, **dkw)
        dia.append(d)
        s = base_ss(m)
        s["designation"] = "C/2026 Z9" if name == "comet_fuzzy" else f"2026 {name.upper()[:2]}{k}"
        ss.append(s)
        o = dict(orb)
        o["designation"] = s["designation"]
        mpc.append(o)
        cut.append(make_cutout(flux=flux, **ckw))
        expect.append((name, exp))
    idx = pd.RangeIndex(len(zoo))
    return (pd.DataFrame(dia, index=idx), pd.DataFrame(ss, index=idx), pd.DataFrame(mpc, index=idx),
            pd.Series(cut, index=idx), expect)


def make_lightcurve(name, n=60, nights=8, period_h=6.0, amp=0.3, H=17.0, outburst=0.0, noise=0.03, seed=0):
    """Pairs of visits ~33 min apart, a few times per night, over several nights."""
    rng = np.random.default_rng(seed)
    t = []
    start = 61370.0
    nights_used = np.sort(rng.choice(np.arange(0, 30), nights, replace=False))
    per = max(n // nights, 2)
    for nt in nights_used:
        base = start + nt + rng.uniform(0.0, 0.1)
        for j in range(per):
            t.append(base + j * 0.023 + rng.uniform(0, 0.004))
    t = np.array(t)
    bands = rng.choice(list("griz"), len(t))
    off = {"g": 0.28, "r": -0.18, "i": -0.29, "z": -0.30}
    helio = 2.4 + 0.002 * (t - start)
    topo = 1.5 + 0.004 * (t - start)
    alpha = 8 + 0.2 * (t - start)
    spin_f = 24.0 / period_h
    rot = (amp / 2) * np.cos(2 * np.pi * 2 * spin_f * t + 0.3)
    v = H + 5 * np.log10(helio * topo) + 0.035 * alpha + rot
    if outburst:
        v = np.where(t >= t.max() - 1.0, v - outburst, v)
    mag = v + np.array([off[b] for b in bands]) + rng.normal(0, noise, len(t))
    return pd.DataFrame(dict(designation=name, mjd=t, mag=mag, magerr=np.full(len(t), noise), band=bands,
                             helioRange=helio, topoRange=topo, phaseAngle=alpha))
