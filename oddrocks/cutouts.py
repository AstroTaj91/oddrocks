"""Image tests on the difference cutout that ships with every alert.

Rubin's cutout FITS holds three HDUs: the 30x30 difference image, its
per-pixel uncertainty (UNCERT), and the PSF model for that spot (PSFIMAGE).
An inactive asteroid in a difference image is just the PSF scaled to its
brightness (the template does not contain it). So:

1. scale the PSF to the object's core flux and subtract it;
2. extra light left in a ring around the core = coma;
3. extra light left on one side = tail.

Fast movers smear into trails that the PSF does not model, so the test is
skipped when the trail is longer than ~2 FWHM.
"""

import io

import numpy as np

PIXEL_SCALE = 0.2  # arcsec per LSSTCam pixel


def _gaussian_psf(sigma_px, n=41):
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    g = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * sigma_px ** 2))
    return g / g.sum()


def _load(cutout):
    """Return (image, uncertainty or None, psf or None)."""
    if cutout is None:
        return None, None, None
    if isinstance(cutout, np.ndarray):
        return cutout.astype(float), None, None
    try:
        from astropy.io import fits

        with fits.open(io.BytesIO(bytes(cutout)), ignore_missing_simple=True) as hdul:
            img = unc = psf = None
            for hdu in hdul:
                if hdu.data is None or np.ndim(hdu.data) != 2:
                    continue
                name = (hdu.name or "").upper()
                if name == "UNCERT":
                    unc = np.asarray(hdu.data, float)
                elif name == "PSFIMAGE":
                    psf = np.asarray(hdu.data, float)
                elif img is None:
                    img = np.asarray(hdu.data, float)
            return img, unc, psf
    except Exception:
        return None, None, None


def _shift_psf(psf, shape, cy, cx):
    """Place the PSF (centred in its own array) at sub-pixel-rounded (cy, cx)."""
    from scipy.ndimage import shift as nd_shift

    psf = np.where(np.isfinite(psf), psf, 0.0)
    psf = psf / psf.sum()
    py, px = (np.array(psf.shape) - 1) / 2.0
    ny, nx = shape
    big = np.zeros((ny + psf.shape[0], nx + psf.shape[1]))
    oy, ox = int(round(cy - py)) + psf.shape[0] // 2, int(round(cx - px)) + psf.shape[1] // 2
    big[oy:oy + psf.shape[0], ox:ox + psf.shape[1]] = psf
    out = big[psf.shape[0] // 2: psf.shape[0] // 2 + ny, psf.shape[1] // 2: psf.shape[1] // 2 + nx]
    fy, fx = (cy - py) - round(cy - py), (cx - px) - round(cx - px)
    return nd_shift(out, (fy, fx), order=1, mode="constant")


def analyse_cutout(cutout, psf_sigma_arcsec, trail_length_arcsec=0.0):
    """Coma and tail metrics for one difference cutout.

    coma_frac  : leftover light in the 3-6 sigma ring / core flux (0 for a point source)
    coma_sigma : significance of that leftover light
    tail_sigma : significance of the brightest 45-degree wedge in the leftover light
    tail_frac  : that wedge's light / core flux
    tail_angle : wedge direction, degrees counter-clockwise from +x (pixel frame)
    """
    out = dict(coma_frac=np.nan, coma_sigma=np.nan, tail_sigma=np.nan, tail_frac=np.nan,
               tail_angle=np.nan, used_psf_image=False, cutout_ok=False)
    img, unc, psf = _load(cutout)
    if img is None or img.size < 100 or not np.isfinite(psf_sigma_arcsec) or psf_sigma_arcsec <= 0:
        return out
    s = psf_sigma_arcsec / PIXEL_SCALE
    if np.isfinite(trail_length_arcsec) and trail_length_arcsec > 2 * 2.355 * psf_sigma_arcsec:
        return out
    img = np.where(np.isfinite(img), img, 0.0)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]

    c0y, c0x = (ny - 1) / 2.0, (nx - 1) / 2.0
    near = (xx - c0x) ** 2 + (yy - c0y) ** 2 <= (2.5 * s) ** 2
    pk = np.unravel_index(np.argmax(np.where(near, img, -np.inf)), img.shape)
    win = (xx - pk[1]) ** 2 + (yy - pk[0]) ** 2 <= (1.5 * s) ** 2
    w = np.clip(img * win, 0, None)
    if w.sum() <= 0:
        return out
    cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    r = np.hypot(xx - cx, yy - cy)

    # noise per pixel: UNCERT plane if present, else MAD of the outer region
    outer = r >= min(6 * s, min(nx, ny) / 2.0 - 1)
    mad = 1.4826 * np.median(np.abs(img[outer] - np.median(img[outer])))
    if unc is not None and unc.shape == img.shape and np.isfinite(unc).any() and mad > 0:
        unc = np.where(np.isfinite(unc) & (unc > 0), unc, np.nanmedian(unc))
        # Real Rubin cutouts store a variance in this plane despite its name.
        # Pick whichever reading (sigma or variance) matches the measured noise.
        med = np.median(unc)
        as_var = abs(np.log(np.sqrt(med) / mad)) < abs(np.log(med / mad))
        sig_pix = np.sqrt(unc) if as_var else unc
    else:
        sig_pix = np.full(img.shape, mad)
    if not np.all(np.isfinite(sig_pix)) or np.median(sig_pix) <= 0:
        return out

    if psf is not None and np.isfinite(psf).any() and np.nansum(psf) > 0:
        model = _shift_psf(psf, img.shape, cy, cx)
        out["used_psf_image"] = True
    else:
        model = _shift_psf(_gaussian_psf(s), img.shape, cy, cx)

    core_mask = r < 1.5 * s
    core = img[core_mask].sum()
    if core <= 10 * np.sqrt((sig_pix[core_mask] ** 2).sum()):
        return out
    resid = img - model * core / model[core_mask].sum()

    ring = (r >= 3 * s) & (r < 6 * s)
    out["coma_frac"] = resid[ring].sum() / core
    out["coma_sigma"] = resid[ring].sum() / np.sqrt((sig_pix[ring] ** 2).sum())

    theta = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
    wedge_ring = (r >= 2 * s) & (r < 7 * s)
    sums, errs = [], []
    for k in range(8):
        m = wedge_ring & (theta >= 45 * k) & (theta < 45 * (k + 1))
        sums.append(resid[m].sum())
        errs.append(np.sqrt((sig_pix[m] ** 2).sum()) if m.any() else np.inf)
    sums, errs = np.array(sums), np.array(errs)
    k = int(np.argmax(sums))
    excess = sums[k] - np.median(sums)
    out["tail_sigma"] = excess / (errs[k] * np.sqrt(1 + 1.0 / 8))
    out["tail_frac"] = excess / core
    out["tail_angle"] = 45 * k + 22.5
    out["cutout_ok"] = True
    return out
