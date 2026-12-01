"""Skeptic test: do ordinary bright asteroids in the same weeks show one-sided residual light
in the same sky direction? Computes, for each detection, the PSF-subtracted residual 'dipole'
(flux-weighted direction of leftover light in the 2-7 sigma ring) in sky coordinates."""
import io
import sys

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.cutouts import _load, _shift_psf  # noqa: E402

B = "https://api.lsst.fink-portal.org/api/v1"


def dipole(b, sig_as):
    img, unc, psf = _load(b)
    if img is None or psf is None:
        return None
    with fits.open(io.BytesIO(b)) as h:
        w = WCS(h[0].header, naxis=2)
    s = sig_as / 0.2
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    c0y, c0x = (ny - 1) / 2, (nx - 1) / 2
    near = (xx - c0x) ** 2 + (yy - c0y) ** 2 <= (2.5 * s) ** 2
    pk = np.unravel_index(np.argmax(np.where(near, img, -np.inf)), img.shape)
    wt = np.clip(img * (((xx - pk[1]) ** 2 + (yy - pk[0]) ** 2) <= (1.5 * s) ** 2), 0, None)
    cx, cy = (wt * xx).sum() / wt.sum(), (wt * yy).sum() / wt.sum()
    r = np.hypot(xx - cx, yy - cy)
    core = r < 1.5 * s
    model = _shift_psf(psf, img.shape, cy, cx)
    res = img - model * img[core].sum() / model[core].sum()
    ring = (r >= 2 * s) & (r < 7 * s)
    ux, uy = (xx - cx) / np.maximum(r, 1e-6), (yy - cy) / np.maximum(r, 1e-6)
    dx, dy = (res * ux)[ring].sum() / img[core].sum(), (res * uy)[ring].sum() / img[core].sum()
    (r0, d0), (r1, d1) = w.all_pix2world([[cx, cy], [cx + dx * 50, cy + dy * 50]], 0)
    r0, d0, r1, d1 = map(np.radians, (r0, d0, r1, d1))
    pa = np.degrees(np.arctan2(np.sin(r1 - r0) * np.cos(d1), np.cos(d0) * np.sin(d1) - np.sin(d0) * np.cos(d1) * np.cos(r1 - r0))) % 360
    return np.hypot(dx, dy), pa, res[ring].sum() / img[core].sum()


c = pd.read_parquet("/home/claude/data/shape_clean.parquet")
lo, hi = float(sys.argv[1]), float(sys.argv[2])
sel = c[(c.midpointMjdTai.between(lo, hi)) & (c.snr_ > 200) & (c.trailLength < 1.0)]
sel = sel.sample(min(len(sel), int(sys.argv[3])), random_state=1)
rows = []
for _, r in sel.iterrows():
    b = requests.post(f"{B}/cutouts", json={"diaSourceId": str(r.diaSourceId), "kind": "Difference", "output-format": "FITS"}, timeout=120)
    if b.status_code != 200:
        continue
    out = dipole(b.content, np.sqrt((r.ixxPSF + r.iyyPSF) / 2))
    if out:
        rows.append(dict(name=r.sso_name, mjd=r.midpointMjdTai, snr=r.snr_, dip=out[0], pa=out[1], ring=out[2], visit=r.visit))
d = pd.DataFrame(rows)
d.to_csv(f"/home/claude/data/dipole_{int(lo)}_{int(hi)}.csv", index=False)
print(len(d), "control detections, SNR>200")
print("dipole amplitude quantiles:", d.dip.quantile([0.5, 0.9, 0.99]).round(4).to_dict())
print("ring-excess quantiles:", d.ring.quantile([0.5, 0.9, 0.99]).round(4).to_dict())
strong = d[d.dip > d.dip.quantile(0.9)]
print("PA histogram of the strongest 10% dipoles (30-deg bins):")
print(pd.cut(strong.pa, range(0, 361, 30)).value_counts().sort_index().to_string())
v = (d.dip * np.exp(1j * np.radians(d.pa))).mean()
print("mean dipole vector: amp %.4f PA %.0f" % (abs(v), np.degrees(np.angle(v)) % 360))
