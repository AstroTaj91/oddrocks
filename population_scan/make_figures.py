"""Figures for the research note."""
import io
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.wcs import WCS  # noqa: E402

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.cutouts import _load, _shift_psf  # noqa: E402

B = "https://api.lsst.fink-portal.org/api/v1"
OUT = "/home/claude/data/figs"
import os  # noqa: E402

os.makedirs(OUT, exist_ok=True)


def get(sid):
    return requests.post(f"{B}/cutouts", json={"diaSourceId": str(sid), "kind": "Difference", "output-format": "FITS"}, timeout=120).content


def panels(b, sig_as):
    img, unc, psf = _load(b)
    with fits.open(io.BytesIO(b)) as h:
        w = WCS(h[0].header, naxis=2)
    s = sig_as / 0.2
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    near = (xx - (nx - 1) / 2) ** 2 + (yy - (ny - 1) / 2) ** 2 <= (2.5 * s) ** 2
    pk = np.unravel_index(np.argmax(np.where(near, img, -np.inf)), img.shape)
    wt = np.clip(img * (((xx - pk[1]) ** 2 + (yy - pk[0]) ** 2) <= (1.5 * s) ** 2), 0, None)
    cx, cy = (wt * xx).sum() / wt.sum(), (wt * yy).sum() / wt.sum()
    core = np.hypot(xx - cx, yy - cy) < 1.5 * s
    model = _shift_psf(psf, img.shape, cy, cx)
    res = img - model * img[core].sum() / model[core].sum()
    return img, res, w, cx, cy, img[core].sum()


def pa_to_pix(w, cx, cy, pa, length=9):
    ra0, de0 = w.all_pix2world([[cx, cy]], 0)[0]
    d = 2.0 / 3600
    ra1 = ra0 + d * np.sin(np.radians(pa)) / np.cos(np.radians(de0))
    de1 = de0 + d * np.cos(np.radians(pa))
    x1, y1 = w.all_world2pix([[ra1, de1]], 0)[0]
    v = np.array([x1 - cx, y1 - cy])
    return v / np.linalg.norm(v) * length


def montage(name, label, rows_idx, fn):
    d = pd.read_parquet(f"/home/claude/data/inspect/{name.replace(' ', '_')}/alerts.parquet")
    vet = pd.read_csv(f"/home/claude/data/inspect/{name.replace(' ', '_')}/vet.csv")
    fig, ax = plt.subplots(2, len(rows_idx), figsize=(2.1 * len(rows_idx), 4.4))
    for k, i in enumerate(rows_idx):
        r, v = d.iloc[i], vet.iloc[i]
        img, res, w, cx, cy, core = panels(get(r.diaSourceId), np.sqrt((r.ixxPSF + r.iyyPSF) / 2))
        lo, hi = np.percentile(img, [1, 99.8])
        ax[0, k].imshow(np.arcsinh((img - lo) / (hi - lo) * 10), origin="lower", cmap="gray")
        lim = 0.012 * core
        ax[1, k].imshow(res, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        for a in ax[:, k]:
            a.set_xticks([])
            a.set_yticks([])
            for pa, col, lab in ((v.antisolar_PA, "orange", "-☉"), (v.antivel_PA, "lime", "-v")):
                u = pa_to_pix(w, cx, cy, pa)
                a.annotate("", xy=(cx + u[0], cy + u[1]), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        date = pd.to_datetime(r.midpointMjdTai - 40587, unit="D").strftime("%Y-%m-%d")
        ax[0, k].set_title(f"{date}\n{r.band}  SNR {r.snr:.0f}", fontsize=8)
    ax[0, 0].set_ylabel("difference image", fontsize=8)
    ax[1, 0].set_ylabel("minus scaled PSF", fontsize=8)
    fig.suptitle(label + "   (orange: antisolar, green: -velocity; 6\" field)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fn}", dpi=150)
    plt.close(fig)


montage("Jayanderson", "(11173) Jayanderson in Rubin LSST alerts", [0, 2, 3, 6], "fig1_jayanderson.png")
montage("2005 QN173", "Validation: known main-belt comet 433P", [0, 2, 4, 6], "fig_433P.png")

# dipole distribution
ctl = pd.concat([pd.read_csv(f"/home/claude/data/{f}") for f in ("dipole_regional.csv", "dipole_highsnr.csv", "dipole_61217_61234.csv")])
cand = {"Jayanderson (Jun-Jul)": [0.227, 0.067, 0.155, 0.161, 0.084], "Jayanderson (Oct-Nov)": [0.040, 0.018, 0.034],
        "Otauchunokai": [0.052, 0.064, 0.142, 0.116], "1997 XD11": [0.073, 0.057, 0.230, 0.169, 0.037, 0.026, 0.011, 0.036],
        "433P (known MBC)": [0.095, 0.150, 0.181, 0.133, 0.145, 0.131, 0.173]}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.hist(ctl.dip, bins=np.linspace(0, 0.25, 51), color="0.75", label=f"{len(ctl)} control asteroids (SNR>200, same weeks)")
cols = ["C3", "C7", "C1", "C2", "C0"]
for (k, vals), c, y in zip(cand.items(), cols, np.linspace(40, 12, 5)):
    ax.scatter(vals, np.full(len(vals), y), color=c, s=22, label=k, zorder=3)
ax.axvline(ctl.dip.max(), color="k", ls=":", lw=1)
ax.set_xlabel("one-sided residual light (dipole) / core flux")
ax.set_ylabel("count")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_dipole.png", dpi=150)
print("figures written")
