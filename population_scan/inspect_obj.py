"""Pull every alert and cutout for one object and make an inspection sheet.

usage: python inspect.py "2004 TS256" [night ...]
Writes /home/claude/data/inspect/<name>/{alerts.parquet, lc.png, cutouts_<night>.png}
"""
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from astropy.io import fits  # noqa: E402

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.cutouts import analyse_cutout  # noqa: E402
from oddrocks.photometry import BAND_MINUS_V, hg_phase_function  # noqa: E402

B = "https://api.lsst.fink-portal.org/api/v1"


import json  # noqa: E402

_SCHEMA = json.load(open("/home/claude/data/sso_schema.json"))
COLS = ",".join("r:" + c for c in _SCHEMA["LSST original fields (r:)"] if c not in ("trail_flag", "trail_flag_edge"))


SAFE = (",".join("r:" + c for c in [
    "diaSourceId", "midpointMjdTai", "band", "psfFlux", "psfFluxErr", "apFlux", "apFluxErr", "snr",
    "ixx", "iyy", "ixy", "ixxPSF", "iyyPSF", "ixyPSF", "extendedness", "trailLength", "trailFlux",
    "ephOffset", "helioRange", "topoRange", "phaseAngle", "reliability", "shape_flag", "centroid_flag",
    "isDipole", "pixelFlags_crCenter", "pixelFlags_saturatedCenter", "pixelFlags_saturated", "pixelFlags_edge",
    "pixelFlags_suspectCenter", "pixelFlags_streakCenter", "psfChi2", "psfNdata", "ra", "dec", "visit",
    "detector", "templateFlux", "scienceFlux", "ephRateRa", "ephRateDec", "trailAngle"]))


def alerts(name):
    r = requests.post(f"{B}/sso", json={"n_or_d": name, "columns": COLS, "output-format": "parquet"}, timeout=300)
    if r.status_code != 200:
        r = requests.post(f"{B}/sso", json={"n_or_d": name, "columns": SAFE, "output-format": "parquet"}, timeout=300)
    r.raise_for_status()
    df = pd.read_parquet(io.BytesIO(r.content))
    df.columns = [c.split(":", 1)[-1] for c in df.columns]
    return df.sort_values("midpointMjdTai").reset_index(drop=True)


def cutout(sid, kind):
    r = requests.post(f"{B}/cutouts", json={"diaSourceId": str(sid), "kind": kind, "output-format": "FITS"}, timeout=120)
    if r.status_code != 200:
        return None
    return r.content


def img(b):
    with fits.open(io.BytesIO(b), ignore_missing_simple=True) as h:
        return np.nan_to_num(np.asarray(h[0].data, float))


def reduce(df):
    mag = 31.4 - 2.5 * np.log10(df.psfFlux.clip(lower=1e-3))
    red = mag - 5 * np.log10(df.helioRange * df.topoRange) - df.band.map(BAND_MINUS_V) - hg_phase_function(df.phaseAngle, 0.15)
    return mag, red


def main(name, nights=None):
    out = f"/home/claude/data/inspect/{name.replace(' ', '_')}"
    os.makedirs(out, exist_ok=True)
    df = alerts(name)
    df["night"] = np.floor(df.midpointMjdTai - 0.5).astype(int)
    df["mag"], df["red"] = reduce(df)
    df["magerr"] = 1.0857 * df.psfFluxErr / df.psfFlux
    df["ap_over_psf"] = df.apFlux / df.psfFlux
    df.to_parquet(f"{out}/alerts.parquet")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for b, g in df.groupby("band"):
        ax[0].errorbar(g.midpointMjdTai, g.red, g.magerr, fmt="o", ms=4, label=b)
        ax[1].errorbar(g.phaseAngle, g.red, g.magerr, fmt="o", ms=4, label=b)
    for a in ax:
        a.invert_yaxis()
        a.set_ylabel("reduced mag (V-equiv)")
        a.legend(fontsize=7)
    ax[0].set_xlabel("MJD")
    ax[1].set_xlabel("phase angle (deg)")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(f"{out}/lc.png", dpi=90)
    plt.close(fig)

    nights = [int(n) for n in nights] if nights else sorted(df.night.unique())
    rows = df[df.night.isin(nights)]
    rows = rows.head(12)
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.6, 2.2 * len(rows)), squeeze=False)
    metrics = []
    for k, (_, r) in enumerate(rows.iterrows()):
        cut = {}
        for j, kind in enumerate(["Science", "Template", "Difference"]):
            b = cutout(r.diaSourceId, kind)
            cut[kind] = b
            a = axes[k, j]
            if b is not None:
                im = img(b)
                lo, hi = np.percentile(im, [2, 99.7])
                a.imshow(np.arcsinh((im - lo) / max(hi - lo, 1e-9) * 8), origin="lower", cmap="gray")
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_ylabel(f"{r.midpointMjdTai:.4f}\n{r.band} {r.mag:.2f}", fontsize=7)
            if k == 0:
                a.set_title(kind, fontsize=8)
        psf_sig = np.sqrt((r.ixxPSF + r.iyyPSF) / 2)
        m = analyse_cutout(cut["Difference"], psf_sig, r.trailLength)
        m.update(diaSourceId=r.diaSourceId, mjd=r.midpointMjdTai, band=r.band, mag=r.mag, red=r.red,
                 visit=r.visit, detector=r.detector, reliability=r.reliability, snr=r.snr,
                 ephOffset=r.ephOffset, trailLength=r.trailLength, ap_over_psf=r.ap_over_psf,
                 extendedness=r.extendedness)
        metrics.append(m)
    fig.tight_layout()
    fig.savefig(f"{out}/cutouts.png", dpi=90)
    plt.close(fig)
    pd.DataFrame(metrics).to_csv(f"{out}/cutout_metrics.csv", index=False)
    return df, pd.DataFrame(metrics)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
