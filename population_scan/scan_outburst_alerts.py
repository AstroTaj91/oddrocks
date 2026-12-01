"""Outburst scan on the alert-level data (more recent than ssobulk; through mid-Nov 2026).

Same leave-one-night-out model as scan_photometry.py, plus a mirror test: the number of
equally strong *fading* nights estimates how many brightening nights noise and rotation
produce on their own.
"""
import glob

import numpy as np
import pandas as pd

import scan_photometry as sp
from oddrocks.photometry import BAND_MINUS_V, hg_phase_function

df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/home/claude/data/alerts/chunk_*.parquet"))])
df.columns = [c.split(":", 1)[-1] for c in df.columns]
df = df.drop_duplicates("diaSourceId")
bad = df.isDipole.fillna(True) | df.pixelFlags_crCenter.fillna(True) | df.pixelFlags_saturatedCenter.fillna(True) \
    | df.pixelFlags_edge.fillna(True) | df.psfFlux_flag.fillna(True) | (df.reliability < 0.9)
df = df[~bad & (df.psfFlux > 0) & (df.helioRange > 1e-3)]
lc = pd.DataFrame({
    "designation": df.sso_name, "mjd": df.midpointMjdTai, "band": df.band,
    "mag": 31.4 - 2.5 * np.log10(df.psfFlux), "magerr": 1.0857 * df.psfFluxErr / df.psfFlux,
    "alpha": df.phaseAngle, "r": df.helioRange, "delta": df.topoRange, "visit": df.visit,
    "apr": df.apFlux / df.psfFlux, "trail": df.trailLength,
})
lc["night"] = np.floor(lc.mjd - 0.5).astype(int)
lc["red"] = lc.mag - 5 * np.log10(lc.r * lc.delta) - lc.band.map(BAND_MINUS_V) - hg_phase_function(lc.alpha, 0.15)
lc = lc[np.isfinite(lc.red) & (lc.magerr < 0.25)]
lc.to_parquet("/home/claude/data/lc_alerts.parquet")
nn = lc.groupby("designation").night.nunique()
elig = nn[nn >= 3].index
print(len(lc), "detections;", len(elig), "objects with >= 3 nights", flush=True)
rows = []
for name, obj in lc[lc.designation.isin(elig)].groupby("designation"):
    rows += sp.outbursts(obj)
res = pd.DataFrame(rows)
res.to_parquet("/home/claude/data/night_excess_alerts.parquet")
cut = lambda r, s: r[(s * r.excess >= 0.75) & (s * r.min_each >= 0.5) & (s * r.sigma >= 5)]  # noqa: E731
up = cut(res, 1)
down = res[(res.excess <= -0.75) & (-res.min_each >= 0.5) & (res.sigma <= -5)] if "min_each" in res else None
# for fading nights min_each is the smallest brightening: require every point >= 0.5 fainter
fade = res[(res.excess <= -0.75) & (res.sigma <= -5)]
print(len(res), "object-nights tested; brightening passes:", len(up), "; equally strong fading nights:", len(fade))
print("largest fading excess:", round(-res.excess.min(), 2), " largest brightening:", round(res.excess.max(), 2))
up.sort_values("excess", ascending=False).to_csv("/home/claude/data/outburst_candidates_alerts.csv", index=False)
print(up.sort_values("excess", ascending=False).round(2).to_string(index=False))
