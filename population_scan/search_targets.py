"""Search Fink for Rubin detections (associated to nothing: diaObjects) along each target's predicted path.

For each target, visits that covered it are grouped into blocks (gap < 2 h). One cone search per block,
centred on the mid-block predicted position, radius = half the motion across the block + 45 arcsec,
time window = block span +/- 15 min. Each returned detection is then compared with the predicted
position at its own time (interpolated from the 4 h Miriade grid).
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import requests
from astropy.time import Time
from scipy.interpolate import CubicSpline

cov = pd.read_parquet("/home/claude/data/target_coverage.parquet")
COLS = ",".join(["r:diaObjectId", "r:diaSourceId", "r:midpointMjdTai", "r:ra", "r:dec", "r:psfFlux", "r:psfFluxErr",
                 "r:band", "r:visit", "r:detector", "r:reliability", "r:extendedness", "r:trailLength", "r:ixx", "r:iyy",
                 "r:ixy", "r:ixxPSF", "r:iyyPSF", "r:ixyPSF", "r:apFlux", "r:snr", "f:firstDiaSourceMjdTaiFink"])
OUT = "/home/claude/data/target_hits.parquet"


def hms(x, hours):
    s = -1 if str(x).startswith("-") else 1
    p = [float(t) for t in str(x).strip("+-").split(":")]
    return s * (p[0] + p[1] / 60 + p[2] / 3600) * (15 if hours else 1)


def spline_for(target, kind):
    fn = glob.glob(f"/home/claude/data/ephem/{kind}_{target.replace('/', '_').replace(' ', '_')}.json")[0]
    d = pd.DataFrame(json.load(open(fn))["data"])
    mjd = d.Date.astype(float).to_numpy() - 2400000.5
    ra = np.unwrap(np.radians([hms(x, True) for x in d.RA]))
    dec = np.radians([hms(x, False) for x in d.DEC])
    return CubicSpline(mjd, ra), CubicSpline(mjd, dec), CubicSpline(mjd, d.VMag.astype(float).to_numpy())


def sep_arcsec(r1, d1, r2, d2):
    r1, d1, r2, d2 = map(np.radians, (r1, d1, r2, d2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1))) * 3600


rows = []
for (target, kind), g in cov.groupby(["target", "kind"]):
    sra, sdec, sv = spline_for(target, kind)
    g = g.sort_values("mjd")
    block = (g.mjd.diff() > 2 / 24).cumsum()
    for _, b in g.groupby(block):
        t1, t2 = b.mjd.min() - 15 / 1440, b.mjd.max() + 15 / 1440
        tm = (t1 + t2) / 2
        ra_m, de_m = np.degrees(sra(tm)) % 360, np.degrees(sdec(tm))
        span = sep_arcsec(np.degrees(sra(t1)), np.degrees(sdec(t1)), np.degrees(sra(t2)), np.degrees(sdec(t2)))
        radius = min(span / 2 + 45, 1800)
        payload = {"ra": str(ra_m), "dec": str(de_m), "radius": str(radius), "startdate": Time(t1, format="mjd").iso,
                   "window": t2 - t1, "kind": "across", "columns": COLS, "output-format": "json"}
        for k in range(3):
            try:
                r = requests.post("https://api.lsst.fink-portal.org/api/v1/conesearch", json=payload, timeout=180)
                break
            except Exception:
                time.sleep(10)
        res = r.json() if r.status_code == 200 else []
        for o in res:
            o = {k.split(":", 1)[-1]: v for k, v in o.items()}
            t = o["midpointMjdTai"]
            if not (t1 <= t <= t2):
                continue
            pr, pdc = np.degrees(sra(t)) % 360, np.degrees(sdec(t))
            o.update(target=target, kind=kind, pred_ra=pr, pred_dec=pdc, pred_v=float(sv(t)),
                     offset_arcsec=float(sep_arcsec(pr, pdc, o["ra"], o["dec"])), n_visits_block=len(b))
            rows.append(o)
        rows.append(dict(target=target, kind=kind, block_t1=t1, block_t2=t2, n_visits_block=len(b),
                         pred_v=float(sv(tm)), n_returned=len(res), status=r.status_code, is_block=True))
    print(target, "blocks:", block.nunique(), flush=True)
pd.DataFrame(rows).to_parquet(OUT)
h = pd.DataFrame(rows)
det = h[h.get("is_block").isna()] if "is_block" in h else h
print("detections within cones:", len(det))
if len(det):
    print(det.sort_values("offset_arcsec")[["target", "midpointMjdTai", "band", "psfFlux", "offset_arcsec", "pred_v"]].head(60).to_string())
