"""Vet an activity candidate.

1. Controls: other clean asteroids of similar brightness in the SAME exposures -> same cutout test.
2. Geometry: sky position angle of the brightest residual wedge (from the cutout WCS) compared with
   the projected antisolar (-r) and negative heliocentric velocity (-v) directions. Real dust tails lie
   between those two vectors; instrumental asymmetries follow the detector frame instead.

usage: python vet_activity.py "Jayanderson"
"""
import io
import sys

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.cutouts import analyse_cutout  # noqa: E402

B = "https://api.lsst.fink-portal.org/api/v1"
name = sys.argv[1]
d = pd.read_parquet(f"/home/claude/data/inspect/{name.replace(' ', '_')}/alerts.parquet")
clean = pd.read_parquet("/home/claude/data/shape_clean.parquet")


def cut(sid):
    r = requests.post(f"{B}/cutouts", json={"diaSourceId": str(sid), "kind": "Difference", "output-format": "FITS"}, timeout=120)
    return r.content if r.status_code == 200 else None


def pa_of_wedge(fitsbytes, angle_pix):
    """Convert a pixel-frame angle (deg CCW from +x) to sky PA (deg E of N) using the cutout WCS."""
    with fits.open(io.BytesIO(fitsbytes)) as h:
        w = WCS(h[0].header, naxis=2)
    x0, y0 = 15.0, 15.0
    x1, y1 = x0 + 5 * np.cos(np.radians(angle_pix)), y0 + 5 * np.sin(np.radians(angle_pix))
    (r0, d0), (r1, d1) = w.all_pix2world([[x0, y0], [x1, y1]], 0)
    r0, d0, r1, d1 = map(np.radians, (r0, d0, r1, d1))
    pa = np.arctan2(np.sin(r1 - r0) * np.cos(d1), np.cos(d0) * np.sin(d1) - np.sin(d0) * np.cos(d1) * np.cos(r1 - r0))
    return np.degrees(pa) % 360


# ---- orbit for geometry (2-body from JPL elements; fine for directions)
j = requests.get("https://ssd-api.jpl.nasa.gov/sbdb.api", params={"sstr": name, "full-prec": 1}, timeout=60).json()
el = {e["name"]: float(e["value"]) for e in j["orbit"]["elements"]}
epoch = float(j["orbit"]["epoch"])
k2 = 0.01720209895 ** 2


def helio_state(jd):
    a, e, i, om, w, ma = el["a"], el["e"], *np.radians([el["i"], el["om"], el["w"], el["ma"]])
    n = np.sqrt(k2 / a ** 3)
    M = ma + n * (jd - epoch)
    E = M
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E)
    vx, vy = -np.sin(E), np.sqrt(1 - e ** 2) * np.cos(E)
    vfac = np.sqrt(k2 * a) / (a * (1 - e * np.cos(E)))
    R = np.array([[np.cos(om) * np.cos(w) - np.sin(om) * np.sin(w) * np.cos(i), -np.cos(om) * np.sin(w) - np.sin(om) * np.cos(w) * np.cos(i)],
                  [np.sin(om) * np.cos(w) + np.cos(om) * np.sin(w) * np.cos(i), -np.sin(om) * np.sin(w) + np.cos(om) * np.cos(w) * np.cos(i)],
                  [np.sin(w) * np.sin(i), np.cos(w) * np.sin(i)]])
    r = R @ np.array([x, y])
    v = R @ (np.array([vx, vy]) * vfac)
    eps = np.radians(23.4392911)
    Rx = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])
    return Rx @ r, Rx @ v  # equatorial


def proj_pa(ra, dec, vec):
    ra, dec = np.radians(ra), np.radians(dec)
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    return np.degrees(np.arctan2(vec @ east, vec @ north)) % 360


rows = []
for _, r in d.iterrows():
    b = cut(r.diaSourceId)
    if b is None:
        continue
    m = analyse_cutout(b, np.sqrt((r.ixxPSF + r.iyyPSF) / 2), r.trailLength)
    jd = r.midpointMjdTai + 2400000.5
    rh, vh = helio_state(jd)
    t = Time(jd, format="jd")
    sun = get_body_barycentric("sun", t).xyz.to("au").value
    earth = get_body_barycentric("earth", t).xyz.to("au").value
    geo = rh + sun - earth
    ra = np.degrees(np.arctan2(geo[1], geo[0])) % 360
    dec = np.degrees(np.arcsin(geo[2] / np.linalg.norm(geo)))
    # controls in the same exposure
    ctl = clean[(clean.visit == r.visit) & (clean.sso_name != name) & clean.snr_.between(0.5 * r.snr, 2 * r.snr)].head(8)
    cm = []
    for _, c in ctl.iterrows():
        cb = cut(c.diaSourceId)
        if cb is not None:
            cm.append(analyse_cutout(cb, np.sqrt((c.ixxPSF + c.iyyPSF) / 2), c.trailLength))
    cm = pd.DataFrame(cm)
    rows.append(dict(mjd=round(r.midpointMjdTai, 4), band=r.band, snr=round(r.snr), coma=round(m["coma_frac"], 3),
                     coma_sig=round(m["coma_sigma"], 1), tail_sig=round(m["tail_sigma"], 1),
                     tail_PA=round(pa_of_wedge(b, m["tail_angle"])) if m["cutout_ok"] else None,
                     antisolar_PA=round(proj_pa(ra, dec, rh)), antivel_PA=round(proj_pa(ra, dec, -vh)),
                     ctl_n=len(cm), ctl_coma_med=round(cm.coma_frac.median(), 3) if len(cm) else None,
                     ctl_coma_max=round(cm.coma_frac.max(), 3) if len(cm) else None,
                     ctl_tail_sig_max=round(cm.tail_sigma.max(), 1) if len(cm) else None,
                     r_helio=round(r.helioRange, 3), phase=round(r.phaseAngle, 1)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(j["object"]["fullname"], "| a", el["a"], "e", el["e"], "i", el["i"])
print(out.to_string(index=False))
out.to_csv(f"/home/claude/data/inspect/{name.replace(' ', '_')}/vet.csv", index=False)
