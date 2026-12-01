"""Which known comets fell inside Rubin alert-producing exposures, and how bright were they predicted to be?
Two-body positions from JPL elements (good to arcminutes, enough for a footprint test)."""
import numpy as np
import pandas as pd
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

K = 0.01720209895
c = pd.read_parquet("/home/claude/data/comets.parquet")
v = pd.read_parquet("/home/claude/data/visits.parquet").reset_index()
jd = v.mjd.to_numpy() + 2400000.5
t = Time(jd, format="jd")
earth = (get_body_barycentric("earth", t).xyz - get_body_barycentric("sun", t).xyz).to("au").value.T  # equatorial, heliocentric
eps = np.radians(23.4392911)
Rx = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])


def helio_pos(row, jd):
    q, e, tp = row.q, row.e, row.tp
    i, om, w = np.radians([row.i, row.om, row.w])
    dt = jd - tp
    if e < 0.999:
        a = q / (1 - e)
        M = K * dt / a ** 1.5
        E = M.copy()
        for _ in range(60):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        r = a * (1 - e * np.cos(E))
    elif e > 1.001:
        a = q / (e - 1)
        M = K * dt / a ** 1.5
        H = np.arcsinh(M / e)
        for _ in range(80):
            H = H - (e * np.sinh(H) - H - M) / (e * np.cosh(H) - 1)
        nu = 2 * np.arctan2(np.sqrt(e + 1) * np.sinh(H / 2), np.sqrt(e - 1) * np.cosh(H / 2))
        r = a * (e * np.cosh(H) - 1)
    else:  # parabolic (Barker)
        W = 3 * K * dt / np.sqrt(2 * q ** 3)
        Y = np.cbrt(W + np.sqrt(W ** 2 + 1))
        s = Y - 1 / Y
        nu = 2 * np.arctan(s)
        r = q * (1 + s ** 2)
    u = w + nu
    x = r * (np.cos(om) * np.cos(u) - np.sin(om) * np.sin(u) * np.cos(i))
    y = r * (np.sin(om) * np.cos(u) + np.cos(om) * np.sin(u) * np.cos(i))
    z = r * np.sin(u) * np.sin(i)
    return (Rx @ np.vstack([x, y, z])).T, r


rows = []
vra, vdec = np.radians(v.ra.to_numpy()), np.radians(v.dec.to_numpy())
lim = np.radians(np.maximum(1.75, v.maxsep.to_numpy() + 0.2))
for _, row in c.iterrows():
    try:
        p, r = helio_pos(row, jd)
    except Exception:
        continue
    g = p - earth
    d = np.linalg.norm(g, axis=1)
    ra, dec = np.arctan2(g[:, 1], g[:, 0]), np.arcsin(g[:, 2] / d)
    cs = np.sin(dec) * np.sin(vdec) + np.cos(dec) * np.cos(vdec) * np.cos(ra - vra)
    hit = np.arccos(np.clip(cs, -1, 1)) < lim
    if not hit.any():
        continue
    M1 = row.M1 if np.isfinite(row.M1) else 12.0
    K1 = row.K1 if np.isfinite(row.K1) else 10.0
    mag = M1 + 5 * np.log10(d) + K1 * np.log10(r)
    for k in np.where(hit)[0]:
        rows.append(dict(name=row.full_name.strip(), pdes=row.pdes, visit=v.visit.iloc[k], mjd=v.mjd.iloc[k],
                         ra=np.degrees(ra[k]) % 360, dec=np.degrees(dec[k]), r=r[k], delta=d[k], tmag=mag[k],
                         epoch_gap_yr=abs(jd[k] - row.epoch) / 365.25))
cov = pd.DataFrame(rows)
cov.to_parquet("/home/claude/data/comet_coverage.parquet")
print(len(cov), "comet-exposure pairs;", cov.name.nunique(), "comets in footprint")
b = cov[cov.tmag < 24].groupby("name").agg(n=("visit", "size"), tmag=("tmag", "min"), r=("r", "mean"), gap=("epoch_gap_yr", "max"))
print(len(b), "comets predicted brighter than total mag 24")
print(b.sort_values("tmag").to_string())
