"""Ephemerides from IMCCE Miriade (observer X05 = Rubin) for known active bodies, at 4 h steps
over the Rubin alert period, then interpolated to every visit time to see which visits covered them."""
import json
import time

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import CubicSpline

OUT = "/home/claude/data/ephem"
import os  # noqa: E402

os.makedirs(OUT, exist_ok=True)
s = pd.read_parquet("/home/claude/data/sbdb.parquet")
c = s[s.kind.astype(str).str.startswith("c")]
mbc = c[(c.t_jup > 3.0) & (c.a < 5.2) & (c.a > 1.5) & (c.q > 1.6)]
names = []
for fn in mbc.full_name:
    fn = fn.strip()
    # fragments (-A, -B) share an orbit with the parent: keep the parent only
    base = fn.split(" (")[0] if fn.startswith("P/") else fn.split("/")[0]
    if "-" in base.split()[-1] and len(base.split()[-1].split("-")[-1]) <= 2 and base.split()[-1].split("-")[-1].isupper():
        continue
    names.append(("c", base))
asteroids = ["3200", "6478", "62412", "596", "493", "2010 LH15", "2015 VA108", "2201", "1"]
names += [("a", n) for n in asteroids]
names = list(dict.fromkeys(names))
print(len(names), "targets")

v = pd.read_parquet("/home/claude/data/visits.parquet")
jd0 = v.mjd.min() + 2400000.5 - 0.5
nbd = int((v.mjd.max() - v.mjd.min() + 1.5) * 6)


def ephem(kind, name):
    fn = f"{OUT}/{kind}_{name.replace('/', '_').replace(' ', '_')}.json"
    if os.path.exists(fn):
        return json.load(open(fn))
    p = {"-name": f"{kind}:{name}", "-ep": f"{jd0}", "-nbd": nbd, "-step": "4h", "-observer": "X05",
         "-mime": "json", "-tcoor": 1, "-output": "--jd"}
    for k in range(3):
        try:
            r = requests.get("https://ssp.imcce.fr/webservices/miriade/api/ephemcc.php", params=p, timeout=120)
            if r.status_code == 200:
                j = r.json()
                json.dump(j, open(fn, "w"))
                return j
            err = r.text[:200]
        except Exception as e:
            err = repr(e)
        time.sleep(5)
    print("FAIL", name, err)
    return None


rows = []
for kind, name in names:
    j = ephem(kind, name)
    if not j or "data" not in j:
        print("no data", name, str(j)[:150] if j else "")
        continue
    d = pd.DataFrame(j["data"])
    jd = d["Date"].astype(float).to_numpy() if "Date" in d else d.iloc[:, 0].astype(float).to_numpy()

    def deg(col, hours=False):
        out = []
        for x in d[col]:
            sgn = -1 if str(x).strip().startswith("-") else 1
            p_ = [abs(float(t)) for t in str(x).replace("+", "").replace("-", "").replace(":", " ").split()]
            val = p_[0] + p_[1] / 60 + p_[2] / 3600
            out.append(sgn * val * (15 if hours else 1))
        return np.array(out)

    ra = np.unwrap(np.radians(deg("RA", True)))
    dec = np.radians(deg("DEC"))
    vmag = d["VMag"].astype(float).to_numpy() if "VMag" in d else np.full(len(d), np.nan)
    mjd = jd - 2400000.5
    sra, sdec, sv = CubicSpline(mjd, ra), CubicSpline(mjd, dec), CubicSpline(mjd, vmag)
    pr, pd_ = sra(v.mjd.to_numpy()), sdec(v.mjd.to_numpy())
    sep = np.degrees(np.arccos(np.clip(np.sin(pd_) * np.sin(np.radians(v.dec)) + np.cos(pd_) * np.cos(np.radians(v.dec))
                                       * np.cos(pr - np.radians(v.ra)), -1, 1)))
    hit = sep < np.maximum(1.75, v.maxsep + 0.2)
    for vis, m, r_, de, vm, sp in zip(v.index[hit], v.mjd[hit], np.degrees(pr[hit]) % 360, np.degrees(pd_[hit]),
                                      sv(v.mjd[hit].to_numpy()), sep[hit]):
        rows.append(dict(target=name, kind=kind, visit=vis, mjd=m, ra=r_, dec=de, vmag=vm, sep_from_centre=sp))
    print(f"{name:28s} V range {np.nanmin(vmag):.1f}-{np.nanmax(vmag):.1f}  visits covering: {hit.sum()}", flush=True)
    time.sleep(0.5)
cov = pd.DataFrame(rows)
cov.to_parquet("/home/claude/data/target_coverage.parquet")
print(len(cov), "target-visit pairs;", cov.target.nunique() if len(cov) else 0, "targets observed")
