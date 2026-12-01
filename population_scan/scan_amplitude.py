"""Model-free large-amplitude test.

For each object and band, compare nights at nearly the same viewing geometry
(phase angle within 1.5 deg, distance-corrected): the brightness difference between
its brightest and faintest night is a lower limit on the rotational light-curve amplitude.
Each extreme night must have >= 2 detections that agree within 0.15 mag, so a single
bad measurement cannot create it. Visits with photometric zero-point offsets are corrected.
"""
import numpy as np
import pandas as pd

lc = pd.read_parquet("/home/claude/data/lc_alerts.parquet")
lc["obj_band_med"] = lc.groupby(["designation", "band"]).red.transform("median")
zp = lc.assign(dev=lc.red - lc.obj_band_med).groupby("visit").dev.agg(["size", "median"])
zp = zp[zp["size"] >= 10]["median"]
lc["red_c"] = lc.red - lc.visit.map(zp).fillna(0.0)

rows = []
for (name, band), g in lc.groupby(["designation", "band"]):
    if g.night.nunique() < 2 or len(g) < 4:
        continue
    nights = g.groupby("night").agg(n=("red_c", "size"), med=("red_c", "median"),
                                    spread=("red_c", lambda x: x.max() - x.min()),
                                    alpha=("alpha", "mean"), err=("magerr", "median"))
    nights = nights[(nights.n >= 2) & (nights.spread <= 0.15)]
    if len(nights) < 2:
        continue
    best = None
    idx = nights.index.to_list()
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            a, b = nights.loc[idx[i]], nights.loc[idx[j]]
            if abs(a.alpha - b.alpha) > 1.5:
                continue
            d = abs(a.med - b.med)
            if best is None or d > best[0]:
                best = (d, idx[i], idx[j], a.alpha, b.alpha, max(a.err, b.err))
    if best:
        rows.append(dict(designation=name, band=band, dmag=best[0], night1=best[1], night2=best[2],
                         alpha1=best[3], alpha2=best[4], err=best[5], n_nights=len(nights)))
r = pd.DataFrame(rows)
r.to_csv("/home/claude/data/amplitude_scan.csv", index=False)
print(len(r), "object-band pairs with matched-geometry nights")
print(r.dmag.quantile([0.5, 0.9, 0.99, 0.999]).round(3).to_dict())
top = r[(r.dmag >= 1.0) & (r.err < 0.05)].sort_values("dmag", ascending=False)
print(len(top), "with >= 1.0 mag at matched geometry (err < 0.05)")
print(top.round(3).to_string(index=False))
