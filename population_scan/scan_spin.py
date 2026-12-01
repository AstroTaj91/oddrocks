"""Spin search on objects with >= 20 detections, with a permutation null test.

For each object: residuals from the same robust phase/colour model used for outbursts,
Lomb-Scargle over light-curve periods 0.125-50 h (spin = 2x). We record the best peak,
its FAP, amplitude, and the same statistics after randomly shuffling the residuals in time
(the null). A real detection should beat its own shuffled versions clearly.
"""
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

import scan_photometry as sp

rng = np.random.default_rng(1)
lc = pd.read_parquet("/home/claude/data/lc_long.parquet")
n = lc.groupby("designation").size()
nn = lc.groupby("designation").night.nunique()
names = n[(n >= 20) & (nn >= 3)].index
fmin, fmax = 24 / 50.0, 24 / 0.125


def peak(t, y, e):
    ls = LombScargle(t, y, e)
    f, p = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=10)
    k = int(np.argmax(p))
    return f[k], p[k], ls.false_alarm_probability(p[k], minimum_frequency=fmin, maximum_frequency=fmax)


rows = []
for name in names:
    o = lc[lc.designation == name].sort_values("mjd")
    m = sp.fit(o)
    if m is None:
        continue
    o = o[o.band.isin(m["fitted_bands"])]
    res = o.red.to_numpy() - sp.predict(o, m)
    t = o.mjd.to_numpy() - 0.0057755 * o.delta.to_numpy()
    e = o.magerr.to_numpy()
    good = np.abs(res - np.median(res)) < 1.5
    t, res, e = t[good], res[good], e[good]
    if len(t) < 20:
        continue
    f, p, fap = peak(t, res, e)
    spin_f = f / 2
    ph = 2 * np.pi * spin_f * t
    X = np.vstack([np.ones_like(t), np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]).T
    c, *_ = np.linalg.lstsq(X / np.clip(e, 0.02, None)[:, None], res / np.clip(e, 0.02, None), rcond=None)
    g = np.linspace(0, 2 * np.pi, 400)
    amp = np.ptp(c[0] + c[1] * np.cos(g) + c[2] * np.sin(g) + c[3] * np.cos(2 * g) + c[4] * np.sin(2 * g))
    null_p = [peak(t, rng.permutation(res), e)[1] for _ in range(20)]
    rows.append(dict(designation=name, n=len(t), nights=o.night.nunique(), H=m["H"], spin_h=24 / spin_f,
                     power=p, fap=fap, amp=amp, null_p_max=max(null_p), null_p_med=np.median(null_p),
                     rms=1.4826 * np.median(np.abs(res - np.median(res))), med_err=np.median(e)))
r = pd.DataFrame(rows)
r.to_csv("/home/claude/data/spin_scan.csv", index=False)
print(len(r), "objects searched")
sig = r[(r.fap < 1e-4) & (r.power > r.null_p_max)]
print(len(sig), "with FAP<1e-4 and power above all 20 shuffles")
fast = sig[(sig.spin_h < 2.2) & (sig.H <= 22) & (sig.amp >= 0.2)]
print("spin-barrier candidates:", len(fast))
print(fast.sort_values("fap").round(4).to_string(index=False))
print("extreme amplitude (>=1 mag):")
print(sig[sig.amp >= 1.0].round(3).to_string(index=False))
