"""Population photometry scan of Fink ssobulk: night-level outbursts and spin.

Outburst test (per object, leave-one-night-out):
  reduced mag = m - 5 log10(r*Delta) - band colour  (band colours fitted per object)
  model       = H + colour_b + HG(alpha, G=0.15) + beta*alpha, fitted robustly WITHOUT the test night
  a night is an outburst candidate if
    * it has >= 2 detections (an artefact rarely repeats at a new sky position ~30 min later)
    * every detection that night is >= 0.5 mag brighter than the model
    * the night median is >= 0.75 mag brighter, at >= 5 sigma including baseline scatter
    * the baseline has >= 4 detections over >= 2 other nights
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.photometry import BAND_MINUS_V, hg_phase_function  # noqa: E402


def explode(df):
    n = df.cmidpointMjdTai.apply(len)
    same = np.ones(len(df), bool)
    for c in ("cmagpsf", "csigmapsf", "cband", "cphaseAngle", "chelioRange", "ctopoRange", "cra", "cdec"):
        same &= (df[c].apply(len) == n).to_numpy()
    df = df[same]
    lens = df.cmidpointMjdTai.apply(len).to_numpy()
    out = pd.DataFrame({
        "designation": np.repeat(df.designation.to_numpy(), lens),
        "mjd": np.concatenate(df.cmidpointMjdTai.to_numpy()),
        "band": np.concatenate(df.cband.to_numpy()),
        "mag": np.concatenate(df.cmagpsf.to_numpy()).astype(float),
        "magerr": np.concatenate(df.csigmapsf.to_numpy()).astype(float),
        "alpha": np.concatenate(df.cphaseAngle.to_numpy()).astype(float),
        "r": np.concatenate(df.chelioRange.to_numpy()).astype(float),
        "delta": np.concatenate(df.ctopoRange.to_numpy()).astype(float),
        "ra": np.concatenate(df.cra.to_numpy()).astype(float),
        "dec": np.concatenate(df.cdec.to_numpy()).astype(float),
        "offra": np.concatenate(df.cephOffsetRa.to_numpy()).astype(float),
        "offdec": np.concatenate(df.cephOffsetDec.to_numpy()).astype(float),
    })
    out["night"] = np.floor(out.mjd - 0.5).astype(int)  # Chile local night boundary ~ noon UTC-4
    off = out.band.map(BAND_MINUS_V)
    out["red"] = out.mag - 5 * np.log10(out.r * out.delta) - off - hg_phase_function(out.alpha, 0.15)
    return out[np.isfinite(out.red) & np.isfinite(out.magerr) & (out.magerr > 0) & (out.magerr < 0.25)]


def _wls(X, y, w):
    keep = np.ones(len(y), bool)
    coef = None
    for _ in range(3):
        if keep.sum() < X.shape[1] + 2:
            return None
        coef, *_ = np.linalg.lstsq(X[keep] * w[keep, None], y[keep] * w[keep], rcond=None)
        res = y - X @ coef
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-3
        keep = np.abs(res - np.median(res[keep])) < max(4 * s, 0.3)
    return coef


def fit(d):
    """Robust model: H + colour_b + beta*(alpha-15) on top of HG(G=0.15) and mean asteroid colours.

    Colour terms are fitted only for bands with >= 3 points (others keep the population colour).
    beta is fitted only when the phase-angle span is >= 4 deg; if it lands outside [-0.01, 0.06]
    it is fixed at the limit and H and colours are refitted.
    """
    counts = d.band.value_counts()
    ref = counts.index[0]
    bands = [ref] + [b for b in counts.index[1:] if counts[b] >= 3]
    y = d.red.to_numpy()
    a = d.alpha.to_numpy() - 15.0
    w = 1 / np.clip(d.magerr.to_numpy(), 0.03, None)
    cols = [np.ones(len(d))] + [(d.band.to_numpy() == b).astype(float) for b in bands[1:]]
    beta = 0.0
    if (d.alpha.max() - d.alpha.min()) >= 4.0:
        coef = _wls(np.vstack(cols + [a]).T, y, w)
        if coef is None:
            return None
        beta = float(coef[-1])
        if not (-0.01 <= beta <= 0.06):
            beta = float(np.clip(beta, -0.01, 0.06))
            coef = None
    else:
        coef = None
    if coef is None:
        coef = _wls(np.vstack(cols).T, y - beta * a, w)
        if coef is None:
            return None
    colours = {b: coef[1 + k] for k, b in enumerate(bands[1:])}
    return dict(H=coef[0], colours=colours, beta=beta, ref=ref, fitted_bands=set(bands))


def predict(d, m):
    out = m["H"] + m["beta"] * (d.alpha.to_numpy() - 15.0)
    out = out + d.band.map(lambda b: m["colours"].get(b, 0.0)).to_numpy()
    return out


def outbursts(obj):
    rows = []
    nights = obj.groupby("night").size()
    cand_nights = nights[nights >= 2].index
    if len(nights) < 3 or len(cand_nights) == 0:
        return rows
    for nt in cand_nights:
        test = obj[obj.night == nt]
        base = obj[obj.night != nt]
        if len(base) < 4 or base.night.nunique() < 2:
            continue
        # no extrapolation in phase angle
        if not (base.alpha.min() - 3 <= test.alpha.mean() <= base.alpha.max() + 3):
            continue
        m = fit(base)
        if m is None:
            continue
        # every band in the test night must have its colour measured in the baseline
        if not set(test.band) <= m["fitted_bands"]:
            continue
        rb = base.red.to_numpy() - predict(base, m)
        rt = test.red.to_numpy() - predict(test, m)
        scat = 1.4826 * np.median(np.abs(rb - np.median(rb)))
        exc_each = -rt
        exc = -np.median(rt)
        sig = exc / np.sqrt(scat ** 2 + np.median(test.magerr) ** 2 / len(test) + 0.05 ** 2)
        rows.append(dict(designation=obj.designation.iloc[0], night=nt, n_night=len(test),
                         n_base=len(base), base_nights=base.night.nunique(), excess=exc,
                         min_each=exc_each.min(), sigma=sig, base_scatter=scat,
                         alpha_night=test.alpha.mean(), alpha_base_min=base.alpha.min(),
                         alpha_base_max=base.alpha.max(), mag_night=test.mag.median(),
                         bands_night="".join(sorted(set(test.band)))))
    return rows


if __name__ == "__main__":
    lc = pd.read_parquet("/home/claude/data/lc_long.parquet")
    nn = lc.groupby("designation").night.nunique()
    eligible = nn[nn >= 3].index
    print(len(lc), "detections;", len(eligible), "objects with >= 3 nights", flush=True)
    rows = []
    for k, (name, obj) in enumerate(lc[lc.designation.isin(eligible)].groupby("designation")):
        rows += outbursts(obj)
        if k % 5000 == 0:
            print(k, flush=True)
    res = pd.DataFrame(rows)
    res.to_parquet("/home/claude/data/night_excess.parquet")
    c = res[(res.excess >= 0.75) & (res.min_each >= 0.5) & (res.sigma >= 5)]
    print(len(res), "object-nights tested;", len(c), "pass outburst cut;", c.designation.nunique(), "objects")
    c.sort_values("excess", ascending=False).to_csv("/home/claude/data/outburst_candidates.csv", index=False)
