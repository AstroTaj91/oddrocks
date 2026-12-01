"""Population shape scan: is any asteroid consistently wider than the PSF across its motion?

Uses minor-axis ratio = sqrt(lambda_min(source) / lambda_min(PSF)) from diaSource second
moments (trailing elongates only the major axis). We calibrate the ratio's spread
empirically as a function of SNR from all clean asteroid detections, then score each
object by how many of its detections sit above the population's 99.5th percentile at
that SNR, demanding repeats on separate exposures.
"""
import glob

import numpy as np
import pandas as pd

files = sorted(glob.glob("/home/claude/data/alerts/chunk_*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
df.columns = [c.split(":", 1)[-1] for c in df.columns]
df = df.drop_duplicates("diaSourceId")
print(len(files), "chunks;", len(df), "alerts;", df.sso_name.nunique(), "objects")

flags = ["shape_flag", "centroid_flag", "isDipole", "psfFlux_flag", "glint_trail", "pixelFlags_crCenter",
         "pixelFlags_saturatedCenter", "pixelFlags_edge", "pixelFlags_suspectCenter",
         "pixelFlags_interpolatedCenter", "pixelFlags_nodataCenter", "pixelFlags_streakCenter", "pixelFlags_bad"]
bad = np.zeros(len(df), bool)
for f in flags:
    if f in df:
        bad |= df[f].fillna(True).astype(bool).to_numpy()
snr = df.psfFlux / df.psfFluxErr


def lam_min(a, b, c):
    return (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c ** 2)


df["ratio"] = np.sqrt(lam_min(df.ixx, df.iyy, df.ixy) / lam_min(df.ixxPSF, df.iyyPSF, df.ixyPSF))
df["snr_"] = snr
df["clean"] = (~bad) & (snr >= 20) & (df.psfFlux > 0) & np.isfinite(df.ratio) & (df.reliability > 0.9)
c = df[df.clean].copy()
print("clean detections:", len(c))
# Per-exposure PSF-model check: in a healthy exposure the typical asteroid has ratio ~1.03.
# Divide each detection by the median of the OTHER asteroids in its exposure; drop exposures
# with < 10 asteroids (cannot be checked) or a median far from normal (PSF model broken).
vs = c.groupby("visit").ratio.agg(["size", "median"])
c = c.join(vs.rename(columns={"size": "visit_n", "median": "visit_med"}), on="visit")
c["ratio_raw"] = c.ratio
c["ratio"] = c.ratio_raw / c.visit_med
c = c[(c.visit_n >= 10) & (c.visit_med.between(0.95, 1.10))]
# second, independent dust indicator: aperture flux / PSF flux (extended light raises it),
# normalised the same way; only for short trails, which also raise it.
c["apr_raw"] = c.apFlux / c.psfFlux
c["apr"] = c.apr_raw / c.groupby("visit").apr_raw.transform("median")
print("after per-exposure normalisation:", len(c), "detections in", c.visit.nunique(), "exposures")
# empirical percentiles in SNR bins
bins = [20, 30, 50, 80, 130, 250, 1e9]
c["sbin"] = pd.cut(c.snr_, bins)
pct = c.groupby("sbin", observed=True).ratio.quantile([0.5, 0.95, 0.995, 0.999]).unstack()
print(pct.round(3))
thr = c.sbin.map(pct[0.995]).astype(float)
c["high"] = c.ratio > thr
short = c.trailLength < 1.0
apthr = c[short].groupby("sbin", observed=True).apr.quantile(0.995)
print("ap/psf 99.5% by SNR:", apthr.round(3).to_dict())
c["ap_high"] = short & (c.apr > c.sbin.map(apthr).astype(float))
c["both"] = c.high & c.ap_high
c["night"] = np.floor(c.midpointMjdTai - 0.5).astype(int)
g = c.groupby("sso_name")
obj = pd.DataFrame({
    "n_clean": g.size(), "n_high": g.high.sum(),
    "nights_high": g.apply(lambda x: x[x.high].night.nunique()),
    "median_ratio": g.ratio.median(), "max_ratio": g.ratio.max(),
    "median_snr": g.snr_.median(), "median_ext": g.extendedness.median(),
    "n_ap_high": g.ap_high.sum(), "n_both": g.both.sum(), "median_apr": g.apr.median(),
})
# expected number of high flags by chance: 0.5% per detection
from scipy.stats import binom  # noqa: E402

obj["p_chance"] = binom.sf(obj.n_high - 1, obj.n_clean, 0.005)
n_obj = len(obj)
obj["p_bonf"] = (obj.p_chance * n_obj).clip(upper=1)
cand = obj[(obj.n_high >= 2) & (obj.p_bonf < 0.01)].sort_values("p_chance")
pb = obj.n_both.sum() / max(len(c), 1)
obj["p_both"] = binom.sf(obj.n_both - 1, obj.n_clean, max(pb, 1e-4))
print("joint (shape AND aperture) rate per detection:", round(pb, 5))
print(obj.sort_values("p_both").head(15).round(5).to_string())
print(n_obj, "objects with clean detections;", len(cand), "pass (>=2 high detections, Bonferroni p<0.01)")
print(cand.round(4).head(40).to_string())
c.drop(columns=["sbin"]).to_parquet("/home/claude/data/shape_clean.parquet")
obj.to_parquet("/home/claude/data/shape_obj.parquet")
cand.to_csv("/home/claude/data/shape_candidates.csv")
