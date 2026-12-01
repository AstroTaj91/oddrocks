"""Per-exposure photometric calibration check using the whole asteroid population.

Every detection taken in the same exposure shares the same midpointMjdTai. For each
exposure we take the median, across all asteroids in it, of (object's reduced mag minus that
object's own median reduced mag in that band). A healthy exposure sits near 0. Exposures
with a big offset or big spread have bad photometry; we correct by the offset and drop
exposures that cannot be trusted.
"""
import numpy as np
import pandas as pd

lc = pd.read_parquet("/home/claude/data/lc_long.parquet")
lc["obj_band_med"] = lc.groupby(["designation", "band"]).red.transform("median")
lc["dev"] = lc.red - lc.obj_band_med
lc["exp"] = lc.mjd.round(6)
g = lc.groupby("exp").dev
cal = pd.DataFrame({"n": g.size(), "zp": g.median(),
                    "spread": g.apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))})
print(cal.n.describe())
good = cal[cal.n >= 5]
print("exposures with >=5 asteroids:", len(good), "of", len(cal))
print("zp offset quantiles:", good.zp.quantile([0.01, 0.05, 0.5, 0.95, 0.99]).round(3).to_dict())
print("spread quantiles:", good.spread.quantile([0.5, 0.9, 0.99]).round(3).to_dict())
bad = good[(good.zp.abs() > 0.3) | (good.spread > 0.5)]
print("bad exposures:", len(bad))
lc = lc.merge(cal, left_on="exp", right_index=True, how="left")
night_bad = lc.assign(isbad=lc.exp.isin(bad.index)).groupby("night").isbad.mean().sort_values(ascending=False)
print("nights by fraction of detections in bad exposures:\n", night_bad.head(12).round(3))
cal.to_parquet("/home/claude/data/exposure_cal.parquet")
