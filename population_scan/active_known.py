"""Pull Rubin detections of known active / dual-status asteroids from Fink and test them for activity."""
import io, json, sys
import numpy as np, pandas as pd, requests
sys.path.insert(0, "/home/claude/oddrocks")
from oddrocks.photometry import BAND_MINUS_V, hg_phase_function
from inspect_obj import SAFE

targets = {"Chiron": "95P", "Wilson-Harrington": "107P", "Elst-Pizarro": "133P", "Echeclus": "174P", "118401": "176P",
           "300163": "288P", "248370": "433P", "323137": "282P", "457175": "362P", "Don Quixote": "", "Gault": "",
           "Oljato": "", "Phaethon": "", "62412": "", "Scheila": "", "Griseldis": "", "2008 GO98": "", "2010 LH15": "",
           "2015 VA108": "", "2016 LX48": "", "2015 FW412": "", "2005 QN173": "433P", "1999 RE70": "", "2019 LD2": "",
           "Bienor": "", "Chariklo": "", "Okyrhoe": "", "Amycus": "", "Thereus": ""}
shape = pd.read_parquet("/home/claude/data/shape_clean.parquet", columns=["visit", "visit_med"]).drop_duplicates("visit").set_index("visit").visit_med
rows = []
for name, comet in targets.items():
    r = requests.post("https://api.lsst.fink-portal.org/api/v1/sso", json={"n_or_d": name, "columns": SAFE, "output-format": "parquet"}, timeout=300)
    if r.status_code != 200 or len(r.content) < 100:
        print(f"{name:18s} no Rubin data ({r.status_code})"); continue
    d = pd.read_parquet(io.BytesIO(r.content)); d.columns = [c.split(':', 1)[-1] for c in d.columns]
    if not len(d):
        print(f"{name:18s} 0 detections"); continue
    lm = lambda a, b, c: (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c ** 2)
    d["ratio_raw"] = np.sqrt(lm(d.ixx, d.iyy, d.ixy) / lm(d.ixxPSF, d.iyyPSF, d.ixyPSF))
    d["ratio"] = d.ratio_raw / d.visit.map(shape)
    d["apr"] = d.apFlux / d.psfFlux
    d["mag"] = 31.4 - 2.5 * np.log10(d.psfFlux.clip(lower=1))
    d["red"] = d.mag - 5 * np.log10(d.helioRange * d.topoRange) - d.band.map(BAND_MINUS_V) - hg_phase_function(d.phaseAngle, 0.15)
    d["target"], d["comet"] = name, comet
    d.to_parquet(f"/home/claude/data/active_{name.replace(' ', '_')}.parquet")
    good = d[(d.snr > 20)]
    print(f"{name:18s} {comet:5s} n={len(d):4d} nights={np.floor(d.midpointMjdTai-0.5).nunique():3d} r_helio={d.helioRange.min():.2f}-{d.helioRange.max():.2f} "
          f"median ratio(norm)={good.ratio.median():.3f} (n={good.ratio.notna().sum()}) median ap/psf={good.apr.median():.3f} red-mag median={d.red.median():.2f}", flush=True)
    rows.append(d)
pd.concat(rows).to_parquet("/home/claude/data/active_known_all.parquet")
