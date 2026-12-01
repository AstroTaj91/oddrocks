"""Fetch alert-level shape/photometry columns from Fink /sso for many objects, in resumable chunks."""
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

OUT = "/home/claude/data/alerts"
os.makedirs(OUT, exist_ok=True)
COLS = ",".join("r:" + c for c in [
    "diaSourceId", "midpointMjdTai", "band", "psfFlux", "psfFluxErr", "apFlux", "apFluxErr", "snr",
    "ixx", "iyy", "ixy", "ixxPSF", "iyyPSF", "ixyPSF", "extendedness", "trailLength", "trailFlux",
    "ephVmag", "ephOffset", "helioRange", "topoRange", "phaseAngle", "reliability",
    "shape_flag", "centroid_flag", "isDipole", "psfFlux_flag", "glint_trail", "pixelFlags_crCenter",
    "pixelFlags_saturatedCenter", "pixelFlags_edge", "pixelFlags_suspectCenter", "pixelFlags_interpolatedCenter",
    "pixelFlags_nodataCenter", "pixelFlags_streakCenter", "pixelFlags_bad", "psfChi2", "psfNdata", "ra", "dec",
    "visit", "detector",
])
BATCH = 300


def fetch(k, names):
    fn = f"{OUT}/chunk_{k:05d}.parquet"
    if os.path.exists(fn):
        return k, "skip"
    import re

    names = list(names)
    for attempt in range(12):
        try:
            r = requests.post("https://api.lsst.fink-portal.org/api/v1/sso",
                              json={"n_or_d": ",".join(names), "columns": COLS, "output-format": "parquet"},
                              timeout=900)
            if r.status_code == 200:
                pd.read_parquet(io.BytesIO(r.content)).to_parquet(fn)
                return k, "ok"
            err = f"http {r.status_code} {r.text[:120]}"
            m = re.search(r"'text': '(.+?) is not a valid name", r.text) or re.search(r'"text": "(.+?) is not a valid name', r.text)
            if r.status_code == 400 and m and m.group(1) in names:
                names.remove(m.group(1))
                with open(f"{OUT}/skipped_names.log", "a") as fh:
                    fh.write(m.group(1) + "\n")
                continue
        except Exception as exc:  # network hiccup: retry
            err = repr(exc)[:150]
        time.sleep(20 * (attempt + 1))
    with open(f"{OUT}/errors.log", "a") as fh:
        fh.write(f"{k}\t{err}\n")
    return k, "fail"


if __name__ == "__main__":
    df = pd.read_parquet("/home/claude/data/ssobulk.parquet")
    nb = df.csigmapsf.apply(lambda s: int((np.asarray(s) < 0.054).sum()))
    names = df.loc[nb >= 2].sort_values("designation").designation.tolist()
    chunks = [names[i:i + BATCH] for i in range(0, len(names), BATCH)]
    print(len(names), "objects in", len(chunks), "chunks", flush=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for done, (k, st) in enumerate(ex.map(lambda a: fetch(*a), enumerate(chunks)), 1):
            if done % 10 == 0 or st == "fail":
                print(f"{done}/{len(chunks)} {st} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
