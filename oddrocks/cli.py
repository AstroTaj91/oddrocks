"""Command line: python -m oddrocks <command> ...

  demo                 run on built-in synthetic rocks (checks your install)
  scan-alerts PATH     score alerts saved by finkctl (.avro folder) or Fink parquet
  scan-bulk            pull Fink's monthly light-curve table and score every object
  lookup NAME [NAME..] score named objects using all their Rubin detections
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

from . import fink
from .io import alerts_to_frames, normalise_lightcurve, read_avro_dir, read_parquet_alerts
from .report import write_report
from .score import score_alerts, score_object_history


def _orbits_from_bft():
    """Orbital elements for numbered/known asteroids from SsODNet's ssoBFT (pip install space-rocks)."""
    try:
        import rocks
    except ImportError:
        print("  (space-rocks not installed: skipping orbit flags. pip install space-rocks)")
        return None
    bft = rocks.load_bft()
    if bft is None:
        return None
    ren = {"orbital_elements.periapsis_distance.value": "q", "absolute_magnitude.H.value": "h"}
    bft = bft.rename(columns=ren)
    bft["designation"] = bft["name"]
    return bft.drop_duplicates("name").set_index("name")


def _orbits_from_lightcurve(lc):
    cols = [c for c in ("a", "e", "i", "q", "h", "g", "earth_moid", "a1", "a2", "a3", "yarkovsky", "yarkovsky_unc")
            if c in lc.columns]
    if not {"e", "q"} <= set(cols):
        return None
    return lc.groupby("designation")[cols].last()


def cmd_demo(args):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "tests"))
    from synthetic import make_alert_set, make_lightcurve

    dia, ss, mpc, cut, _ = make_alert_set()
    res = score_alerts(dia, ss, mpc, cut)
    print(res[["designation", "score", "tags"]].to_string())
    write_report(res, args.out, "oddrocks demo: synthetic alerts", cut)
    lc = pd.concat([make_lightcurve("fast_big", period_h=1.4, amp=0.4, H=17, n=80, seed=1),
                    make_lightcurve("normal", period_h=7.3, amp=0.3, H=17, n=80, seed=2)])
    print(score_object_history(lc)[["spin_period_h", "amplitude", "score", "tags"]].to_string())
    print(f"\nReport: {os.path.join(args.out, 'oddrocks_report.html')}")


def cmd_scan_alerts(args):
    path = args.path
    recs = read_parquet_alerts(path) if path.endswith(".parquet") else read_avro_dir(path)
    print(f"{len(recs)} solar-system alerts read from {path}")
    if not recs:
        return
    dia, ss, mpc, cut = alerts_to_frames(recs)
    res = score_alerts(dia, ss, mpc, cut)
    csv, page = write_report(res, args.out, f"oddrocks: alerts from {os.path.basename(path.rstrip('/'))}", cut)
    print(res[res.score > 0][["designation", "score", "tags"]].head(25).to_string())
    print(f"\nCSV: {csv}\nReport: {page}")


def cmd_scan_bulk(args):
    print("Downloading Fink SSO light curves (monthly table, can be large)...")
    raw = fink.ssobulk() if not args.file else pd.read_parquet(args.file)
    if args.save_raw:
        raw.to_parquet(args.save_raw)
    lc = normalise_lightcurve(raw)
    if args.min_det:
        counts = lc.groupby("designation").size()
        lc = lc[lc.designation.isin(counts[counts >= args.min_det].index)]
    orbits = _orbits_from_lightcurve(lc)
    if orbits is None and args.bft:
        orbits = _orbits_from_bft()
    print(f"Scoring {lc.designation.nunique()} objects, {len(lc)} detections...")
    res = score_object_history(lc, orbits)
    stamp = dt.date.today().isoformat()
    csv, page = write_report(res, args.out, f"oddrocks: Fink light curves, run {stamp}")
    print(res[res.score > 0][["score", "tags"]].head(25).to_string())
    print(f"\nCSV: {csv}\nReport: {page}")


def cmd_lookup(args):
    raw = fink.sso(args.names)
    lc = normalise_lightcurve(raw)
    orbits = _orbits_from_lightcurve(lc)
    res = score_object_history(lc, orbits)
    print(res.T.to_string())
    write_report(res, args.out, "oddrocks lookup: " + ", ".join(args.names))


def main(argv=None):
    p = argparse.ArgumentParser(prog="oddrocks", description="Flag odd asteroids in Rubin alerts")
    p.add_argument("--out", default="oddrocks_out", help="output folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    s = sub.add_parser("scan-alerts")
    s.add_argument("path")
    s.set_defaults(fn=cmd_scan_alerts)
    b = sub.add_parser("scan-bulk")
    b.add_argument("--file", help="use a saved ssobulk parquet instead of downloading")
    b.add_argument("--save-raw", help="save the downloaded table here for reuse")
    b.add_argument("--min-det", type=int, default=6)
    b.add_argument("--bft", action="store_true", help="add orbits from SsODNet ssoBFT if Fink lacks them")
    b.set_defaults(fn=cmd_scan_bulk)
    lk = sub.add_parser("lookup")
    lk.add_argument("names", nargs="+")
    lk.set_defaults(fn=cmd_lookup)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
