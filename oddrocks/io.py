"""Turn alerts from any source into the three row-aligned DataFrames the scorers use."""

import glob
import io
import os

import numpy as np
import pandas as pd


def _section(records, name):
    rows = [(r.get(name) or {}) if isinstance(r, dict) else {} for r in records]
    return pd.DataFrame(rows)


def alerts_to_frames(records):
    """records: list of alert dicts (lsst.v11 layout, as saved by finkctl or Rubin)."""
    records = [r for r in records if isinstance(r, dict)]
    dia = _section(records, "diaSource")
    ss = _section(records, "ssSource")
    mpc = _section(records, "mpc_orbits")
    for df in (ss, mpc):
        df.index = dia.index
    cut = pd.Series([r.get("cutoutDifference") for r in records], index=dia.index)
    return dia, ss, mpc, cut


def read_avro_dir(path, only_sso=True):
    """Read every .avro file below `path` (finkctl stream --save writes these)."""
    import fastavro

    files = sorted(glob.glob(os.path.join(path, "**", "*.avro"), recursive=True))
    if os.path.isfile(path):
        files = [path]
    records = []
    for fn in files:
        with open(fn, "rb") as fh:
            for rec in fastavro.reader(fh):
                records.append(rec)
    if only_sso:
        records = [r for r in records if (r.get("diaSource") or {}).get("ssObjectId") not in (None, 0)]
    return records


def read_parquet_alerts(path, only_sso=True):
    """Read Fink Data Transfer / test parquet files of full alerts."""
    df = pd.read_parquet(path)
    records = df.to_dict(orient="records")
    if only_sso:
        records = [r for r in records if (r.get("diaSource") or {}).get("ssObjectId") not in (None, 0)
                   and r.get("ssSource") is not None]
    return records


def normalise_lightcurve(df: pd.DataFrame) -> pd.DataFrame:
    """Map Fink /sso or /ssobulk columns to the names analyse_history expects.

    Strips Fink's 'r:'/'f:' prefixes and flattens nested diaSource/ssSource
    structs if present. Raises a clear error listing what is missing.
    """
    df = df.copy()
    df.columns = [c.split(":", 1)[1] if ":" in c else c for c in df.columns]
    for struct in ("diaSource", "ssSource"):
        if struct in df.columns and isinstance(df[struct].dropna().iloc[0] if df[struct].notna().any() else None, dict):
            flat = pd.DataFrame(df[struct].apply(lambda x: x or {}).tolist(), index=df.index)
            df = df.drop(columns=[struct]).join(flat, rsuffix=f"_{struct}")
    from .photometry import best_flux, flux_to_mag, magerr_from_flux

    if "mag" not in df.columns:
        flux, err = best_flux(df)
        df["mag"] = flux_to_mag(flux)
        df["magerr"] = magerr_from_flux(flux, err)
    if "mjd" not in df.columns and "midpointMjdTai" in df.columns:
        df["mjd"] = df["midpointMjdTai"]
    if "designation" not in df.columns:
        for alt in ("sso_name", "unpacked_primary_provisional_designation", "ssObjectId"):
            if alt in df.columns:
                df["designation"] = df[alt]
                break
    need = ["designation", "mjd", "mag", "magerr", "band", "helioRange", "topoRange", "phaseAngle"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Light curve is missing {missing}. Columns available: {sorted(df.columns)[:80]}")
    return df
