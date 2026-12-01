"""Small client for the public Fink/LSST REST API (https://api.lsst.fink-portal.org).

Endpoints used (documented at doc.lsst.fink-broker.org/services/api/solar_system):
  /api/v1/sso      alerts for named objects (optionally with Miriade ephemerides)
  /api/v1/ssobulk  every SSO light curve Fink holds, refreshed monthly (parquet)
  /api/v1/ssoft    per-object phase-curve and spin fits (parquet)
  /api/v1/cutouts  image stamps for one diaSourceId
"""

import io
import time

import pandas as pd
import requests

BASE = "https://api.lsst.fink-portal.org/api/v1"


def _post(endpoint, payload, timeout=300, tries=3):
    last = None
    for k in range(tries):
        try:
            r = requests.post(f"{BASE}/{endpoint}", json=payload, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"{endpoint}: HTTP {r.status_code} {r.text[:200]}")
        except requests.RequestException as exc:
            last = exc
        time.sleep(3 * (k + 1))
    raise last


def sso(names, columns=None, with_ephem=False):
    """Alerts for one or more objects. names: str or list of designations/numbers."""
    if not isinstance(names, str):
        names = ",".join(str(n) for n in names)
    payload = {"n_or_d": names, "output-format": "json"}
    if columns:
        payload["columns"] = ",".join(columns)
    if with_ephem:
        payload["withEphem"] = True
    return pd.read_json(io.BytesIO(_post("sso", payload).content))


def ssobulk(name=None):
    """Full SSO light-curve table (large, parquet). Pass name for one object."""
    payload = {} if name is None else {"sso_name": name}
    return pd.read_parquet(io.BytesIO(_post("ssobulk", payload, timeout=1800).content))


def ssoft(flavor="HG1G2", name=None, version=None):
    payload = {"output-format": "parquet", "flavor": flavor}
    if name:
        payload["sso_name"] = name
    if version:
        payload["version"] = version
    return pd.read_parquet(io.BytesIO(_post("ssoft", payload, timeout=900).content))


def schema(endpoint):
    """Column list for ssobulk or ssoft (useful when Fink changes names)."""
    return _post(endpoint, {"schema": True}).json()


def cutout(dia_source_id, kind="Difference"):
    r = _post("cutouts", {"diaSourceId": str(dia_source_id), "kind": kind, "output-format": "FITS"})
    return r.content
