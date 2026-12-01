"""Orbit oddity flags from the mpc_orbits section of a Rubin alert.

Every rule returns a boolean Series; `orbit_flags` gathers them with a
weight (0-10) and a plain-English reason so a human can triage quickly.
"""

import re

import numpy as np
import pandas as pd

A_JUPITER = 5.2026  # au

# (tag, weight, reason)
ORBIT_RULES = [
    ("hyperbolic", 10, "Hyperbolic orbit (e >= 1): possible interstellar visitor"),
    ("vatira", 10, "Orbit entirely inside Venus's (Q < 0.718 au): almost none known"),
    ("retrograde", 8, "Retrograde orbit (i > 90 deg): rare for an asteroid"),
    ("earth_coorbital", 8, "Shares Earth's orbit (a within 0.02 au of 1 au): quasi-satellite or Trojan candidate"),
    ("uranus_trojan", 8, "Near Uranus's semi-major axis: Uranus Trojans are extremely rare"),
    ("atira", 7, "Orbit entirely inside Earth's (Q < 0.983 au)"),
    ("damocloid", 7, "Asteroid with Tisserand T_J < 2: a dormant comet look-alike"),
    ("mars_trojan", 7, "Near Mars's semi-major axis with low e: Mars Trojan candidate"),
    ("tiny_perihelion", 7, "Perihelion inside 0.15 au: roasted by the Sun, may crack or shed dust"),
    ("large_pha", 7, "Potentially hazardous and large (MOID <= 0.05 au, H <= 18)"),
    ("nongrav", 6, "MPC orbit already needs non-gravitational terms: outgassing or strong Yarkovsky"),
    ("pha", 6, "Potentially hazardous (Earth MOID <= 0.05 au, H <= 22)"),
    ("neptune_trojan", 6, "Near Neptune's semi-major axis: Neptune Trojan candidate"),
    ("aco", 5, "Asteroid on a comet-like orbit (2 <= T_J < 3, q > 1.3 au)"),
    ("centaur", 5, "Centaur (between Jupiter and Neptune): these often switch on activity"),
    ("high_inc_main_belt", 5, "Main-belt asteroid with inclination above 35 deg"),
    ("high_e_main_belt", 4, "Main-belt asteroid with eccentricity above 0.35"),
]
ORBIT_WEIGHTS = {t: w for t, w, _ in ORBIT_RULES}
ORBIT_REASONS = {t: r for t, _, r in ORBIT_RULES}

_COMET_RE = re.compile(r"^(\d+[PDI]|[PCDXAI]/)")


def _col(df, name):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def is_comet_designation(designation: pd.Series) -> pd.Series:
    return designation.fillna("").astype(str).str.strip().str.match(_COMET_RE)


def orbital_elements(mpc: pd.DataFrame) -> pd.DataFrame:
    """Return a, e, i, q, Q, T_J with gaps filled where the algebra allows."""
    a, e, i, q = _col(mpc, "a"), _col(mpc, "e"), _col(mpc, "i"), _col(mpc, "q")
    # Early alerts carried q and e but not a.
    with np.errstate(divide="ignore", invalid="ignore"):
        a = a.where(a.notna(), np.where(e < 1, q / (1 - e), np.nan))
        q = q.where(q.notna(), a * (1 - e))
        Q = np.where(e < 1, a * (1 + e), np.inf)
        tj = A_JUPITER / a + 2 * np.cos(np.radians(i)) * np.sqrt((a / A_JUPITER) * (1 - e ** 2))
    tj = pd.Series(np.where(e < 1, tj, np.nan), index=mpc.index)
    return pd.DataFrame({"a": a, "e": e, "i": i, "q": q, "Q": Q, "T_J": tj}, index=mpc.index)


def is_main_belt(el: pd.DataFrame) -> pd.Series:
    """Classic asteroid-belt orbit that should be inert (the home of main-belt comets)."""
    return (el.a > 2.0) & (el.a < 3.3) & (el.T_J > 3.08) & (el.q > 1.6)


def orbit_flags(mpc: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule, plus helper columns."""
    el = orbital_elements(mpc)
    a, e, i, q, Q, tj = el.a, el.e, el.i, el.q, el.Q, el.T_J
    H = _col(mpc, "h")
    moid = _col(mpc, "earth_moid")
    desig = mpc["designation"] if "designation" in mpc.columns else pd.Series("", index=mpc.index)
    comet = is_comet_designation(desig)
    asteroid = ~comet

    nongrav_terms = pd.Series(False, index=mpc.index)
    for term in ("a1", "a2", "a3"):
        v = _col(mpc, term)
        nongrav_terms |= v.notna() & (v != 0)
    yark, yark_unc = _col(mpc, "yarkovsky"), _col(mpc, "yarkovsky_unc")
    strong_yark = yark.notna() & yark_unc.notna() & (yark_unc > 0) & ((yark / yark_unc).abs() > 5)

    f = pd.DataFrame(index=mpc.index)
    f["hyperbolic"] = e >= 1.0
    f["vatira"] = asteroid & (Q < 0.718)
    f["retrograde"] = asteroid & (i > 90)
    f["earth_coorbital"] = asteroid & ((a - 1.0).abs() < 0.02)
    f["uranus_trojan"] = asteroid & ((a - 19.19).abs() < 0.2) & (e < 0.2)
    f["atira"] = asteroid & (Q < 0.983) & ~f["vatira"]
    f["damocloid"] = asteroid & (tj < 2)
    f["mars_trojan"] = asteroid & ((a - 1.5237).abs() < 0.008) & (e < 0.2)
    f["tiny_perihelion"] = asteroid & (q < 0.15)
    f["large_pha"] = asteroid & (moid <= 0.05) & (H <= 18)
    f["nongrav"] = asteroid & (nongrav_terms | strong_yark)
    f["pha"] = asteroid & (moid <= 0.05) & (H <= 22) & ~f["large_pha"]
    f["neptune_trojan"] = asteroid & ((a - 30.07).abs() < 0.4) & (e < 0.2)
    f["aco"] = asteroid & (tj >= 2) & (tj < 3) & (q > 1.3)
    f["centaur"] = asteroid & (a > 5.2) & (a < 30.1) & (q > 5.2)
    f["high_inc_main_belt"] = asteroid & (a > 2.0) & (a < 3.3) & (i > 35)
    f["high_e_main_belt"] = asteroid & (a > 2.0) & (a < 3.3) & (e > 0.35) & (q > 1.3)
    f = f.fillna(False).astype(bool)

    f["is_comet"] = comet
    f["main_belt"] = is_main_belt(el).fillna(False)
    return f.join(el)
