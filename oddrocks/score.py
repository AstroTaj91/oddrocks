"""Combine orbit, activity and rotation flags into one ranked priority score."""

import numpy as np
import pandas as pd

from .activity import ACTIVITY_REASONS, ACTIVITY_WEIGHTS, activity_features, activity_flags
from .orbits import ORBIT_REASONS, ORBIT_WEIGHTS, orbit_flags
from .rotation import ROTATION_REASONS, ROTATION_WEIGHTS, analyse_history, rotation_flags

COMBO_RULES = [
    ("main_belt_comet_candidate", 10, "Activity on an ordinary main-belt orbit: possible main-belt comet (only a few dozen known)"),
    ("active_neo", 9, "Activity on a near-Earth orbit: very rare (think Phaethon)"),
    ("active_with_nongrav", 9, "Activity plus an orbit that already needs non-gravitational forces"),
    ("active_dormant_comet", 8, "Activity on a comet-like asteroid orbit (ACO, Damocloid or Centaur): a comet waking up"),
    ("comet_outburst", 6, "Known comet brightening sharply (outburst)"),
]
COMBO_WEIGHTS = {t: w for t, w, _ in COMBO_RULES}
COMBO_REASONS = {t: r for t, _, r in COMBO_RULES}

ALL_WEIGHTS = {**ORBIT_WEIGHTS, **ACTIVITY_WEIGHTS, **ROTATION_WEIGHTS, **COMBO_WEIGHTS}
ALL_REASONS = {**ORBIT_REASONS, **ACTIVITY_REASONS, **ROTATION_REASONS, **COMBO_REASONS}
FAMILY = {**{k: "orbit" for k in ORBIT_WEIGHTS}, **{k: "activity" for k in ACTIVITY_WEIGHTS},
          **{k: "rotation" for k in ROTATION_WEIGHTS}, **{k: "combo" for k in COMBO_WEIGHTS}}
FAMILY["history_outburst"] = "activity"


def _combos(orb: pd.DataFrame, act_any: pd.Series, act: pd.DataFrame) -> pd.DataFrame:
    c = pd.DataFrame(index=orb.index)
    comet = orb.get("is_comet", pd.Series(False, index=orb.index))
    asteroid_active = act_any & ~comet
    neo = orb.q < 1.3
    c["main_belt_comet_candidate"] = asteroid_active & orb.main_belt
    c["active_neo"] = asteroid_active & neo
    c["active_with_nongrav"] = asteroid_active & orb.get("nongrav", False)
    c["active_dormant_comet"] = asteroid_active & (orb.get("aco", False) | orb.get("damocloid", False) | orb.get("centaur", False))
    strong = act.get("outburst_strong", False)
    if "history_outburst" in act:
        strong = strong | act["history_outburst"]
    c["comet_outburst"] = comet & strong
    return c.fillna(False).astype(bool)


def _rank(flags: pd.DataFrame, comet: pd.Series) -> pd.DataFrame:
    tags, scores, reasons = [], [], []
    for i, row in flags.iterrows():
        hit = [t for t in flags.columns if bool(row[t])]
        if comet.get(i, False):
            # comets are meant to be active; only outbursts are news
            hit = [t for t in hit if FAMILY.get(t) != "activity" or t == "outburst_strong"]
        if not hit:
            tags.append(""), scores.append(0.0), reasons.append("")
            continue
        hit.sort(key=lambda t: -ALL_WEIGHTS[t])
        families = {FAMILY[t] for t in hit if FAMILY[t] != "combo"}
        s = min(10.0, ALL_WEIGHTS[hit[0]] + 0.5 * (len(families) - 1))
        tags.append(",".join(hit))
        scores.append(s)
        reasons.append(" | ".join(ALL_REASONS[t] for t in hit))
    return pd.DataFrame({"score": scores, "tags": tags, "why": reasons}, index=flags.index)


def score_alerts(dia: pd.DataFrame, ss: pd.DataFrame, mpc: pd.DataFrame, cutouts: pd.Series = None) -> pd.DataFrame:
    """Score single alerts. Inputs are row-aligned DataFrames of the alert sections."""
    orb = orbit_flags(mpc)
    feats = activity_features(dia, ss, mpc, cutouts)
    act = activity_flags(feats)
    act_any = act.any(axis=1)
    combo = _combos(orb, act_any, act)
    flag_cols = [c for c in orb.columns if c in ORBIT_WEIGHTS]
    flags = pd.concat([orb[flag_cols], act, combo], axis=1)
    ranked = _rank(flags, orb.is_comet)

    out = pd.DataFrame(index=dia.index)
    out["diaSourceId"] = dia.get("diaSourceId")
    out["ssObjectId"] = dia.get("ssObjectId")
    desig = None
    for src, col in ((mpc, "designation"), (ss, "designation")):
        if col in src.columns:
            desig = src[col] if desig is None else desig.fillna(src[col])
    out["designation"] = desig
    out["mjd"] = dia.get("midpointMjdTai")
    out = out.join(feats).join(orb[["a", "e", "i", "q", "Q", "T_J", "is_comet", "main_belt"]]).join(ranked)
    return out.sort_values("score", ascending=False)


def score_object_history(lc: pd.DataFrame, orbits: pd.DataFrame = None, key: str = "designation") -> pd.DataFrame:
    """Score whole light curves (one row per object).

    lc needs: key, mjd, mag, magerr, band, helioRange, topoRange, phaseAngle.
    orbits (optional) is indexed by key with mpc_orbits columns (a, e, i, q, h, earth_moid, ...).
    """
    rows = {}
    for name, det in lc.groupby(key):
        H_hint = np.nan
        if orbits is not None and name in orbits.index and "h" in orbits.columns:
            H_hint = pd.to_numeric(orbits.loc[name, "h"], errors="coerce")
        rows[name] = analyse_history(det, H_hint=H_hint)
    h = pd.DataFrame.from_dict(rows, orient="index")
    h.index.name = key
    if h.empty:
        return h
    rot = rotation_flags(h)

    if orbits is not None:
        orb_in = orbits.reindex(h.index)
        if "designation" not in orb_in.columns:
            orb_in = orb_in.assign(designation=orb_in.index)
        orb = orbit_flags(orb_in)
    else:
        orb = orbit_flags(pd.DataFrame({"designation": h.index}, index=h.index))
    act = rot[["history_outburst"]]
    combo = _combos(orb, rot["history_outburst"], act)
    flag_cols = [c for c in orb.columns if c in ORBIT_WEIGHTS]
    flags = pd.concat([orb[flag_cols], rot, combo], axis=1)
    ranked = _rank(flags, orb.is_comet)
    out = h.join(orb[["a", "e", "i", "q", "T_J", "is_comet", "main_belt"]]).join(ranked)
    return out.sort_values("score", ascending=False)
