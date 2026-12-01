"""Run with:  python -m pytest -q tests"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from synthetic import make_alert_set, make_lightcurve  # noqa: E402

from oddrocks import score_alerts, score_object_history  # noqa: E402
from oddrocks.cutouts import analyse_cutout  # noqa: E402
from oddrocks.orbits import orbit_flags  # noqa: E402


def test_alert_zoo():
    dia, ss, mpc, cut, expect = make_alert_set()
    res = score_alerts(dia, ss, mpc, cut).sort_index()
    for (name, want), tags in zip(expect, res.tags):
        got = set(filter(None, tags.split(",")))
        if want:
            assert want in got, (name, tags)
        else:
            assert not got, (name, tags)


def test_comets_not_flagged_for_being_fuzzy():
    dia, ss, mpc, cut, expect = make_alert_set()
    res = score_alerts(dia, ss, mpc, cut)
    comet = res[res.designation.str.startswith("C/")]
    assert (comet.score == 0).all()


def test_trailed_object_skips_cutout_test():
    from synthetic import make_cutout

    out = analyse_cutout(make_cutout(), 0.41, trail_length_arcsec=5.0)
    assert not out["cutout_ok"]


def test_point_source_is_clean():
    from synthetic import make_cutout

    vals = [analyse_cutout(make_cutout(), 0.41)["coma_frac"] for _ in range(20)]
    assert np.nanmax(np.abs(vals)) < 0.08


def test_orbit_rules():
    mpc = pd.DataFrame([
        dict(designation="2026 AA", a=2.6, e=0.1, i=5, q=2.34, h=17, earth_moid=1.5),
        dict(designation="2026 AB", a=1.005, e=0.1, i=5, q=0.9, h=24),
        dict(designation="2026 AC", a=np.nan, e=0.2, i=12, q=0.4, h=18),  # a from q,e -> 0.5, Q 0.6: vatira
        dict(designation="2P/Encke", a=2.2, e=0.85, i=11, q=0.33),
    ])
    f = orbit_flags(mpc)
    assert not f.loc[0, ["hyperbolic", "retrograde", "atira", "vatira"]].any() and f.loc[0, "main_belt"]
    assert f.loc[1, "earth_coorbital"]
    assert f.loc[2, "vatira"] and abs(f.loc[2, "a"] - 0.5) < 1e-9
    assert f.loc[3, "is_comet"] and not f.loc[3, "tiny_perihelion"]


def test_lightcurves():
    lc = pd.concat([
        make_lightcurve("fast_big", n=80, period_h=1.4, amp=0.4, H=17, seed=1),
        make_lightcurve("normal", n=80, period_h=7.3, amp=0.3, H=17, seed=2),
        make_lightcurve("elongated", n=80, period_h=9.0, amp=1.3, H=18, seed=3),
        make_lightcurve("outburst", n=60, period_h=5.0, amp=0.1, H=16, outburst=1.2, seed=4),
        make_lightcurve("fast_small", n=80, period_h=0.6, amp=0.4, H=24, seed=5),
    ])
    names = ["fast_big", "normal", "elongated", "outburst", "fast_small"]
    orb = pd.DataFrame({"a": 2.6, "e": 0.1, "i": 5.0, "q": 2.34, "h": [17, 17, 18, 16, 24]}, index=names)
    r = score_object_history(lc, orb)
    assert abs(r.loc["fast_big", "spin_period_h"] - 1.4) < 0.05
    assert "spin_barrier_breaker" in r.loc["fast_big", "tags"]
    assert abs(r.loc["normal", "spin_period_h"] - 7.3) < 0.1 and r.loc["normal", "score"] == 0
    assert "extreme_amplitude" in r.loc["elongated", "tags"]
    assert "history_outburst" in r.loc["outburst", "tags"]
    assert r.loc["fast_small", "score"] == 0  # small monoliths may spin fast


def test_real_rubin_alerts_are_quiet():
    """Three ordinary main-belt asteroids from real Rubin alerts (Fink test set)."""
    path = os.path.join(os.path.dirname(__file__), "data", "rubin_sso_sample.parquet")
    if not os.path.exists(path):
        return
    from oddrocks.io import alerts_to_frames, read_parquet_alerts

    dia, ss, mpc, cut = alerts_to_frames(read_parquet_alerts(path))
    res = score_alerts(dia, ss, mpc, cut)
    assert len(res) == 3 and (res.score == 0).all()
    assert res.coma_frac.abs().max() < 0.15
