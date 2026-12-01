# Copyright 2026 AstroLab Software
# Author: Taj Sarin (Tempus Innovation Corp.)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Select known Solar System objects that look odd: active, outbursting, or on rare orbits"""

import pandas as pd

from fink_filters.rubin.livestream.filter_odd_sso import utils as u

DESCRIPTION = (
    "Select MPC-associated Solar System alerts showing activity (coma, tail, outburst) "
    "or rare orbits (hyperbolic, retrograde, Atira/Vatira, Earth co-orbital, Damocloid, large PHA)"
)
HBASE_SUPPORT = True

# Orbit-only tags that are rare enough to stream on their own
RARE_ORBIT_TAGS = [
    "hyperbolic",
    "vatira",
    "retrograde",
    "earth_coorbital",
    "uranus_trojan",
    "atira",
    "damocloid",
    "mars_trojan",
    "tiny_perihelion",
    "large_pha",
]


def odd_sso(
    diaSource: pd.DataFrame,
    ssSource: pd.DataFrame,
    mpc_orbits: pd.DataFrame,
    cutoutDifference: pd.Series,
) -> pd.Series:
    """Flag Solar System alerts that are active or on rare orbits.

    Activity tests (asteroids only; comets are expected to be active):
    - minor-axis broadening of the source moments over the PSF moments
      (immune to trailing), >= 1.25 at SNR >= 20
    - brightness at least 1 mag above the pipeline ephemeris (ssSource.ephVmag)
    - PSF-subtracted difference cutout: leftover ring light (coma) or a
      one-sided excess (tail), using the PSFIMAGE and variance planes

    Orbit tests: see RARE_ORBIT_TAGS.

    Parameters
    ----------
    diaSource: pd.DataFrame
        Full diaSource section of an alert (dictionary exploded)
    ssSource: pd.DataFrame
        Full ssSource section of an alert (dictionary exploded)
    mpc_orbits: pd.DataFrame
        Full mpc_orbits section of an alert (dictionary exploded)
    cutoutDifference: pd.Series
        Difference image cutouts (FITS bytes)

    Returns
    -------
    out: pd.Series
        Booleans: True for odd Solar System objects, False otherwise.

    Examples
    --------
    >>> from fink_filters.rubin.utils import apply_block
    >>> df2 = apply_block(df, "fink_filters.rubin.livestream.filter_odd_sso.filter.odd_sso")
    >>> df2.count()
    0
    """
    is_sso = diaSource["ssObjectId"].fillna(0).astype("int64") != 0
    out = pd.Series(False, index=diaSource.index)
    if not is_sso.any():
        return out

    dia = diaSource[is_sso]
    ss = (
        ssSource[is_sso]
        if isinstance(ssSource, pd.DataFrame)
        else pd.DataFrame(index=dia.index)
    )
    mpc = (
        mpc_orbits[is_sso]
        if isinstance(mpc_orbits, pd.DataFrame)
        else pd.DataFrame(index=dia.index)
    )

    orb = u.orbit_flags(mpc)
    rare_orbit = orb[RARE_ORBIT_TAGS].any(axis=1)

    # cheap features first; cutouts only for clean, bright-enough asteroid detections
    feats = u.activity_features(dia, ss, mpc, cutouts=None)
    need_pixels = feats["clean"] & (feats["snr"] >= 20) & ~orb["is_comet"]
    if need_pixels.any():
        cut = u.activity_features(
            dia[need_pixels],
            ss[need_pixels],
            mpc[need_pixels],
            cutouts=cutoutDifference[is_sso][need_pixels],
        )
        for c in ("coma_frac", "coma_sigma", "tail_sigma", "tail_frac"):
            feats[c] = cut[c].reindex(feats.index)
    act = u.activity_flags(feats)
    active = act.any(axis=1) & ~orb["is_comet"]

    out.loc[dia.index] = (rare_orbit | active).to_numpy()
    return out


if __name__ == "__main__":
    from fink_filters.tester import spark_unit_tests

    globs = globals()
    spark_unit_tests(globs, load_rubin_df=True)
