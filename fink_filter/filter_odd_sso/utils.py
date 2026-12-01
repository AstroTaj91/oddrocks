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
"""Helpers for filter_odd_sso: orbit oddity rules, activity tests, PSF-subtracted cutout analysis.

Generated from the oddrocks package (photometry.py, orbits.py, cutouts.py, activity.py)
so that the filter is self-contained inside fink-filters.
"""

import io
import re

import numpy as np
import pandas as pd

# ---- from oddrocks/photometry.py ----
# Rubin fluxes are in nJy. m_AB = 31.4 - 2.5 log10(flux_nJy)
ZP_NJY = 31.4

# Mean asteroid colours, expressed as m_band - V. These are rough averages of
# S- and C-type colours in LSST bands; an individual rock can differ by ~0.2 mag.
# The single-alert brightness test therefore uses a generous threshold, and the
# history test calibrates each object against itself instead.
BAND_MINUS_V = {"u": 1.40, "g": 0.28, "r": -0.18, "i": -0.29, "z": -0.30, "y": -0.30}

LIGHT_TIME_DAYS_PER_AU = 0.0057755183  # 1 AU / c, in days


def flux_to_mag(flux):
    flux = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, ZP_NJY - 2.5 * np.log10(flux), np.nan)


def magerr_from_flux(flux, flux_err):
    flux = np.asarray(flux, dtype=float)
    flux_err = np.asarray(flux_err, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, 1.0857362 * flux_err / flux, np.nan)


def best_flux(dia: pd.DataFrame):
    """Pick the flux that best represents a moving object.

    A fast mover is smeared into a short trail and the PSF fit then
    underestimates its flux. When the trail fit is valid and brighter, use it.
    """
    psf = dia.get("psfFlux", pd.Series(np.nan, index=dia.index)).astype(float)
    psf_err = dia.get("psfFluxErr", pd.Series(np.nan, index=dia.index)).astype(float)
    trail = dia.get("trailFlux", pd.Series(np.nan, index=dia.index)).astype(float)
    trail_err = dia.get("trailFluxErr", pd.Series(np.nan, index=dia.index)).astype(
        float
    )
    trail_bad = (
        dia.get("trail_flag", pd.Series(False, index=dia.index))
        .fillna(True)
        .astype(bool)
    )
    use_trail = (~trail_bad) & np.isfinite(trail) & (trail > psf)
    flux = np.where(use_trail, trail, psf)
    err = np.where(use_trail, trail_err, psf_err)
    return pd.Series(flux, index=dia.index), pd.Series(err, index=dia.index)


def hg_phase_function(alpha_deg, G=0.15):
    """IAU H,G phase function. Returns the reduced-magnitude term (mag)."""
    a = np.radians(np.asarray(alpha_deg, dtype=float))
    G = np.asarray(G, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.tan(a / 2.0)
        phi1 = np.exp(-3.33 * t**0.63)
        phi2 = np.exp(-1.87 * t**1.22)
        return -2.5 * np.log10((1 - G) * phi1 + G * phi2)


def valid_distances(helio, topo):
    """Early-2026 alerts carried placeholder distances (~1e-8). Treat those as missing."""
    helio = np.asarray(helio, dtype=float)
    topo = np.asarray(topo, dtype=float)
    return np.isfinite(helio) & np.isfinite(topo) & (helio > 1e-3) & (topo > 1e-4)


def predicted_band_mag(H, G, helio, topo, alpha, band):
    """Predicted apparent magnitude in an LSST band from the MPC H (V band)."""
    H = np.asarray(H, dtype=float)
    G = np.where(np.isfinite(np.asarray(G, dtype=float)), G, 0.15)
    ok = valid_distances(helio, topo)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (
            H
            + 5 * np.log10(np.asarray(helio, float) * np.asarray(topo, float))
            + hg_phase_function(alpha, G)
        )
    off = np.array([BAND_MINUS_V.get(str(b), np.nan) for b in np.asarray(band)])
    return np.where(ok, v + off, np.nan)


def reduced_mag(mag, helio, topo, band):
    """Magnitude moved to 1 AU from Sun and Earth, converted to V."""
    ok = valid_distances(helio, topo)
    off = np.array([BAND_MINUS_V.get(str(b), np.nan) for b in np.asarray(band)])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (
            np.asarray(mag, float)
            - 5 * np.log10(np.asarray(helio, float) * np.asarray(topo, float))
            - off
        )
    return np.where(ok, r, np.nan)


def h_to_diameter_km(H, albedo=0.14):
    """Rough diameter from absolute magnitude (default: mixed-population albedo)."""
    return 1329.0 / np.sqrt(albedo) * 10 ** (-0.2 * np.asarray(H, dtype=float))


# ---- from oddrocks/orbits.py ----
A_JUPITER = 5.2026  # au

# (tag, weight, reason)
ORBIT_RULES = [
    ("hyperbolic", 10, "Hyperbolic orbit (e >= 1): possible interstellar visitor"),
    ("vatira", 10, "Orbit entirely inside Venus's (Q < 0.718 au): almost none known"),
    ("retrograde", 8, "Retrograde orbit (i > 90 deg): rare for an asteroid"),
    (
        "earth_coorbital",
        8,
        "Shares Earth's orbit (a within 0.02 au of 1 au): quasi-satellite or Trojan candidate",
    ),
    (
        "uranus_trojan",
        8,
        "Near Uranus's semi-major axis: Uranus Trojans are extremely rare",
    ),
    ("atira", 7, "Orbit entirely inside Earth's (Q < 0.983 au)"),
    ("damocloid", 7, "Asteroid with Tisserand T_J < 2: a dormant comet look-alike"),
    ("mars_trojan", 7, "Near Mars's semi-major axis with low e: Mars Trojan candidate"),
    (
        "tiny_perihelion",
        7,
        "Perihelion inside 0.15 au: roasted by the Sun, may crack or shed dust",
    ),
    ("large_pha", 7, "Potentially hazardous and large (MOID <= 0.05 au, H <= 18)"),
    (
        "nongrav",
        6,
        "MPC orbit already needs non-gravitational terms: outgassing or strong Yarkovsky",
    ),
    ("pha", 6, "Potentially hazardous (Earth MOID <= 0.05 au, H <= 22)"),
    ("neptune_trojan", 6, "Near Neptune's semi-major axis: Neptune Trojan candidate"),
    ("aco", 5, "Asteroid on a comet-like orbit (2 <= T_J < 3, q > 1.3 au)"),
    (
        "centaur",
        5,
        "Centaur (between Jupiter and Neptune): these often switch on activity",
    ),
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
        tj = A_JUPITER / a + 2 * np.cos(np.radians(i)) * np.sqrt(
            (a / A_JUPITER) * (1 - e**2)
        )
    tj = pd.Series(np.where(e < 1, tj, np.nan), index=mpc.index)
    return pd.DataFrame(
        {"a": a, "e": e, "i": i, "q": q, "Q": Q, "T_J": tj}, index=mpc.index
    )


def is_main_belt(el: pd.DataFrame) -> pd.Series:
    """Classic asteroid-belt orbit that should be inert (the home of main-belt comets)."""
    return (el.a > 2.0) & (el.a < 3.3) & (el.T_J > 3.08) & (el.q > 1.6)


def orbit_flags(mpc: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule, plus helper columns."""
    el = orbital_elements(mpc)
    a, e, i, q, Q, tj = el.a, el.e, el.i, el.q, el.Q, el.T_J
    H = _col(mpc, "h")
    moid = _col(mpc, "earth_moid")
    desig = (
        mpc["designation"]
        if "designation" in mpc.columns
        else pd.Series("", index=mpc.index)
    )
    comet = is_comet_designation(desig)
    asteroid = ~comet

    nongrav_terms = pd.Series(False, index=mpc.index)
    for term in ("a1", "a2", "a3"):
        v = _col(mpc, term)
        nongrav_terms |= v.notna() & (v != 0)
    yark, yark_unc = _col(mpc, "yarkovsky"), _col(mpc, "yarkovsky_unc")
    strong_yark = (
        yark.notna() & yark_unc.notna() & (yark_unc > 0) & ((yark / yark_unc).abs() > 5)
    )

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


# ---- from oddrocks/cutouts.py ----
PIXEL_SCALE = 0.2  # arcsec per LSSTCam pixel


def _gaussian_psf(sigma_px, n=41):
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    g = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * sigma_px**2))
    return g / g.sum()


def _load(cutout):
    """Return (image, uncertainty or None, psf or None)."""
    if cutout is None:
        return None, None, None
    if isinstance(cutout, np.ndarray):
        return cutout.astype(float), None, None
    try:
        from astropy.io import fits

        with fits.open(io.BytesIO(bytes(cutout)), ignore_missing_simple=True) as hdul:
            img = unc = psf = None
            for hdu in hdul:
                if hdu.data is None or np.ndim(hdu.data) != 2:
                    continue
                name = (hdu.name or "").upper()
                if name == "UNCERT":
                    unc = np.asarray(hdu.data, float)
                elif name == "PSFIMAGE":
                    psf = np.asarray(hdu.data, float)
                elif img is None:
                    img = np.asarray(hdu.data, float)
            return img, unc, psf
    except Exception:
        return None, None, None


def _shift_psf(psf, shape, cy, cx):
    """Place the PSF (centred in its own array) at sub-pixel-rounded (cy, cx)."""
    from scipy.ndimage import shift as nd_shift

    psf = np.where(np.isfinite(psf), psf, 0.0)
    psf = psf / psf.sum()
    py, px = (np.array(psf.shape) - 1) / 2.0
    ny, nx = shape
    big = np.zeros((ny + psf.shape[0], nx + psf.shape[1]))
    oy, ox = (
        int(round(cy - py)) + psf.shape[0] // 2,
        int(round(cx - px)) + psf.shape[1] // 2,
    )
    big[oy : oy + psf.shape[0], ox : ox + psf.shape[1]] = psf
    out = big[
        psf.shape[0] // 2 : psf.shape[0] // 2 + ny,
        psf.shape[1] // 2 : psf.shape[1] // 2 + nx,
    ]
    fy, fx = (cy - py) - round(cy - py), (cx - px) - round(cx - px)
    return nd_shift(out, (fy, fx), order=1, mode="constant")


def analyse_cutout(cutout, psf_sigma_arcsec, trail_length_arcsec=0.0):
    """Coma and tail metrics for one difference cutout.

    coma_frac  : leftover light in the 3-6 sigma ring / core flux (0 for a point source)
    coma_sigma : significance of that leftover light
    tail_sigma : significance of the brightest 45-degree wedge in the leftover light
    tail_frac  : that wedge's light / core flux
    tail_angle : wedge direction, degrees counter-clockwise from +x (pixel frame)
    """
    out = dict(
        coma_frac=np.nan,
        coma_sigma=np.nan,
        tail_sigma=np.nan,
        tail_frac=np.nan,
        tail_angle=np.nan,
        used_psf_image=False,
        cutout_ok=False,
    )
    img, unc, psf = _load(cutout)
    if (
        img is None
        or img.size < 100
        or not np.isfinite(psf_sigma_arcsec)
        or psf_sigma_arcsec <= 0
    ):
        return out
    s = psf_sigma_arcsec / PIXEL_SCALE
    if (
        np.isfinite(trail_length_arcsec)
        and trail_length_arcsec > 2 * 2.355 * psf_sigma_arcsec
    ):
        return out
    img = np.where(np.isfinite(img), img, 0.0)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]

    c0y, c0x = (ny - 1) / 2.0, (nx - 1) / 2.0
    near = (xx - c0x) ** 2 + (yy - c0y) ** 2 <= (2.5 * s) ** 2
    pk = np.unravel_index(np.argmax(np.where(near, img, -np.inf)), img.shape)
    win = (xx - pk[1]) ** 2 + (yy - pk[0]) ** 2 <= (1.5 * s) ** 2
    w = np.clip(img * win, 0, None)
    if w.sum() <= 0:
        return out
    cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    r = np.hypot(xx - cx, yy - cy)

    # noise per pixel: UNCERT plane if present, else MAD of the outer region
    outer = r >= min(6 * s, min(nx, ny) / 2.0 - 1)
    mad = 1.4826 * np.median(np.abs(img[outer] - np.median(img[outer])))
    if (
        unc is not None
        and unc.shape == img.shape
        and np.isfinite(unc).any()
        and mad > 0
    ):
        unc = np.where(np.isfinite(unc) & (unc > 0), unc, np.nanmedian(unc))
        # Real Rubin cutouts store a variance in this plane despite its name.
        # Pick whichever reading (sigma or variance) matches the measured noise.
        med = np.median(unc)
        as_var = abs(np.log(np.sqrt(med) / mad)) < abs(np.log(med / mad))
        sig_pix = np.sqrt(unc) if as_var else unc
    else:
        sig_pix = np.full(img.shape, mad)
    if not np.all(np.isfinite(sig_pix)) or np.median(sig_pix) <= 0:
        return out

    if psf is not None and np.isfinite(psf).any() and np.nansum(psf) > 0:
        model = _shift_psf(psf, img.shape, cy, cx)
        out["used_psf_image"] = True
    else:
        model = _shift_psf(_gaussian_psf(s), img.shape, cy, cx)

    core_mask = r < 1.5 * s
    core = img[core_mask].sum()
    if core <= 10 * np.sqrt((sig_pix[core_mask] ** 2).sum()):
        return out
    resid = img - model * core / model[core_mask].sum()

    ring = (r >= 3 * s) & (r < 6 * s)
    out["coma_frac"] = resid[ring].sum() / core
    out["coma_sigma"] = resid[ring].sum() / np.sqrt((sig_pix[ring] ** 2).sum())

    theta = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
    wedge_ring = (r >= 2 * s) & (r < 7 * s)
    sums, errs = [], []
    for k in range(8):
        m = wedge_ring & (theta >= 45 * k) & (theta < 45 * (k + 1))
        sums.append(resid[m].sum())
        errs.append(np.sqrt((sig_pix[m] ** 2).sum()) if m.any() else np.inf)
    sums, errs = np.array(sums), np.array(errs)
    k = int(np.argmax(sums))
    excess = sums[k] - np.median(sums)
    out["tail_sigma"] = excess / (errs[k] * np.sqrt(1 + 1.0 / 8))
    out["tail_frac"] = excess / core
    out["tail_angle"] = 45 * k + 22.5
    out["cutout_ok"] = True
    return out


# ---- from oddrocks/activity.py ----
# (tag, weight, reason)
ACTIVITY_RULES = [
    ("outburst_strong", 9, "At least 2 mag brighter than its orbit predicts"),
    ("fuzzy_strong", 8, "Image clearly wider than a star in every direction (coma)"),
    ("tail", 7, "Light piled up on one side of the object (tail)"),
    ("outburst", 7, "At least 1 mag brighter than its orbit predicts"),
    ("fuzzy", 6, "Image wider than a star across the direction of motion"),
    ("coma_profile", 6, "Too much light in the halo around the core (coma profile)"),
]
ACTIVITY_WEIGHTS = {t: w for t, w, _ in ACTIVITY_RULES}
ACTIVITY_REASONS = {t: r for t, _, r in ACTIVITY_RULES}

_BAD_FLAGS = [
    "isDipole",
    "pixelFlags_bad",
    "pixelFlags_saturatedCenter",
    "pixelFlags_crCenter",
    "pixelFlags_edge",
    "pixelFlags_nodataCenter",
    "pixelFlags_suspectCenter",
    "pixelFlags_interpolatedCenter",
    "pixelFlags_injectedCenter",
    "shape_flag",
    "centroid_flag",
    "psfFlux_flag",
    "glint_trail",
]


def _num(df, name, default=np.nan):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def clean_detection(dia: pd.DataFrame, min_snr: float = 10.0) -> pd.Series:
    bad = pd.Series(False, index=dia.index)
    for f in _BAD_FLAGS:
        if f in dia.columns:
            bad |= dia[f].fillna(False).astype(bool)
    flux, err = _num(dia, "psfFlux"), _num(dia, "psfFluxErr")
    snr = _num(dia, "snr").where(_num(dia, "snr").notna(), flux / err)
    return (~bad) & (snr >= min_snr) & (flux > 0)


def minor_axis_ratio(ixx, iyy, ixy, pxx, pyy, pxy):
    """sqrt(minor eigenvalue of source moments / minor eigenvalue of PSF moments).

    Motion smears an asteroid along one axis only; the minor axis stays at
    the PSF width unless something (dust) broadens it. So this ratio ignores
    trailing and responds to coma.
    """

    def lam_min(a, b, c):
        return (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c**2)

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(lam_min(ixx, iyy, ixy) / lam_min(pxx, pyy, pxy))


def activity_features(
    dia: pd.DataFrame, ss: pd.DataFrame, mpc: pd.DataFrame, cutouts: pd.Series = None
) -> pd.DataFrame:
    idx = dia.index
    ok = clean_detection(dia)
    flux, ferr = best_flux(dia)
    mag = pd.Series(flux_to_mag(flux), index=idx)
    magerr = pd.Series(magerr_from_flux(flux, ferr), index=idx)
    band = (
        dia["band"].astype(str) if "band" in dia.columns else pd.Series("r", index=idx)
    )
    snr = flux / ferr

    # --- shape
    ratio = pd.Series(
        minor_axis_ratio(
            _num(dia, "ixx"),
            _num(dia, "iyy"),
            _num(dia, "ixy", 0.0),
            _num(dia, "ixxPSF"),
            _num(dia, "iyyPSF"),
            _num(dia, "ixyPSF", 0.0),
        ),
        index=idx,
    )

    # --- brightness vs prediction. Prefer the pipeline's own ephemeris V mag.
    eph_v = _num(ss, "ephVmag")
    off = band.map(BAND_MINUS_V).astype(float)
    pred_eph = (eph_v + off).where(eph_v > 0)
    pred_h = pd.Series(
        predicted_band_mag(
            _num(mpc, "h"),
            _num(mpc, "g"),
            _num(ss, "helioRange"),
            _num(ss, "topoRange"),
            _num(ss, "phaseAngle"),
            band.to_numpy(),
        ),
        index=idx,
    )
    pred = pred_eph.where(pred_eph.notna(), pred_h)
    excess = pred - mag  # positive = brighter than expected
    # floor of 0.35 mag covers unknown colour, phase-slope and H errors
    excess_sig = excess / np.sqrt(magerr**2 + 0.35**2)

    feats = pd.DataFrame(
        {
            "mag": mag,
            "magerr": magerr,
            "band": band,
            "snr": snr,
            "clean": ok,
            "minor_axis_ratio": ratio,
            "extendedness": _num(dia, "extendedness"),
            "trail_length": _num(dia, "trailLength"),
            "pred_mag": pred,
            "mag_excess": excess,
            "mag_excess_sigma": excess_sig,
        },
        index=idx,
    )

    # --- optional pixel tests
    if cutouts is not None:
        psf_sigma = np.sqrt((_num(dia, "ixxPSF") + _num(dia, "iyyPSF")) / 2.0)  # arcsec
        res = [
            analyse_cutout(
                cutouts.get(i), psf_sigma.get(i, np.nan), feats.trail_length.get(i, 0.0)
            )
            if ok.get(i, False)
            else {}
            for i in idx
        ]
        cut = pd.DataFrame(res, index=idx)
        for c in (
            "coma_frac",
            "coma_sigma",
            "tail_sigma",
            "tail_frac",
            "tail_angle",
            "used_psf_image",
        ):
            feats[c] = cut[c] if c in cut else np.nan
    return feats


def activity_flags(feats: pd.DataFrame) -> pd.DataFrame:
    ok = feats["clean"]
    f = pd.DataFrame(index=feats.index)
    shape_ok = ok & (feats.snr >= 20)
    f["fuzzy_strong"] = shape_ok & (feats.minor_axis_ratio >= 1.5)
    f["fuzzy"] = shape_ok & (feats.minor_axis_ratio >= 1.25) & ~f["fuzzy_strong"]
    f["outburst_strong"] = (
        ok & (feats.mag_excess >= 2.0) & (feats.mag_excess_sigma >= 4)
    )
    f["outburst"] = (
        ok
        & (feats.mag_excess >= 1.0)
        & (feats.mag_excess_sigma >= 3)
        & ~f["outburst_strong"]
    )
    if "coma_frac" in feats:
        f["coma_profile"] = ok & (feats.coma_frac >= 0.15) & (feats.coma_sigma >= 5)
        f["tail"] = ok & (feats.tail_sigma >= 5) & (feats.tail_frac >= 0.08)
    else:
        f["coma_profile"] = False
        f["tail"] = False
    return f.fillna(False).astype(bool)
