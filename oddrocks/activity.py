"""Per-alert activity tests: is this asteroid fuzzy, tailed, or too bright?"""

import numpy as np
import pandas as pd

from .cutouts import analyse_cutout
from .photometry import best_flux, flux_to_mag, magerr_from_flux, predicted_band_mag, BAND_MINUS_V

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
    "isDipole", "pixelFlags_bad", "pixelFlags_saturatedCenter", "pixelFlags_crCenter",
    "pixelFlags_edge", "pixelFlags_nodataCenter", "pixelFlags_suspectCenter",
    "pixelFlags_interpolatedCenter", "pixelFlags_injectedCenter", "shape_flag",
    "centroid_flag", "psfFlux_flag", "glint_trail",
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
        return (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c ** 2)

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(lam_min(ixx, iyy, ixy) / lam_min(pxx, pyy, pxy))


def activity_features(dia: pd.DataFrame, ss: pd.DataFrame, mpc: pd.DataFrame,
                      cutouts: pd.Series = None) -> pd.DataFrame:
    idx = dia.index
    ok = clean_detection(dia)
    flux, ferr = best_flux(dia)
    mag = pd.Series(flux_to_mag(flux), index=idx)
    magerr = pd.Series(magerr_from_flux(flux, ferr), index=idx)
    band = dia["band"].astype(str) if "band" in dia.columns else pd.Series("r", index=idx)
    snr = (flux / ferr)

    # --- shape
    ratio = pd.Series(minor_axis_ratio(_num(dia, "ixx"), _num(dia, "iyy"), _num(dia, "ixy", 0.0),
                                       _num(dia, "ixxPSF"), _num(dia, "iyyPSF"), _num(dia, "ixyPSF", 0.0)),
                      index=idx)

    # Real-data lesson (Nov 2026 scan): some exposures, or regions of the focal plane, have a
    # PSF model that is too narrow, so every asteroid in them looks "fuzzy". When a batch holds
    # >= 10 asteroids from one exposure, divide by that exposure's median ratio.
    if "visit" in dia.columns:
        grp = ratio.groupby(dia["visit"])
        n, med = grp.transform("size"), grp.transform("median")
        ratio = ratio.where(n < 10, ratio / med)

    # --- brightness vs prediction. Prefer the pipeline's own ephemeris V mag.
    eph_v = _num(ss, "ephVmag")
    off = band.map(BAND_MINUS_V).astype(float)
    pred_eph = (eph_v + off).where(eph_v > 0)
    pred_h = pd.Series(predicted_band_mag(_num(mpc, "h"), _num(mpc, "g"), _num(ss, "helioRange"),
                                          _num(ss, "topoRange"), _num(ss, "phaseAngle"), band.to_numpy()), index=idx)
    pred = pred_eph.where(pred_eph.notna(), pred_h)
    excess = pred - mag  # positive = brighter than expected
    # floor of 0.35 mag covers unknown colour, phase-slope and H errors
    excess_sig = excess / np.sqrt(magerr ** 2 + 0.35 ** 2)

    feats = pd.DataFrame({
        "mag": mag, "magerr": magerr, "band": band, "snr": snr, "clean": ok,
        "minor_axis_ratio": ratio, "extendedness": _num(dia, "extendedness"),
        "trail_length": _num(dia, "trailLength"), "pred_mag": pred, "mag_excess": excess,
        "mag_excess_sigma": excess_sig,
    }, index=idx)

    # --- optional pixel tests
    if cutouts is not None:
        psf_sigma = np.sqrt((_num(dia, "ixxPSF") + _num(dia, "iyyPSF")) / 2.0)  # arcsec
        res = [analyse_cutout(cutouts.get(i), psf_sigma.get(i, np.nan), feats.trail_length.get(i, 0.0))
               if ok.get(i, False) else {} for i in idx]
        cut = pd.DataFrame(res, index=idx)
        for c in ("coma_frac", "coma_sigma", "tail_sigma", "tail_frac", "tail_angle", "used_psf_image"):
            feats[c] = cut[c] if c in cut else np.nan
    return feats


def activity_flags(feats: pd.DataFrame) -> pd.DataFrame:
    ok = feats["clean"]
    f = pd.DataFrame(index=feats.index)
    shape_ok = ok & (feats.snr >= 20)
    f["fuzzy_strong"] = shape_ok & (feats.minor_axis_ratio >= 1.5)
    f["fuzzy"] = shape_ok & (feats.minor_axis_ratio >= 1.25) & ~f["fuzzy_strong"]
    f["outburst_strong"] = ok & (feats.mag_excess >= 2.0) & (feats.mag_excess_sigma >= 4)
    f["outburst"] = ok & (feats.mag_excess >= 1.0) & (feats.mag_excess_sigma >= 3) & ~f["outburst_strong"]
    if "coma_frac" in feats:
        f["coma_profile"] = ok & (feats.coma_frac >= 0.15) & (feats.coma_sigma >= 5)
        f["tail"] = ok & (feats.tail_sigma >= 5) & (feats.tail_frac >= 0.08)
    else:
        f["coma_profile"] = False
        f["tail"] = False
    return f.fillna(False).astype(bool)
