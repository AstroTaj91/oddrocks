"""Photometric helpers: fluxes, magnitudes and predicted asteroid brightness."""

import numpy as np
import pandas as pd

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
    trail_err = dia.get("trailFluxErr", pd.Series(np.nan, index=dia.index)).astype(float)
    trail_bad = dia.get("trail_flag", pd.Series(False, index=dia.index)).fillna(True).astype(bool)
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
        phi1 = np.exp(-3.33 * t ** 0.63)
        phi2 = np.exp(-1.87 * t ** 1.22)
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
        v = H + 5 * np.log10(np.asarray(helio, float) * np.asarray(topo, float)) + hg_phase_function(alpha, G)
    off = np.array([BAND_MINUS_V.get(str(b), np.nan) for b in np.asarray(band)])
    return np.where(ok, v + off, np.nan)


def reduced_mag(mag, helio, topo, band):
    """Magnitude moved to 1 AU from Sun and Earth, converted to V."""
    ok = valid_distances(helio, topo)
    off = np.array([BAND_MINUS_V.get(str(b), np.nan) for b in np.asarray(band)])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.asarray(mag, float) - 5 * np.log10(np.asarray(helio, float) * np.asarray(topo, float)) - off
    return np.where(ok, r, np.nan)


def h_to_diameter_km(H, albedo=0.14):
    """Rough diameter from absolute magnitude (default: mixed-population albedo)."""
    return 1329.0 / np.sqrt(albedo) * 10 ** (-0.2 * np.asarray(H, dtype=float))
